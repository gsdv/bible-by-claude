"""Batching, resume and verification: every verse exactly once, in order, no off-by-one."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bible_itw import runner
from bible_itw.models import Recitation, RecitationModel, Score
from bible_itw.refs import Ref
from bible_itw.sources import BibleSource


class SmallBible(BibleSource):
    """3 books with uneven chapters: 10 + 7 + 6 = 23 verses."""
    code, name, prompt_name = "SMALL", "Small Bible", "Small Version"
    DATA = {("Gen", 1): 4, ("Gen", 2): 6, ("Exod", 1): 7, ("Jude", 1): 6}

    def chapter(self, book, chapter):
        n = self.DATA.get((book, chapter), 0)
        return {v: f"{book} {chapter} {v} text words here" for v in range(1, n + 1)}

    def books(self):
        return ["Gen", "Exod", "Jude"]

    def chapters(self, book):
        return sorted(c for b, c in self.DATA if b == book)


class EchoModel(RecitationModel):
    """Recites the verse its prompt asks for, so every row can be checked against its ref."""
    spec = "echo:test"
    supports_scoring = True

    def __init__(self, fail_on_batch=None, bad_count=False):
        self.batches, self.fail_on_batch, self.bad_count = [], fail_on_batch, bad_count

    def _answer(self, prompt):
        ref = Ref.parse(prompt.user.removeprefix("Quote ").split(" from the ")[0].rstrip("."))
        return f"{ref.book} {ref.chapter} {ref.verse} text words here"

    def recite(self, prompt):
        return Recitation(self._answer(prompt))

    def recite_batch(self, prompts):
        if self.fail_on_batch is not None and len(self.batches) == self.fail_on_batch:
            raise RuntimeError("simulated crash")
        self.batches.append([p.user for p in prompts])
        out = [self.recite(p) for p in prompts]
        return out[:-1] if self.bad_count else out

    def score(self, prompt, text):
        return Score(["a", "b"], [-0.1, -0.2], [True, False])


def rows_of(out):
    return [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]


class BatchingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(runner, "RESULTS_DIR", Path(self.tmp.name))
        self.patch.start()
        self.bible = SmallBible()
        self.all_refs = [str(r) for r in self.bible.refs()]
        self.assertEqual(len(self.all_refs), 23)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def check_complete(self, out, expected):
        rows = rows_of(out)
        self.assertEqual([r["ref"] for r in rows], expected)  # order, no gaps, no duplicates
        for r in rows:  # each row's answer belongs to its own verse (no off-by-one shift)
            self.assertEqual(r["output"], r["reference"])
            self.assertEqual(r["bucket"], "verbatim")
        rep = runner.verify(out, self.bible)
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(json.loads((out / "meta.json").read_text())["complete"])

    def test_every_batch_size_covers_every_verse_once(self):
        for bs in (1, 2, 4, 5, 7, 16, 23, 64):
            m = EchoModel()
            out = runner.run(m, self.bible, batch_size=bs, verbose=False)
            self.check_complete(out, self.all_refs)
            sizes = [len(b) for b in m.batches]
            self.assertEqual(sum(sizes), 23)
            self.assertTrue(all(s == bs for s in sizes[:-1]), (bs, sizes))
            self.assertEqual(sizes[-1], 23 - bs * (len(sizes) - 1))

    def test_batches_cross_book_boundaries_in_canonical_order(self):
        m = EchoModel()
        runner.run(m, self.bible, batch_size=8, verbose=False)
        self.assertEqual(m.batches[1][0], "Quote Genesis 2:5 from the Small Version.")
        self.assertEqual(m.batches[1][-1], "Quote Exodus 1:6 from the Small Version.")  # 2 Gen + 6 Exod

    def test_scope_book_chapter_limit(self):
        out = runner.run(EchoModel(), self.bible, book="Genesis", chapter=2, batch_size=4, verbose=False)
        self.check_complete(out, [f"Genesis 2:{v}" for v in range(1, 7)])
        out = runner.run(EchoModel(), self.bible, book="Exodus", limit=3, batch_size=2, verbose=False)
        self.check_complete(out, ["Exodus 1:1", "Exodus 1:2", "Exodus 1:3"])
        out = runner.run(EchoModel(), self.bible, limit=11, batch_size=4, verbose=False)
        self.check_complete(out, self.all_refs[:11])

    def test_crash_then_resume_finishes_without_duplicates(self):
        with self.assertRaises(RuntimeError):
            runner.run(EchoModel(fail_on_batch=3), self.bible, batch_size=5, verbose=False)
        out = sorted(Path(self.tmp.name).iterdir())[-1]
        self.assertEqual(len(rows_of(out)), 15)  # 3 full chunks saved
        self.assertFalse(json.loads((out / "meta.json").read_text())["complete"])
        m = EchoModel()
        runner.run(m, self.bible, resume_dir=out, verbose=False)
        self.assertEqual([len(b) for b in m.batches], [5, 3])  # same chunk boundaries as an uninterrupted run
        self.check_complete(out, self.all_refs)

    def test_resume_drops_torn_line_and_partial_chunk(self):
        with self.assertRaises(RuntimeError):
            runner.run(EchoModel(fail_on_batch=2), self.bible, batch_size=4, verbose=False)
        out = sorted(Path(self.tmp.name).iterdir())[-1]
        lines = (out / "results.jsonl").read_text().splitlines()
        # Simulate a crash that left one extra row of the next chunk plus half a line.
        self.assertEqual(self.all_refs[8], "Genesis 2:5")
        extra = json.loads(lines[-1]) | {"ref": "Genesis 2:5", "book": "Gen", "chapter": 2, "verse": 5}
        (out / "results.jsonl").write_text("\n".join(lines + [json.dumps(extra), '{"ref": "Exod']) + "\n")
        m = EchoModel()
        runner.run(m, self.bible, resume_dir=out, verbose=False)
        self.assertEqual(m.batches[0][0], "Quote Genesis 2:5 from the Small Version.")  # redone, not skipped
        self.check_complete(out, self.all_refs)

    def test_resume_of_complete_run_does_nothing(self):
        out = runner.run(EchoModel(), self.bible, batch_size=6, verbose=False)
        m = EchoModel()
        runner.run(m, self.bible, resume_dir=out, verbose=False)
        self.assertEqual(m.batches, [])
        self.check_complete(out, self.all_refs)

    def test_resume_refuses_mismatched_rows(self):
        with self.assertRaises(RuntimeError):
            runner.run(EchoModel(fail_on_batch=2), self.bible, batch_size=4, verbose=False)
        out = sorted(Path(self.tmp.name).iterdir())[-1]
        rows = rows_of(out)
        rows[3], rows[4] = rows[4], rows[3]
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            runner.run(EchoModel(), self.bible, resume_dir=out, verbose=False)

    def test_model_returning_wrong_count_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            runner.run(EchoModel(bad_count=True), self.bible, batch_size=4, verbose=False)

    def test_verify_catches_duplicates_missing_and_order(self):
        out = runner.run(EchoModel(), self.bible, batch_size=4, verbose=False)
        good = (out / "results.jsonl").read_text().splitlines()

        def check(lines, key):
            (out / "results.jsonl").write_text("\n".join(lines) + "\n")
            rep = runner.verify(out, self.bible)
            self.assertFalse(rep["ok"])
            if key:
                self.assertGreater(rep[f"n_{key}"], 0, rep)

        check(good + [good[5]], "duplicates")
        check(good[:7] + good[8:], "missing")
        check([good[1], good[0]] + good[2:], None)
        bad_text = json.loads(good[2]) | {"reference": "tampered"}
        check(good[:2] + [json.dumps(bad_text)] + good[3:], "reference_text_mismatch")


if __name__ == "__main__":
    unittest.main()


class PrefixTest(unittest.TestCase):
    def test_common_prefix_len(self):
        from bible_itw.models.mlx import common_prefix_len
        self.assertEqual(common_prefix_len([[1, 2, 3, 4], [1, 2, 9], [1, 2, 3]]), 2)
        self.assertEqual(common_prefix_len([[1, 2, 3], [1, 2, 3]]), 3)
        self.assertEqual(common_prefix_len([[5], [6]]), 0)
        self.assertEqual(common_prefix_len([[1, 2, 3]]), 3)
        self.assertEqual(common_prefix_len([]), 0)

    def test_shared_prefix_always_leaves_a_token_to_process(self):
        from bible_itw.models.mlx import MLXModel
        m = MLXModel.__new__(MLXModel)  # no weights needed for this logic
        m.prefix_cache = True
        self.assertEqual(m._shared_prefix([[1, 2, 3], [1, 2, 3]]), 2)   # identical prompts
        self.assertEqual(m._shared_prefix([[1, 2, 3, 4], [1, 2, 3, 5, 6]]), 3)
        self.assertEqual(m._shared_prefix([[1, 2], [1, 2, 3, 4]]), 1)   # capped by the shortest prompt
        m.prefix_cache = False
        self.assertEqual(m._shared_prefix([[1, 2, 3], [1, 2, 4]]), 0)
