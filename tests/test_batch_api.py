"""Message Batches flow against a fake API: mapping by custom_id, failures, retries, splits."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bible_itw import batch, runner
from bible_itw.refs import Ref
from bible_itw.sources import BibleSource, register_source


class TinyBible(BibleSource):
    code, name, prompt_name = "TINY", "Tiny Bible", "Tiny Version"
    DATA = {("Gen", 1): 5, ("Exod", 1): 4}

    def chapter(self, book, chapter):
        n = self.DATA.get((book, chapter), 0)
        return {v: f"{book} chapter {chapter} verse {v} unique{book}{chapter}{v}" for v in range(1, n + 1)}

    def books(self):
        return ["Gen", "Exod"]

    def chapters(self, book):
        return sorted(c for b, c in self.DATA if b == book)


TINY = TinyBible()
register_source("tiny", lambda arg: TINY)


def message(text, stop="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, model="claude-opus-5-5", usage=SimpleNamespace(input_tokens=80, output_tokens=40),
        stop_details=SimpleNamespace(category=None) if stop == "refusal" else None)


class FakeBatches:
    """Answers each request with the verse it asks for, except ids listed in `fail` / `refuse`."""

    def __init__(self):
        self.created, self.ended, self.fail, self.refuse, self.extra = [], set(), {}, set(), []
        self.truncate = set()

    def create(self, requests):
        bid = f"msgbatch_{len(self.created)}"
        self.created.append((bid, requests))
        return SimpleNamespace(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        reqs = dict(self.created)[bid]
        done = bid in self.ended
        n = len(reqs)
        failed = sum(1 for r in reqs if r["custom_id"] in self.fail) if done else 0
        return SimpleNamespace(processing_status="ended" if done else "in_progress",
                               request_counts=SimpleNamespace(processing=0 if done else n, succeeded=n - failed if done else 0,
                                                              errored=failed, canceled=0, expired=0))

    def results(self, bid):
        reqs = list(dict(self.created)[bid])
        random.Random(bid).shuffle(reqs)  # results come back in any order
        for r in reqs:
            cid = r["custom_id"]
            if cid in self.fail:
                yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type=self.fail.pop(cid)))
                continue
            ref = batch.ref_from_custom_id(cid)
            msg = (message("", "refusal") if cid in self.refuse
                   else message("", "max_tokens") if cid in self.truncate else message(TINY.get(ref)))
            yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=msg))
        yield from self.extra


class BatchFlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(runner, "RESULTS_DIR", Path(self.tmp.name))
        self.p.start()
        self.api = FakeBatches()
        self.client = SimpleNamespace(messages=SimpleNamespace(batches=self.api))
        self.refs = [str(r) for r in TINY.refs()]
        self.assertEqual(len(self.refs), 9)

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def submit(self, **kw):
        return batch.submit("anthropic:claude-opus-5-5", "tiny", yes=True, client=self.client, **kw)

    def rows(self, out):
        return [json.loads(l) for l in (Path(out) / "results.jsonl").read_text().splitlines()]

    def test_custom_id_round_trip(self):
        for r in (Ref("1Sam", 17, 4), Ref("Song", 2, 1), Ref("Ps", 119, 176)):
            cid = batch.custom_id(r)
            self.assertRegex(cid, r"^[a-zA-Z0-9_-]{1,64}$")
            self.assertEqual(batch.ref_from_custom_id(cid), r)

    def test_dry_run_sends_nothing(self):
        out = batch.submit("anthropic:claude-opus-5-5", "tiny", client=self.client)
        self.assertTrue(out["dry_run"])
        self.assertEqual(self.api.created, [])
        params = out["example_request"]["params"]
        self.assertEqual(params["output_config"], {"effort": "low"})
        for banned in ("thinking", "temperature", "tools", "fallbacks"):
            self.assertNotIn(banned, params)

    def test_full_flow_with_failures_refusal_and_retry(self):
        out = self.submit()
        run = Path(out["run_dir"])
        sent = [r["custom_id"] for r in self.api.created[0][1]]
        self.assertEqual(len(sent), 9)
        self.assertEqual(len(set(sent)), 9)

        r = batch.collect(run, client=self.client, verbose=False)  # still processing
        self.assertEqual((r["rows"], r["complete"]), (0, False))

        self.api.fail = {"Gen_1_3": "errored", "Exod_1_2": "expired"}
        self.api.refuse = {"Gen_1_5"}
        self.api.ended.add("msgbatch_0")
        r = batch.collect(run, client=self.client, verbose=False)
        self.assertEqual((r["rows"], r["missing"], r["complete"]), (7, 2, False))
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["failed"], {"Gen_1_3": "errored", "Exod_1_2": "expired"})
        rows = self.rows(run)
        self.assertEqual([x["ref"] for x in rows], [x for x in self.refs if x not in ("Genesis 1:3", "Exodus 1:2")])
        refused = next(x for x in rows if x["ref"] == "Genesis 1:5")
        self.assertEqual((refused["bucket"], refused["reason"]), ("wrong", "refused"))
        for x in rows:
            if x["ref"] != "Genesis 1:5":
                self.assertEqual((x["bucket"], x["output"]), ("verbatim", x["reference"]))

        self.assertEqual(batch.retry(run, client=self.client), {"dry_run": True, "would_resubmit": 2})
        self.assertEqual(batch.retry(run, yes=True, client=self.client), {"resubmitted": 2})
        self.assertEqual(sorted(r["custom_id"] for r in self.api.created[1][1]), ["Exod_1_2", "Gen_1_3"])
        self.api.ended.add("msgbatch_1")
        r = batch.collect(run, client=self.client, verbose=False)
        self.assertEqual((r["rows"], r["missing"], r["complete"]), (9, 0, True))
        self.assertEqual([x["ref"] for x in self.rows(run)], self.refs)  # canonical order, nothing doubled
        self.assertTrue(runner.verify(run, TINY)["ok"])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["usage"]["input_tokens"], 80 * 9)
        self.assertEqual(meta["usage"]["batch_cost_usd"], round((720 * 4 + 360 * 20) / 1e6 / 2, 2))

    def test_rerun_truncated_replaces_answers_and_keeps_cost(self):
        run = Path(self.submit(model_options={"max_tokens": 500})["run_dir"])
        self.api.truncate = {"Gen_1_2", "Exod_1_4"}
        self.api.ended.add("msgbatch_0")
        batch.collect(run, client=self.client, verbose=False)
        cut = [x["ref"] for x in self.rows(run) if x["model_meta"]["stop_reason"] == "max_tokens"]
        self.assertEqual(cut, ["Genesis 1:2", "Exodus 1:4"])
        plan = batch.rerun_truncated(run, 1500, client=self.client)
        self.assertEqual((plan["dry_run"], plan["rerun"]), (True, 2))
        self.assertEqual(len(self.api.created), 1)                      # dry run sent nothing
        with self.assertRaises(RuntimeError):                            # worst-case cap
            batch.rerun_truncated(run, 1500, yes=True, client=self.client, max_worst_case_usd=0.0001)
        self.api.truncate = set()
        batch.rerun_truncated(run, 1500, yes=True, client=self.client)
        bid, reqs = self.api.created[1]
        self.assertEqual(sorted(r["custom_id"] for r in reqs), ["Exod_1_4", "Gen_1_2"])
        self.assertTrue(all(r["params"]["max_tokens"] == 1500 for r in reqs))
        self.api.ended.add(bid)
        r = batch.collect(run, client=self.client, verbose=False)
        self.assertEqual((r["rows"], r["complete"]), (9, True))
        rows = self.rows(run)
        self.assertEqual([x["ref"] for x in rows], self.refs)
        self.assertTrue(all(x["bucket"] == "verbatim" for x in rows))
        self.assertEqual({x["batch_id"] for x in rows if x["ref"] in ("Genesis 1:2", "Exodus 1:4")}, {bid})
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["usage"]["superseded"], {"answers": 2, "input_tokens": 160, "output_tokens": 80})
        self.assertEqual(meta["usage"]["batch_cost_usd"], round((80 * 11 * 4 + 40 * 11 * 20) / 1e6 / 2, 2))

    def test_collect_is_repeatable(self):
        run = Path(self.submit()["run_dir"])
        self.api.ended.add("msgbatch_0")
        a = batch.collect(run, client=self.client, verbose=False)
        b = batch.collect(run, client=self.client, verbose=False)
        self.assertEqual((a["rows"], b["rows"], b["complete"]), (9, 9, True))
        self.assertEqual(len(self.rows(run)), 9)

    def test_large_runs_split_into_several_batches(self):
        with mock.patch.object(batch, "MAX_REQUESTS_PER_BATCH", 4):
            run = Path(self.submit()["run_dir"])
        self.assertEqual([len(r) for _, r in self.api.created], [4, 4, 1])
        self.api.ended.update({"msgbatch_0", "msgbatch_1", "msgbatch_2"})
        r = batch.collect(run, client=self.client, verbose=False)
        self.assertEqual((r["rows"], r["complete"]), (9, True))
        self.assertEqual([x["ref"] for x in self.rows(run)], self.refs)

    def test_unexpected_result_id_fails_loudly(self):
        run = Path(self.submit()["run_dir"])
        self.api.ended.add("msgbatch_0")
        self.api.extra = [SimpleNamespace(custom_id="Rev_22_21", result=SimpleNamespace(type="succeeded", message=message("x")))]
        with self.assertRaises(RuntimeError):
            batch.collect(run, client=self.client, verbose=False)

    def test_scope(self):
        out = batch.submit("anthropic:claude-opus-5-5", "tiny", book="Exodus", limit=3, client=self.client)
        self.assertEqual(out["verses"], 3)


if __name__ == "__main__":
    unittest.main()
