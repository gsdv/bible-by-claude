import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bible_itw.paths import TRANSLATIONS_DIR
from bible_itw.sources import ESVSource
from bible_itw.store import Library, Ref, Translation


def _write(d: Path, code: str, verses):
    (d / f"{code}.json").write_text(json.dumps({"code": code, "name": code, "verses": verses}))


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        # AAA has Matt 18:11; BBB omits it (like modern critical-text Bibles).
        _write(d, "AAA", [["Matt", 18, 10, "a10"], ["Matt", 18, 11, "a11"], ["Matt", 18, 12, "a12"]])
        _write(d, "BBB", [["Matt", 18, 10, "b10"], ["Matt", 18, 12, "b12"], ["Gen", 1, 1, "b-gen"]])
        self.lib = Library.load(directory=d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_only_includes_translations_that_have_the_verse(self):
        self.assertEqual(self.lib.get("Matthew 18:11"), {"AAA": "a11"})
        self.assertEqual(self.lib.get("Matt 18:10"), {"AAA": "a10", "BBB": "b10"})
        self.assertEqual(self.lib.get("Gen 1:1"), {"BBB": "b-gen"})

    def test_iteration_is_canonical_order_and_union_of_verses(self):
        refs = [str(r) for r, _ in self.lib.iter()]
        self.assertEqual(refs, ["Genesis 1:1", "Matthew 18:10", "Matthew 18:11", "Matthew 18:12"])

    def test_next(self):
        self.assertEqual(self.lib.next("Gen 1:1"), Ref("Matt", 18, 10))
        self.assertEqual(self.lib.next("Matt 18:10"), Ref("Matt", 18, 11))
        self.assertIsNone(self.lib.next("Matt 18:12"))
        # Per-translation next skips verses that translation lacks.
        self.assertEqual(self.lib.translations["BBB"].next(Ref("Matt", 18, 10)), Ref("Matt", 18, 12))

    def test_reference_parsing(self):
        for s in ["Genesis 1:3", "gen 1:3", "Gen.1.3", "  GENESIS 1:3 "]:
            self.assertEqual(Ref.parse(s), Ref("Gen", 1, 3))
        self.assertEqual(Ref.parse("1 John 4:8"), Ref("1John", 4, 8))
        self.assertEqual(Ref.parse("Song of Songs 2:1"), Ref("Song", 2, 1))


class EsvParseTest(unittest.TestCase):
    def test_esv_response_is_split_into_verses(self):
        body = {"passages": ["[1] In the beginning, God created the heavens and the earth.\n\n"
                             "[2] The earth was without form and void,\n  and darkness was over the face of the deep. "]}
        src = ESVSource(api_key="unused", cache=False)
        with mock.patch.object(src, "_get_json", return_value=body) as call:
            got = src.fetch_chapter("Gen", 1)
        self.assertIn("q=Genesis+1", call.call_args[0][0])
        self.assertEqual(call.call_args[0][1], {"Authorization": "Token unused"})
        self.assertEqual(got, {
            1: "In the beginning, God created the heavens and the earth.",
            2: "The earth was without form and void, and darkness was over the face of the deep.",
        })


@unittest.skipUnless((TRANSLATIONS_DIR / "KJV.json").exists(), "run `bible import-kjv` first")
class RealKjvTest(unittest.TestCase):
    def test_kjv_counts(self):
        kjv = Translation.load("KJV")
        self.assertEqual(len(kjv), 31102)
        self.assertEqual(len(kjv.refs("Gen", 1)), 31)
        self.assertEqual(kjv.get(Ref.parse("John 11:35")), "Jesus wept.")
        self.assertEqual(kjv.prompt_name, "King James Version")


if __name__ == "__main__":
    unittest.main()
