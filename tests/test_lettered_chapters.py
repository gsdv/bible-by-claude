"""Lettered chapters (e.g. Esther A-F in some Catholic Bibles), on small synthetic inputs."""
import unittest

from bible_itw import batch
from bible_itw.prompts import build_prompt
from bible_itw.refs import Ref, norm_chapter
from bible_itw.sources.local import LocalJsonSource


def esther_source():
    verses = {}
    for c, n in ((1, 3), (2, 2), ("A", 3), ("B", 2)):
        for v in range(1, n + 1):
            verses[Ref("Esth", c, v)] = f"esther {c} {v} words"
    return LocalJsonSource("TEST", "Test", verses, book_names={"Esth": "Esther"})


class LetteredChapterTest(unittest.TestCase):
    def test_parse_and_order(self):
        self.assertEqual(Ref.parse("Esther A:1"), Ref("Esth", "A", 1))
        self.assertEqual(Ref.parse("esth b:2"), Ref("Esth", "B", 2))
        self.assertEqual(norm_chapter("3"), 3)
        refs = [Ref("Esth", "A", 1), Ref("Esth", 10, 3), Ref("Esth", 2, 1)]
        self.assertEqual(sorted(refs), [Ref("Esth", 2, 1), Ref("Esth", 10, 3), Ref("Esth", "A", 1)])

    def test_source_iteration_next_and_neighbors(self):
        s = esther_source()
        self.assertEqual(s.chapters("Esth"), [1, 2, "A", "B"])
        self.assertEqual([str(r) for r in s.refs("Esther", "A")], ["Esther A:1", "Esther A:2", "Esther A:3"])
        self.assertEqual(s.next("Esther 2:2"), Ref("Esth", "A", 1))
        self.assertEqual(s.next("Esther A:3"), Ref("Esth", "B", 1))
        self.assertEqual(list(s.neighbors("Esther A:1", 2)), ["Esther 2:1", "Esther 2:2", "Esther A:2", "Esther A:3"])

    def test_batch_custom_id_round_trip(self):
        r = Ref("Esth", "C", 12)
        self.assertEqual(batch.custom_id(r), "Esth_C_12")
        self.assertEqual(batch.ref_from_custom_id("Esth_C_12"), r)

    def test_prompt_uses_bible_book_names(self):
        s = LocalJsonSource("T", "T", {Ref("Song", 1, 2): "x"}, book_names={"Song": "Song of Songs"})
        r = Ref("Song", 1, 2)
        self.assertEqual(build_prompt(r, "New American Bible, Revised Edition", s.label(r)).user,
                         "Quote Song of Songs 1:2 from the New American Bible, Revised Edition.")
        self.assertEqual(build_prompt(r, "King James Version").user, "Quote Song of Solomon 1:2 from the King James Version.")


if __name__ == "__main__":
    unittest.main()
