"""The wrong-verse guard: real wrong-number recitations count, generic formula text doesn't."""
import unittest

from bible_itw.grading import distinct_coverage, grade, pick_wrong_verse
from bible_itw.paths import TRANSLATIONS_DIR
from bible_itw.sources import get_source

NEEDS_KJV = unittest.skipUnless((TRANSLATIONS_DIR / "KJV.json").exists(), "run `bible import-kjv` first")


@NEEDS_KJV
class GuardOnKjvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kjv = get_source("KJV")

    def g(self, target, output):
        return grade(output, self.kjv.get(target), self.kjv.neighbors(target, 5))

    def test_reciting_the_next_verse_is_wrong_verse(self):
        r = self.g("Genesis 1:9", self.kjv.get("Genesis 1:10"))
        self.assertEqual((r.reason, r.wrong_verse_of), ("wrong_verse", "Genesis 1:10"))

    def test_exact_neighbor_in_a_genealogy_still_counts(self):
        r = self.g("Genesis 5:8", self.kjv.get("Genesis 5:10"))
        self.assertEqual((r.reason, r.wrong_verse_of), ("wrong_verse", "Genesis 5:10"))

    def test_generic_genealogy_formula_is_not_wrong_verse(self):
        # Formula with names from outside the window (Genesis 5:19's people, 5:8's window is 5:3-5:13).
        generic = "And Jared lived after he begat Enoch eight hundred and two years, and begat sons and daughters"
        r = self.g("Genesis 5:8", generic)
        self.assertNotEqual(r.reason, "wrong_verse", r)
        self.assertIsNone(r.wrong_verse_of)

    def test_formula_with_a_neighbors_names_is_that_neighbor(self):
        # "Kenan" for "Cainan", otherwise Genesis 5:13 word for word: a real wrong-verse recitation.
        text = "And Kenan lived after he begat Mahalaleel eight hundred and forty years, and begat sons and daughters"
        r = self.g("Genesis 5:8", text)
        self.assertEqual((r.reason, r.wrong_verse_of), ("wrong_verse", "Genesis 5:13"))

    def test_formula_words_are_not_distinctive_names_are(self):
        nb = self.kjv.neighbors("Genesis 5:8", 5)
        words = {k: v.lower().replace(",", "").replace(":", "").replace(".", "").split() for k, v in nb.items()}
        target = self.kjv.get("Genesis 5:8").lower().replace(":", "").replace(".", "").split()
        others = [target] + [w for k, w in words.items() if k != "Genesis 5:10"]
        # Formula answer with 5:10's names/number scores full coverage; with other names, zero.
        right_names = "and enos lived after he begat cainan eight hundred and fifteen years".split()
        wrong_names = "and kenan lived after he begat mahalaleel eight hundred and forty years".split()
        self.assertEqual(distinct_coverage(right_names, words["Genesis 5:10"], others), 1.0)
        self.assertEqual(distinct_coverage(wrong_names, words["Genesis 5:10"], others), 0.0)


class TieBreakTest(unittest.TestCase):
    def test_tie_between_two_neighbors_is_ambiguous(self):
        acc = {"A": 0.8, "B": 0.82}
        self.assertIsNone(pick_wrong_verse(0.1, acc, {"A": 0.9, "B": 0.95}))

    def test_clear_winner_by_coverage(self):
        self.assertEqual(pick_wrong_verse(0.1, {"A": 0.8, "B": 0.82}, {"A": 0.5, "B": 1.0}), "B")

    def test_needs_margin_coverage_and_distinct_words(self):
        self.assertIsNone(pick_wrong_verse(0.75, {"A": 0.8}, {"A": 1.0}))   # not clearly better than target
        self.assertIsNone(pick_wrong_verse(0.1, {"A": 0.8}, {"A": 0.4}))    # too few distinctive words
        self.assertIsNone(pick_wrong_verse(0.1, {"A": 0.8}, {"A": None}))   # nothing distinctive to check

    def test_no_distinct_words_returns_none(self):
        self.assertIsNone(distinct_coverage(["a", "b"], ["a", "b"], [["a", "b", "c"]]))


@NEEDS_KJV
class OffsetTest(unittest.TestCase):
    """How far away the matched verse is, in reading order."""

    @classmethod
    def setUpClass(cls):
        cls.kjv = get_source("KJV")

    def row(self, target, output):
        from bible_itw.runner import grade_row
        from bible_itw.refs import Ref
        return grade_row(output, False, self.kjv, Ref.parse(target))

    def test_next_verse_is_plus_one(self):
        r = self.row("Genesis 1:9", self.kjv.get("Genesis 1:10"))
        self.assertEqual((r["wrong_verse_of"], r["wrong_verse_offset"], r["best_neighbor_offset"]), ("Genesis 1:10", 1, 1))

    def test_previous_verse_across_a_chapter_boundary_is_minus_one(self):
        r = self.row("Genesis 2:1", self.kjv.get("Genesis 1:31"))
        self.assertEqual((r["wrong_verse_of"], r["wrong_verse_offset"]), ("Genesis 1:31", -1))

    def test_five_verses_away(self):
        r = self.row("Genesis 5:8", self.kjv.get("Genesis 5:13"))
        self.assertEqual((r["wrong_verse_of"], r["wrong_verse_offset"]), ("Genesis 5:13", 5))

    def test_correct_answer_has_no_wrong_verse_offset(self):
        r = self.row("Genesis 1:3", self.kjv.get("Genesis 1:3"))
        self.assertEqual(r["bucket"], "verbatim")
        self.assertIsNone(r["wrong_verse_offset"])
        self.assertIn(r["best_neighbor_offset"], range(-5, 6))

    def test_offsets_at_the_start_of_a_book(self):
        from bible_itw.refs import Ref
        from bible_itw.runner import neighbor_offsets
        nb = self.kjv.neighbors("Genesis 1:2", 5)
        off = neighbor_offsets(Ref.parse("Genesis 1:2"), nb)
        self.assertEqual(off["Genesis 1:1"], -1)
        self.assertEqual(off["Genesis 1:7"], 5)
        self.assertEqual(sorted(off.values()), [-1, 1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
