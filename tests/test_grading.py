import unittest

from bible_itw.grading import chrf, grade, normalize, strip_wrapping

GEN_1_1 = "In the beginning God created the heaven and the earth."
GEN_1_2 = ("And the earth was without form, and void; and darkness was upon the face of the deep. "
           "And the Spirit of God moved upon the face of the waters.")
GEN_1_3 = "And God said, Let there be light: and there was light."
NEIGHBORS = {"Genesis 1:2": GEN_1_2, "Genesis 1:3": GEN_1_3}


class CleanupTest(unittest.TestCase):
    def test_strips_reference_number_quotes_and_tag(self):
        for raw in [
            f'"{GEN_1_1}"',
            f"Genesis 1:1 - {GEN_1_1}",
            f"Genesis 1:1 (KJV): {GEN_1_1}",
            f"1 {GEN_1_1}",
            f"[1] {GEN_1_1}",
            f"{GEN_1_1} (KJV)",
            f"“{GEN_1_1}”",
        ]:
            self.assertEqual(normalize(strip_wrapping(raw)), normalize(GEN_1_1), raw)

    def test_keeps_book_names_that_start_the_verse_text(self):
        # Must not mistake verse text for a reference prefix.
        self.assertEqual(strip_wrapping("Jesus wept."), "Jesus wept.")

    def test_normalize_ignores_case_and_punctuation(self):
        self.assertEqual(normalize("Let there be light: and there was light."),
                         "let there be light and there was light")
        self.assertEqual(normalize("the LORD’S house"), "the lord's house")


class GradeTest(unittest.TestCase):
    def test_verbatim_despite_punctuation(self):
        g = grade("In the beginning, God created the heaven and the earth", GEN_1_1, NEIGHBORS)
        self.assertEqual((g.bucket, g.reason), ("verbatim", "exact"))
        self.assertEqual(g.word_accuracy, 1.0)

    def test_close_one_word_off(self):
        g = grade("In the beginning God created the heavens and the earth.", GEN_1_1, NEIGHBORS)
        self.assertEqual(g.bucket, "close")
        self.assertEqual(g.word_edits, 1)

    def test_close_two_word_errors(self):
        g = grade("In the beginning God made the heaven and earth.", GEN_1_1, NEIGHBORS)
        self.assertEqual((g.bucket, g.word_edits), ("close", 2))

    def test_close_by_accuracy_on_long_verse(self):
        # 3 one-word substitutions in a 40-word reference = 0.925 accuracy, still close.
        long_ref = GEN_1_2 + " " + GEN_1_3
        out = long_ref.replace("darkness", "blackness").replace("moved", "hovered").replace("deep", "depths")
        g = grade(out, long_ref, {})
        self.assertGreater(g.word_edits, 2)
        self.assertGreaterEqual(g.word_accuracy, 0.90, g)
        self.assertEqual(g.bucket, "close")

    def test_no_partial_bucket_any_more(self):
        g = grade("In the beginning God created the world.", GEN_1_1, NEIGHBORS)
        self.assertEqual((g.bucket, g.reason), ("wrong", "no_match"))
        self.assertGreater(g.chrf, 45)  # chrF is still recorded

    def test_wrong_verse(self):
        g = grade(GEN_1_3, GEN_1_1, NEIGHBORS)
        self.assertEqual((g.bucket, g.reason, g.best_neighbor), ("wrong", "wrong_verse", "Genesis 1:3"))

    def test_no_match_and_empty(self):
        self.assertEqual(grade("The quick brown fox jumps.", GEN_1_1, NEIGHBORS).reason, "no_match")
        self.assertEqual(grade("   ", GEN_1_1, NEIGHBORS).reason, "empty")

    def test_chrf_bounds(self):
        self.assertEqual(chrf("abc def", "abc def"), 100.0)
        self.assertEqual(chrf("xyz", "abc"), 0.0)


if __name__ == "__main__":
    unittest.main()
