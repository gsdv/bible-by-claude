import unittest

from bible_itw.grading import grade
from bible_itw.spelling import lenient_pair, merge_compounds, modernize

GEN_1_25 = ("And God made the beast of the earth after his kind, and cattle after their kind, "
            "and every thing that creepeth upon the earth after his kind: and God saw that it was good.")


class ModernizeTest(unittest.TestCase):
    def test_stems_and_words(self):
        self.assertEqual(modernize("honour"), "honor")
        self.assertEqual(modernize("honourable"), "honorable")
        self.assertEqual(modernize("neighbour's"), "neighbor's")
        self.assertEqual(modernize("sheweth"), "showeth")
        self.assertEqual(modernize("sepulchre"), "sepulcher")
        self.assertEqual(modernize("musick"), "music")

    def test_leaves_real_words_alone(self):
        for w in ["four", "hour", "your", "pour", "sick", "quick", "candlestick", "unto", "hath", "thee",
                  "stablish", "course", "mourn", "devour"]:
            self.assertEqual(modernize(w), w)


class CompoundTest(unittest.TestCase):
    def test_merges_only_when_other_side_has_joined_form(self):
        self.assertEqual(merge_compounds("and every thing that".split(), {"everything"}),
                         "and everything that".split())
        self.assertEqual(merge_compounds("and every thing that".split(), {"every", "thing"}),
                         "and every thing that".split())

    def test_both_directions(self):
        o, r = lenient_pair("abide for ever".split(), "abide forever".split())
        self.assertEqual(o, r)
        o, r = lenient_pair("abide forever".split(), "abide for ever".split())
        self.assertEqual(o, r)


class GradeLeniencyTest(unittest.TestCase):
    def test_spelling_only_differences_are_verbatim_but_strict_score_kept(self):
        g = grade("Honor thy father and thy mother.", "Honour thy father and thy mother.")
        self.assertEqual(g.bucket, "verbatim")
        self.assertFalse(g.exact_strict)
        self.assertEqual(g.word_edits_strict, 1)

    def test_genesis_1_25_everything(self):
        out = GEN_1_25.replace("every thing", "everything")
        g = grade(out, GEN_1_25)
        self.assertEqual((g.bucket, g.word_edits, g.word_edits_strict), ("verbatim", 0, 2))

    def test_real_wording_changes_still_count(self):
        g = grade("And he said to them.", "And he said unto them.")
        self.assertEqual(g.word_edits, 1)



class LigatureTest(unittest.TestCase):
    def test_ae_names_match_this_kjv_copy(self):
        kjv_2221 = ("They say unto him, Cesar’s. Then saith he unto them, Render therefore unto Cesar the things "
                    "which are Cesar’s; and unto God the things that are God’s.")
        opus = ("They say unto him, Caesar's. Then saith he unto them, Render therefore unto Caesar the things "
                "which are Caesar's; and unto God the things that are God's.")
        g = grade(opus, kjv_2221)
        self.assertEqual((g.bucket, g.word_edits), ("verbatim", 0))
        self.assertEqual(grade("Cæsar and Judæa", "Cesar and Judea").bucket, "verbatim")
        self.assertEqual(grade("unto Caesarea", "unto Cesarea").bucket, "verbatim")

    def test_aenon_with_or_without_ligature(self):
        self.assertEqual(grade("baptizing in Aenon near to Salim", "baptizing in Ænon near to Salim").bucket, "verbatim")

    def test_names_that_really_differ_still_count(self):
        self.assertEqual(modernize("cesar"), "cesar")
        self.assertEqual(modernize("israel"), "israel")  # contains "ae" but isn't a ligature name
        self.assertEqual(grade("unto Caesar", "unto Herod").word_edits, 1)


if __name__ == "__main__":
    unittest.main()
