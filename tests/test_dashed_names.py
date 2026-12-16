"""Dashed names (the KJV prints "Beth–lehem–judah") match however a model joins or splits them."""
import unittest

from bible_itw.grading import grade
from bible_itw.spelling import merge_compounds

REF = "And there was a young man out of Beth–lehem–judah of the family of Judah."


class DashedNameTest(unittest.TestCase):
    def test_joined_split_and_hyphenated_forms_are_verbatim(self):
        for out in ("And there was a young man out of Bethlehemjudah of the family of Judah.",
                    "And there was a young man out of Beth-lehem-judah of the family of Judah.",
                    "And there was a young man out of Bethlehem-judah of the family of Judah.",
                    "And there was a young man out of Beth lehem judah of the family of Judah."):
            self.assertEqual(grade(out, REF).bucket, "verbatim", out)

    def test_four_part_name(self):
        ref = "Then said the Lord to me, Call his name Maher–shalal–hash–baz."
        self.assertEqual(grade("Then said the Lord to me, Call his name Mahershalalhashbaz.", ref).bucket, "verbatim")

    def test_real_differences_still_count(self):
        self.assertNotEqual(grade("And there was a young man out of Bethlehem of the family of Judah.", REF).bucket,
                            "verbatim")

    def test_only_joins_what_the_other_text_has(self):
        self.assertEqual(merge_compounds(["beth", "lehem", "judah"], {"bethlehemjudah"}), ["bethlehemjudah"])
        self.assertEqual(merge_compounds(["beth", "lehem", "judah"], {"bethlehem"}), ["bethlehem", "judah"])
        self.assertEqual(merge_compounds(["the", "lord", "god"], {"other"}), ["the", "lord", "god"])


if __name__ == "__main__":
    unittest.main()
