"""Douay-Rheims USFM import and Douay book names in prompts (no network)."""
import unittest

from bible_itw.importers import DOUAY_NAMES, parse_usfm
from bible_itw.prompts import build_prompt
from bible_itw.refs import Ref
from bible_itw.sources.local import LocalJsonSource

USFM = """\\id PSA
\\h Psalms
\\toc1 The Psalms
\\mt1 The Psalms
\\c 7
\\q1
\\v 1 \\w The|strong="H1"\\w* psalm of David. [2 Kings 16]
\\q1
\\v 2 O Lord \\w my|strong="H2"\\w* God, in thee have I put my trust.\\f + \\fr 7:2 \\ft a note\\f*
\\c 22
\\q1
\\v 1 A psalm for David. \\w The|strong="H3"\\w* Lord ruleth me: and I shall want nothing.
"""


class DouayRheimsTest(unittest.TestCase):
    def test_parse_usfm(self):
        book, rows = parse_usfm(USFM)
        self.assertEqual(book, "PSA")
        self.assertEqual(rows, [
            (7, 1, "The psalm of David."),                                   # cross-ref dropped
            (7, 2, "O Lord my God, in thee have I put my trust."),            # footnote dropped
            (22, 1, "A psalm for David. The Lord ruleth me: and I shall want nothing."),
        ])

    def test_douay_names_available(self):  # kept for reference; prompts use modern names
        s = LocalJsonSource("DRA", "DR", {Ref("1Sam", 17, 4): "x", Ref("Rev", 1, 1): "y"}, book_names=DOUAY_NAMES)
        self.assertEqual(build_prompt(Ref("1Sam", 17, 4), "Douay-Rheims Bible", s.label(Ref("1Sam", 17, 4))).user,
                         "Quote 1 Kings 17:4 from the Douay-Rheims Bible.")
        self.assertEqual(s.label(Ref("Rev", 1, 1)), "Apocalypse 1:1")
        self.assertEqual(s.label(Ref("Ps", 22, 1)), "Psalms 22:1")


if __name__ == "__main__":
    unittest.main()
