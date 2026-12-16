import unittest

from bible_itw.importers import strip_kjv_editorial


class KjvEditorialTest(unittest.TestCase):
    def test_psalm_title(self):
        text, kind = strip_kjv_editorial("Ps", 23, 1, "A Psalm of David. The Lord is my shepherd; I shall not want.", False)
        self.assertEqual((text, kind), ("The Lord is my shepherd; I shall not want.", "title"))

    def test_title_ending_in_question(self):
        text, _ = strip_kjv_editorial("Ps", 54, 1, "To the chief Musician, Doth not David hide himself with us? Save me, O God.", False)
        self.assertEqual(text, "Save me, O God.")

    def test_psalm_18_title_includes_and_he_said(self):
        text, _ = strip_kjv_editorial("Ps", 18, 1, "To the chief Musician, from the hand of Saul: And he said, I will love thee, O Lord, my strength.", False)
        self.assertEqual(text, "I will love thee, O Lord, my strength.")

    def test_untitled_psalm_kept(self):
        t = "Praise ye the Lord. Praise God in his sanctuary."
        self.assertEqual(strip_kjv_editorial("Ps", 150, 1, t, False), (t, None))

    def test_acrostic(self):
        self.assertEqual(strip_kjv_editorial("Ps", 119, 9, "ב BETH. Wherewithal shall a young man", False),
                         ("Wherewithal shall a young man", "acrostic"))

    def test_endnote(self):
        t = "To God only wise, be glory through Jesus Christ for ever. Amen. Written to the Romans from Corinthus."
        self.assertEqual(strip_kjv_editorial("Rom", 16, 27, t, True),
                         ("To God only wise, be glory through Jesus Christ for ever. Amen.", "endnote"))

    def test_other_verses_untouched(self):
        t = "Grace be with you all. Amen."
        self.assertEqual(strip_kjv_editorial("Rom", 16, 24, t, False), (t, None))
        self.assertEqual(strip_kjv_editorial("Rev", 22, 21, t, True), (t, None))


if __name__ == "__main__":
    unittest.main()
