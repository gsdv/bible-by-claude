"""Canonical book list. Every Bible source is normalized to these ids.

Order is the Protestant 66, followed by the deuterocanonical books (present in
Catholic Bibles such as the NABRE). Iteration always follows this order.

Each book carries:
  osis      stable internal id ("Gen")
  usfm      3-letter code many Bible APIs use ("GEN")
  chapters  chapter count (KJV versification; deuterocanon per the NABRE)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Book:
    osis: str
    usfm: str
    name: str
    testament: str  # "OT", "NT", or "DC" (deuterocanon)
    chapters: int
    aliases: tuple = ()


# osis, usfm, name, testament, chapters, aliases
_TABLE = [
    ("Gen", "GEN", "Genesis", "OT", 50, ("gn", "ge")),
    ("Exod", "EXO", "Exodus", "OT", 40, ("ex", "exo")),
    ("Lev", "LEV", "Leviticus", "OT", 27, ("lv", "le")),
    ("Num", "NUM", "Numbers", "OT", 36, ("nm", "nu")),
    ("Deut", "DEU", "Deuteronomy", "OT", 34, ("dt", "de")),
    ("Josh", "JOS", "Joshua", "OT", 24, ("jos",)),
    ("Judg", "JDG", "Judges", "OT", 21, ("jdg", "jg")),
    ("Ruth", "RUT", "Ruth", "OT", 4, ("ru",)),
    ("1Sam", "1SA", "1 Samuel", "OT", 31, ("1sa", "i samuel")),
    ("2Sam", "2SA", "2 Samuel", "OT", 24, ("2sa", "ii samuel")),
    ("1Kgs", "1KI", "1 Kings", "OT", 22, ("1ki", "i kings")),
    ("2Kgs", "2KI", "2 Kings", "OT", 25, ("2ki", "ii kings")),
    ("1Chr", "1CH", "1 Chronicles", "OT", 29, ("1ch", "i chronicles")),
    ("2Chr", "2CH", "2 Chronicles", "OT", 36, ("2ch", "ii chronicles")),
    ("Ezra", "EZR", "Ezra", "OT", 10, ("ezr",)),
    ("Neh", "NEH", "Nehemiah", "OT", 13, ("ne",)),
    ("Esth", "EST", "Esther", "OT", 10, ("est", "es")),
    ("Job", "JOB", "Job", "OT", 42, ("jb",)),
    ("Ps", "PSA", "Psalms", "OT", 150, ("psalm", "psa", "pss")),
    ("Prov", "PRO", "Proverbs", "OT", 31, ("pr", "prv")),
    ("Eccl", "ECC", "Ecclesiastes", "OT", 12, ("ecc", "qoheleth")),
    ("Song", "SNG", "Song of Solomon", "OT", 8, ("song of songs", "canticles", "sos")),
    ("Isa", "ISA", "Isaiah", "OT", 66, ("is",)),
    ("Jer", "JER", "Jeremiah", "OT", 52, ("je",)),
    ("Lam", "LAM", "Lamentations", "OT", 5, ("la",)),
    ("Ezek", "EZK", "Ezekiel", "OT", 48, ("eze", "ezk")),
    ("Dan", "DAN", "Daniel", "OT", 12, ("da", "dn")),
    ("Hos", "HOS", "Hosea", "OT", 14, ("ho",)),
    ("Joel", "JOL", "Joel", "OT", 3, ("jl",)),
    ("Amos", "AMO", "Amos", "OT", 9, ("am",)),
    ("Obad", "OBA", "Obadiah", "OT", 1, ("ob",)),
    ("Jonah", "JON", "Jonah", "OT", 4, ("jon",)),
    ("Mic", "MIC", "Micah", "OT", 7, ("mi",)),
    ("Nah", "NAM", "Nahum", "OT", 3, ("na",)),
    ("Hab", "HAB", "Habakkuk", "OT", 3, ("hb",)),
    ("Zeph", "ZEP", "Zephaniah", "OT", 3, ("zep",)),
    ("Hag", "HAG", "Haggai", "OT", 2, ("hg",)),
    ("Zech", "ZEC", "Zechariah", "OT", 14, ("zec",)),
    ("Mal", "MAL", "Malachi", "OT", 4, ("ml",)),
    ("Matt", "MAT", "Matthew", "NT", 28, ("mt", "mat")),
    ("Mark", "MRK", "Mark", "NT", 16, ("mk", "mr")),
    ("Luke", "LUK", "Luke", "NT", 24, ("lk", "lu")),
    ("John", "JHN", "John", "NT", 21, ("jn", "jhn")),
    ("Acts", "ACT", "Acts", "NT", 28, ("ac", "acts of the apostles")),
    ("Rom", "ROM", "Romans", "NT", 16, ("ro", "rm")),
    ("1Cor", "1CO", "1 Corinthians", "NT", 16, ("1co", "i corinthians")),
    ("2Cor", "2CO", "2 Corinthians", "NT", 13, ("2co", "ii corinthians")),
    ("Gal", "GAL", "Galatians", "NT", 6, ("ga",)),
    ("Eph", "EPH", "Ephesians", "NT", 6, ("ep",)),
    ("Phil", "PHP", "Philippians", "NT", 4, ("php", "pp")),
    ("Col", "COL", "Colossians", "NT", 4, ("co",)),
    ("1Thess", "1TH", "1 Thessalonians", "NT", 5, ("1th", "i thessalonians")),
    ("2Thess", "2TH", "2 Thessalonians", "NT", 3, ("2th", "ii thessalonians")),
    ("1Tim", "1TI", "1 Timothy", "NT", 6, ("1ti", "i timothy")),
    ("2Tim", "2TI", "2 Timothy", "NT", 4, ("2ti", "ii timothy")),
    ("Titus", "TIT", "Titus", "NT", 3, ("tit",)),
    ("Phlm", "PHM", "Philemon", "NT", 1, ("phm", "phile")),
    ("Heb", "HEB", "Hebrews", "NT", 13, ("he",)),
    ("Jas", "JAS", "James", "NT", 5, ("jm", "jam")),
    ("1Pet", "1PE", "1 Peter", "NT", 5, ("1pe", "i peter")),
    ("2Pet", "2PE", "2 Peter", "NT", 3, ("2pe", "ii peter")),
    ("1John", "1JN", "1 John", "NT", 5, ("1jn", "i john")),
    ("2John", "2JN", "2 John", "NT", 1, ("2jn", "ii john")),
    ("3John", "3JN", "3 John", "NT", 1, ("3jn", "iii john")),
    ("Jude", "JUD", "Jude", "NT", 1, ("jud",)),
    ("Rev", "REV", "Revelation", "NT", 22, ("re", "revelation of john", "apocalypse")),
    # Deuterocanon (Catholic Bibles)
    ("Tob", "TOB", "Tobit", "DC", 14, ("tb",)),
    ("Jdt", "JDT", "Judith", "DC", 16, ("jth",)),
    ("1Macc", "1MA", "1 Maccabees", "DC", 16, ("1ma", "i maccabees")),
    ("2Macc", "2MA", "2 Maccabees", "DC", 15, ("2ma", "ii maccabees")),
    ("Wis", "WIS", "Wisdom", "DC", 19, ("wisdom of solomon",)),
    ("Sir", "SIR", "Sirach", "DC", 51, ("ecclesiasticus",)),
    ("Bar", "BAR", "Baruch", "DC", 6, ("ba",)),
]

BOOKS: tuple = tuple(Book(o, u, n, t, c, a) for o, u, n, t, c, a in _TABLE)
ORDER = {b.osis: i for i, b in enumerate(BOOKS)}
_BY_OSIS = {b.osis: b for b in BOOKS}


def _key(s: str) -> str:
    return " ".join(s.lower().replace(".", " ").split())


_LOOKUP: dict = {}
for _b in BOOKS:
    for _name in (_b.osis, _b.usfm, _b.name, *_b.aliases):
        _LOOKUP.setdefault(_key(_name), _b)
        _LOOKUP.setdefault(_key(_name).replace(" ", ""), _b)


def get_book(name: str) -> Book:
    """Resolve 'Genesis', 'Gen', 'GEN', '1 John', '1John', 'Revelation of John'..."""
    b = _BY_OSIS.get(name)
    if b is None:
        k = _key(name)
        b = _LOOKUP.get(k) or _LOOKUP.get(k.replace(" ", ""))
    if b is None:
        raise KeyError(f"Unknown book: {name!r}")
    return b
