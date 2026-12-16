"""Verse references.

Chapters are usually numbers, but some Bibles also have lettered chapters (the NABRE prints
the Greek additions to Esther as chapters A-F). A chapter is therefore an int or a short
uppercase string; numbered chapters sort first, then lettered ones.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from .books import ORDER, get_book

Chapter = Union[int, str]


def norm_chapter(c) -> Chapter:
    """3, "3" -> 3;  "a", "A" -> "A"."""
    if isinstance(c, int):
        return c
    s = str(c).strip()
    return int(s) if s.isdigit() else s.upper()


def chapter_key(c: Chapter):
    return (0, c, "") if isinstance(c, int) else (1, 0, c)


@dataclass(frozen=True)
class Ref:
    book: str  # OSIS id
    chapter: Chapter
    verse: int

    @property
    def sort_key(self):
        return (ORDER[self.book], chapter_key(self.chapter), self.verse)

    def __lt__(self, other: "Ref") -> bool:
        return self.sort_key < other.sort_key

    def __str__(self) -> str:
        return f"{get_book(self.book).name} {self.chapter}:{self.verse}"

    @classmethod
    def parse(cls, s) -> "Ref":
        """'Genesis 1:3', 'Gen 1:3', '1 John 4:8', 'gen.1.3', 'Esther A:1'. Passes a Ref through unchanged."""
        if isinstance(s, Ref):
            return s
        m = re.match(r"^\s*(.+?)[\s.]+(\d+|[A-Fa-f])[:.](\d+)\s*$", s)
        if not m:
            raise ValueError(f"Can't parse reference: {s!r}")
        return cls(get_book(m.group(1)).osis, norm_chapter(m.group(2)), int(m.group(3)))
