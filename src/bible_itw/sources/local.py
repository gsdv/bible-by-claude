"""A Bible stored as a normalized JSON file in data/translations/.

File format:
    {"code": "KJV", "name": "...", "prompt_name": "...", "source": "...",
     "verses": [["Gen", 1, 1, "In the beginning ..."], ...]}
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..books import ORDER
from ..paths import TRANSLATIONS_DIR
from ..refs import Ref, chapter_key, norm_chapter
from .base import BibleSource


class LocalJsonSource(BibleSource):
    def __init__(self, code: str, name: str, verses: Dict[Ref, str], source: str = "", prompt_name: str = "",
                 book_names: Dict[str, str] = None):
        self.code = code
        self.name = name
        self.prompt_name = prompt_name or name
        self.source = source
        self.book_names = dict(book_names or {})
        self.verses = verses
        self._chapters: Dict[tuple, Dict[int, str]] = defaultdict(dict)
        for r, t in verses.items():
            self._chapters[(r.book, r.chapter)][r.verse] = t
        self._books = sorted({r.book for r in verses}, key=ORDER.get)
        by_book = defaultdict(set)
        for b, c in self._chapters:
            by_book[b].add(c)
        self._chapter_lists = {b: sorted(cs, key=chapter_key) for b, cs in by_book.items()}

    @classmethod
    def load(cls, code: str, directory: Path = TRANSLATIONS_DIR) -> "LocalJsonSource":
        data = json.loads((Path(directory) / f"{code.upper()}.json").read_text())
        verses = {Ref(b, norm_chapter(c), v): t for b, c, v, t in data["verses"]}
        return cls(data["code"], data["name"], verses, data.get("source", ""), data.get("prompt_name", ""),
                   data.get("book_names"))

    def chapter(self, book: str, chapter: int) -> Dict[int, str]:
        found = self._chapters.get((book, chapter))
        return dict(found) if found else {}

    def books(self) -> List[str]:
        return self._books

    def chapters(self, book: str) -> List[int]:
        return list(self._chapter_lists.get(book, []))

    def __len__(self) -> int:
        return len(self.verses)


def available_local_codes(directory: Path = TRANSLATIONS_DIR) -> List[str]:
    return sorted(p.stem for p in Path(directory).glob("*.json"))
