"""The Bible-source plug-in interface.

A source only has to answer one question: "what are the verses of this
chapter?" Everything else (single verses, iteration, next verse, neighbors)
is built on top of that here.

To add a new Bible, subclass BibleSource (or ApiChapterSource for anything
fetched over HTTP), implement `chapter()`, and register it in
sources/__init__.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Optional, Tuple

from ..books import BOOKS, ORDER, get_book
from ..refs import Chapter, Ref, chapter_key, norm_chapter


class BibleSource(ABC):
    code: str = ""  # short id used in results, e.g. "KJV"
    name: str = ""  # full name, e.g. "King James Version (1769)"
    prompt_name: str = ""  # how prompts refer to it, e.g. "King James Version"
    book_names: Dict[str, str] = {}  # OSIS id -> name used in prompts, where it differs ("Song" -> "Song of Songs")

    # --- the one method a plug-in must implement -----------------------------

    @abstractmethod
    def chapter(self, book: str, chapter: Chapter) -> Dict[int, str]:
        """{verse_number: text} for one chapter; {} if this Bible lacks it.
        `book` is an OSIS id ("Gen")."""

    # --- optional overrides ---------------------------------------------------

    def books(self) -> List[str]:
        """OSIS ids this Bible contains, in canonical order. Default: the
        Protestant 66 (override for Catholic Bibles)."""
        return [b.osis for b in BOOKS if b.testament != "DC"]

    def chapters(self, book: str) -> List[Chapter]:
        """Chapters in order: numbered first, then lettered (Esther A-F in the NABRE)."""
        return list(range(1, get_book(book).chapters + 1))

    # --- built on top of chapter() --------------------------------------------

    def get(self, ref) -> Optional[str]:
        ref = Ref.parse(ref)
        return self.chapter(ref.book, ref.chapter).get(ref.verse)

    def label(self, ref: Ref) -> str:
        """How prompts write the reference, using this Bible's book names."""
        name = self.book_names.get(ref.book) or get_book(ref.book).name
        return f"{name} {ref.chapter}:{ref.verse}"

    def refs(self, book: Optional[str] = None, chapter: Optional[Chapter] = None) -> List[Ref]:
        books = [get_book(book).osis] if book else self.books()
        out = []
        for b in books:
            for c in ([norm_chapter(chapter)] if chapter is not None else self.chapters(b)):
                out += [Ref(b, c, v) for v in sorted(self.chapter(b, c))]
        return out

    def iter(self, book: Optional[str] = None, chapter: Optional[Chapter] = None) -> Iterator[Tuple[Ref, str]]:
        for r in self.refs(book, chapter):
            yield r, self.get(r)

    def _window(self, ref: Ref) -> List[Ref]:
        """This chapter plus the chapters on either side, in order."""
        chs = self.chapters(ref.book)
        if ref.chapter not in chs:
            return []
        i = chs.index(ref.chapter)
        return [r for c in chs[max(0, i - 1): i + 2] for r in self.refs(ref.book, c)]

    def next(self, ref) -> Optional[Ref]:
        """The next verse this Bible has after `ref` (works even if it lacks `ref` itself)."""
        ref = Ref.parse(ref)
        for c in self.chapters(ref.book):
            if chapter_key(c) < chapter_key(ref.chapter):
                continue
            later = [r for r in self.refs(ref.book, c) if ref < r]
            if later:
                return later[0]
        for b in self.books():
            if ORDER[b] > ORDER[ref.book]:
                for c in self.chapters(b):
                    rs = self.refs(b, c)
                    if rs:
                        return rs[0]
        return None

    def neighbors(self, ref, span: int = 5) -> Dict[str, str]:
        """{ref_string: text} for up to `span` verses before and after, within the book."""
        ref = Ref.parse(ref)
        window = self._window(ref)
        if ref not in window:
            return {}
        i = window.index(ref)
        near = window[max(0, i - span):i] + window[i + 1:i + 1 + span]
        return {str(r): self.get(r) for r in near}

    def describe(self) -> dict:
        return {"code": self.code, "name": self.name, "kind": type(self).__name__}
