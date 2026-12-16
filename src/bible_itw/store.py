"""Query several Bibles at once. Each one can be any BibleSource (local file or API)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .paths import ROOT, TRANSLATIONS_DIR  # noqa: F401  (re-exported)
from .refs import Ref
from .sources import BibleSource, LocalJsonSource, available_local_codes, get_source

# Backward-compatible names.
Translation = LocalJsonSource
available_codes = available_local_codes


class Library:
    """A verse is returned only from the Bibles that actually contain it."""

    def __init__(self, sources: List[BibleSource]):
        self.sources: Dict[str, BibleSource] = {s.code: s for s in sources}

    @property
    def translations(self) -> Dict[str, BibleSource]:
        return self.sources

    @classmethod
    def load(cls, specs: Optional[List[str]] = None, directory: Path = TRANSLATIONS_DIR) -> "Library":
        """specs: source specs ("KJV", "esv", "apibible:<id>:NIV"); default: every local Bible."""
        directory = Path(directory)
        if not specs:
            return cls([LocalJsonSource.load(c, directory) for c in available_local_codes(directory)])
        out = []
        for spec in specs:
            local = directory / f"{spec.upper()}.json"
            out.append(LocalJsonSource.load(spec, directory) if local.exists() else get_source(spec))
        return cls(out)

    def get(self, ref) -> Dict[str, str]:
        ref = Ref.parse(ref)
        out = {}
        for code, s in self.sources.items():
            text = s.get(ref)
            if text is not None:
                out[code] = text
        return out

    def refs(self, book: Optional[str] = None, chapter: Optional[int] = None) -> List[Ref]:
        return sorted(set().union(*(s.refs(book, chapter) for s in self.sources.values())))

    def iter(self, book: Optional[str] = None, chapter: Optional[int] = None) -> Iterator[tuple]:
        for r in self.refs(book, chapter):
            yield r, self.get(r)

    def next(self, ref) -> Optional[Ref]:
        """Next verse that exists in at least one of the Bibles."""
        found = [n for n in (s.next(ref) for s in self.sources.values()) if n is not None]
        return min(found) if found else None
