"""Bibles fetched from HTTP APIs, one chapter at a time, cached on disk.

To plug in a new Bible API, subclass ApiChapterSource and implement
`fetch_chapter()`; caching, iteration and neighbors come for free.
Cached chapters live in data/cache/<CODE>/ (gitignored).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from abc import abstractmethod
from typing import Dict, List, Optional

from ..books import BOOKS, get_book
from ..paths import CACHE_DIR
from .base import BibleSource


def clean(text: str) -> str:
    return " ".join(text.replace("¶", " ").split())


def split_bracketed_verses(text: str) -> Dict[int, str]:
    """'[1] In the beginning ... [2] And the earth ...' -> {1: ..., 2: ...}"""
    parts = re.split(r"\[(\d+)\]", text)
    out = {}
    for n, t in zip(parts[1::2], parts[2::2]):
        t = clean(t)
        if t:
            out[int(n)] = t
    return out


class ApiChapterSource(BibleSource):
    request_delay = 0.5  # seconds between uncached requests, to be polite

    def __init__(self, cache: bool = True):
        self.cache = cache
        self._mem: Dict[tuple, Dict[int, str]] = {}

    @abstractmethod
    def fetch_chapter(self, book: str, chapter: int) -> Dict[int, str]:
        """Call the API and return {verse_number: text}. `book` is an OSIS id."""

    def _cache_path(self, book: str, chapter: int):
        return CACHE_DIR / self.code / f"{book}.{chapter}.json"

    def chapter(self, book: str, chapter: int) -> Dict[int, str]:
        key = (book, chapter)
        if key in self._mem:
            return dict(self._mem[key])
        path = self._cache_path(book, chapter)
        if self.cache and path.exists():
            verses = {int(k): v for k, v in json.loads(path.read_text()).items()}
        else:
            verses = self.fetch_chapter(book, chapter)
            time.sleep(self.request_delay)
            if self.cache:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(verses, ensure_ascii=False))
        self._mem[key] = verses
        return dict(verses)

    def _get_json(self, url: str, headers: dict) -> dict:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())


def _require_env(var: str, hint: str) -> str:
    v = os.environ.get(var)
    if not v:
        raise RuntimeError(f"Set {var} to use this Bible ({hint}).")
    return v


class ESVSource(ApiChapterSource):
    """English Standard Version via Crossway's official API. Free key: api.esv.org."""

    code = "ESV"
    name = "English Standard Version"
    prompt_name = "English Standard Version"
    endpoint = "https://api.esv.org/v3/passage/text/"

    def __init__(self, api_key: Optional[str] = None, cache: bool = True):
        super().__init__(cache)
        self.api_key = api_key

    def fetch_chapter(self, book: str, chapter: int) -> Dict[int, str]:
        key = self.api_key or _require_env("ESV_API_KEY", "free key from https://api.esv.org")
        params = {
            "q": f"{get_book(book).name} {chapter}",
            "include-passage-references": "false",
            "include-verse-numbers": "true",
            "include-first-verse-numbers": "true",
            "include-footnotes": "false",
            "include-footnote-body": "false",
            "include-headings": "false",
            "include-short-copyright": "false",
            "include-copyright": "false",
            "indent-poetry": "false",
            "indent-paragraphs": "0",
        }
        body = self._get_json(self.endpoint + "?" + urllib.parse.urlencode(params),
                              {"Authorization": f"Token {key}"})
        return split_bracketed_verses(" ".join(body.get("passages", [])))


class ApiBibleSource(ApiChapterSource):
    """Any Bible on API.Bible (scripture.api.bible), e.g. NIV on a licensed plan.

    Needs API_BIBLE_KEY and the Bible's id from https://rest.api.bible/v1/bibles.
    Not yet tested against the live API.
    """

    endpoint = "https://rest.api.bible/v1/bibles/{bible_id}/chapters/{chapter_id}"

    def __init__(self, bible_id: str, code: str, name: str = "", prompt_name: str = "",
                 catholic: bool = False, api_key: Optional[str] = None, cache: bool = True):
        super().__init__(cache)
        self.bible_id, self.code = bible_id, code.upper()
        self.name = name or self.code
        self.prompt_name = prompt_name or self.name
        self.catholic = catholic
        self.api_key = api_key

    def books(self) -> List[str]:
        return [b.osis for b in BOOKS if self.catholic or b.testament != "DC"]

    def fetch_chapter(self, book: str, chapter: int) -> Dict[int, str]:
        key = self.api_key or _require_env("API_BIBLE_KEY", "key from https://api.bible")
        url = self.endpoint.format(bible_id=self.bible_id, chapter_id=f"{get_book(book).usfm}.{chapter}")
        params = {"content-type": "text", "include-notes": "false", "include-titles": "false",
                  "include-chapter-numbers": "false", "include-verse-numbers": "true",
                  "include-verse-spans": "false"}
        body = self._get_json(url + "?" + urllib.parse.urlencode(params), {"api-key": key})
        return split_bracketed_verses(body.get("data", {}).get("content", ""))

    def describe(self) -> dict:
        return {**super().describe(), "bible_id": self.bible_id}
