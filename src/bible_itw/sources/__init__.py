"""Bible sources and how to pick one by name.

    get_source("KJV")                       local file data/translations/KJV.json
    get_source("esv")                       ESV API (needs ESV_API_KEY)
    get_source("apibible:<bible-id>:NIV")   any Bible on API.Bible (needs API_BIBLE_KEY)

To add your own: write a BibleSource subclass and call
register_source("myname", lambda arg: MySource(arg)).
A spec is "name" or "name:arg"; the part after the first colon is passed to the factory.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

from ..paths import TRANSLATIONS_DIR
from .api import ApiBibleSource, ApiChapterSource, ESVSource
from .base import BibleSource
from .local import LocalJsonSource, available_local_codes

_FACTORIES: Dict[str, Callable[[Optional[str]], BibleSource]] = {}


def register_source(name: str, factory: Callable[[Optional[str]], BibleSource]) -> None:
    _FACTORIES[name.lower()] = factory


def _apibible(arg: Optional[str]) -> BibleSource:
    if not arg or ":" not in arg:
        raise ValueError("Use apibible:<bible-id>:<CODE>, e.g. apibible:78a9f6124f344018-01:NIV")
    bible_id, code = arg.split(":", 1)
    return ApiBibleSource(bible_id, code)


register_source("local", lambda arg: LocalJsonSource.load(arg))
register_source("esv", lambda arg: ESVSource())
register_source("apibible", _apibible)


def get_source(spec: str) -> BibleSource:
    name, _, arg = spec.partition(":")
    factory = _FACTORIES.get(name.lower())
    if factory:
        return factory(arg or None)
    # A bare code like "KJV" means a local file, if one exists.
    if (TRANSLATIONS_DIR / f"{spec.upper()}.json").exists():
        return LocalJsonSource.load(spec)
    raise KeyError(f"Unknown Bible source {spec!r}. Local: {available_local_codes()}; "
                   f"plug-ins: {sorted(_FACTORIES)}")


__all__ = ["BibleSource", "ApiChapterSource", "LocalJsonSource", "ESVSource", "ApiBibleSource",
           "get_source", "register_source", "available_local_codes"]
