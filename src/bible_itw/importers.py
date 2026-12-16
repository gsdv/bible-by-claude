"""Build local Bibles (data/translations/<CODE>.json) from downloaded files.

API-based Bibles don't need importing; see sources/api.py."""
from __future__ import annotations

import csv
import json
import re
import urllib.request
from pathlib import Path
from typing import Iterable, Tuple

from .books import get_book
from .paths import RAW_DIR, TRANSLATIONS_DIR
from .refs import chapter_key, norm_chapter

Row = Tuple[str, int, int, str]


def clean(text: str) -> str:
    return " ".join(text.replace("¶", " ").split())


def write_translation(code: str, name: str, source: str, rows: Iterable[Row], prompt_name: str = "",
                      book_names: dict = None) -> Path:
    rows = sorted({(b, norm_chapter(c), v): t for b, c, v, t in rows}.items(),
                  key=lambda kv: (kv[0][0], chapter_key(kv[0][1]), kv[0][2]))
    TRANSLATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = TRANSLATIONS_DIR / f"{code}.json"
    payload = {"code": code, "name": name, "prompt_name": prompt_name or name, "source": source,
               **({"book_names": book_names} if book_names else {}),
               "verses": [[b, c, v, t] for (b, c, v), t in rows]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=0))
    return path


# --- KJV: scrollmapper/bible_databases (public domain text) -----------------

KJV_URL = "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/formats/json/KJV.json"


def import_kjv() -> Path:
    raw = RAW_DIR / "kjv" / "KJV.json"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KJV_URL, raw)
    data = json.loads(raw.read_text())
    rows = []
    stripped = {"title": 0, "acrostic": 0, "endnote": 0}
    for b in data["books"]:
        osis = get_book(b["name"]).osis
        last = (b["chapters"][-1]["chapter"], b["chapters"][-1]["verses"][-1]["verse"])
        for ch in b["chapters"]:
            for v in ch["verses"]:
                text, kind = strip_kjv_editorial(osis, ch["chapter"], v["verse"], clean(v["text"]),
                                                 (ch["chapter"], v["verse"]) == last)
                if kind:
                    stripped[kind] += 1
                rows.append((osis, ch["chapter"], v["verse"], text))
    expected = {"title": len(KJV_TITLED_PSALMS), "acrostic": 22, "endnote": len(KJV_ENDNOTE_BOOKS)}
    if stripped != expected:
        raise ValueError(f"KJV editorial stripping: expected {expected}, got {stripped}")
    return write_translation("KJV", "King James Version (1769)", KJV_URL, rows, prompt_name="King James Version")


# The printed KJV sets Psalm titles, Psalm 119's Hebrew-letter headings and the old endnotes of
# Paul's letters + Hebrews ("Written to the Romans from Corinthus...") apart from the verse text,
# unnumbered. scrollmapper's file glues them onto verse 1 / the last verse, so we take them off.
# Psalms without a title (verse 1 is all verse; "Praise ye the Lord." is real text):
KJV_UNTITLED_PSALMS = {1, 2, 10, 33, 43, 71, 91, 93, 94, 95, 96, 97, 99, 104, 105, 106, 107, 111, 112,
                       113, 114, 115, 116, 117, 118, 119, 135, 136, 137, 146, 147, 148, 149, 150}
KJV_TITLED_PSALMS = set(range(1, 151)) - KJV_UNTITLED_PSALMS
KJV_TITLE_END = {18: "And he said, "}  # title runs past its first sentence
KJV_ENDNOTE_BOOKS = {"Rom", "1Cor", "2Cor", "Gal", "Eph", "Phil", "Col", "1Thess", "2Thess",
                     "1Tim", "2Tim", "Titus", "Phlm", "Heb"}
_ACROSTIC = re.compile(r"^[א-ת] [A-Z]+\. ")
_TITLE = re.compile(r"^.*?[.?] ")


def strip_kjv_editorial(osis: str, chapter: int, verse: int, text: str, last: bool):
    """Return (verse text without editorial matter, what was removed: title/acrostic/endnote/None)."""
    if osis == "Ps" and chapter == 119 and (m := _ACROSTIC.match(text)):
        return text[m.end():], "acrostic"
    if osis == "Ps" and verse == 1 and chapter in KJV_TITLED_PSALMS:
        end = KJV_TITLE_END.get(chapter)
        cut = text.index(end) + len(end) if end else _TITLE.match(text).end()
        return text[cut:], "title"
    if last and osis in KJV_ENDNOTE_BOOKS:
        head, sep, note = text.rpartition("Amen. ")
        if not sep or "written" not in note.lower():
            raise ValueError(f"{osis} {chapter}:{verse}: no endnote found")
        return head + "Amen.", "endnote"
    return text, None


# --- Generic CSV import (for NIV, NABRE, or anything else) -------------------

def import_csv(code: str, name: str, csv_path: str, prompt_name: str = "") -> Path:
    """CSV with header: book,chapter,verse,text (book may be any common name)."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((get_book(r["book"]).osis, norm_chapter(r["chapter"]), int(r["verse"]), clean(r["text"])))
    return write_translation(code.upper(), name, str(csv_path), rows, prompt_name=prompt_name)


# --- Douay-Rheims (Challoner revision, 1899 American edition; public domain) ---
# From eBible.org (engDRA), USFM. Keeps the Vulgate numbering the Douay-Rheims prints: Greek Psalm
# numbers with titles as verse 1, Esther 10:4-16:24 (Greek additions), Daniel 3:24-100 and 13-14,
# Baruch 6 (Letter of Jeremiah), Malachi 4. Not comparable verse-by-verse with the KJV or NABRE.

DRA_URL = "https://eBible.org/Scriptures/engDRA_usfm.zip"
# Book names as the Douay-Rheims prints them. NOT used in prompts: in a Haiku pilot (80 calls), "2 Kings 5:4"
# got the modern 2 Kings verse instead of the Douay 2 Kings (= 2 Samuel), so prompts use modern names.
DOUAY_NAMES = {
    "Josh": "Josue", "1Sam": "1 Kings", "2Sam": "2 Kings", "1Kgs": "3 Kings", "2Kgs": "4 Kings",
    "1Chr": "1 Paralipomenon", "2Chr": "2 Paralipomenon", "Ezra": "1 Esdras", "Neh": "2 Esdras",
    "Tob": "Tobias", "Song": "Canticle of Canticles", "Sir": "Ecclesiasticus", "Isa": "Isaias",
    "Jer": "Jeremias", "Ezek": "Ezechiel", "Hos": "Osee", "Obad": "Abdias", "Jonah": "Jonas",
    "Mic": "Micheas", "Hab": "Habacuc", "Zeph": "Sophonias", "Hag": "Aggeus", "Zech": "Zacharias",
    "Mal": "Malachias", "1Macc": "1 Machabees", "2Macc": "2 Machabees", "Rev": "Apocalypse",
}


def parse_usfm(text: str):
    """One USFM book -> (usfm book code, [(chapter, verse, text)]). Handles the markers eBible uses:
    \\c, \\v, \\w word|attrs\\w*, paragraph/poetry markers; footnotes and cross-refs are dropped."""
    import re
    text = re.sub(r"\\([fx]) .*?\\\1\*", " ", text, flags=re.S)       # footnotes, cross-references
    text = re.sub(r"\\w ([^|\\]*)(\|[^\\]*)?\\w\*", r"\1", text)        # \w word|strong="..."\w*
    book, ch, rows = None, None, []
    for line in text.splitlines():
        m = re.match(r"\\id (\w+)", line)
        if m:
            book = m.group(1)
            continue
        m = re.match(r"\\c (\d+)", line)
        if m:
            ch = int(m.group(1))
            continue
        for vm in re.finditer(r"\\v (\d+) ?(.*?)(?=\\v \d|$)", line):
            rows.append([ch, int(vm.group(1)), vm.group(2)])
        if not re.match(r"\\(v|c|id) ", line) and rows and line.strip() and not re.match(r"\\(h|toc\d|mt\d?|cl|q\d?|p|s\d?|ms\d?)\b", line):
            rows[-1][2] += " " + line                                  # continuation line of a verse
    out = []
    for c, v, t in rows:
        t = re.sub(r"\\\+?[a-z0-9]+\*?", " ", t)                       # any leftover markers
        t = re.sub(r"\s*\[\d? ?[A-Z][a-z]+ \d+\]\s*$", "", t)          # editorial cross-ref "[2 Kings 16]"
        out.append((c, v, clean(t)))
    return book, out


def import_douay_rheims() -> Path:
    import zipfile
    raw = RAW_DIR / "engDRA" / "engDRA_usfm.zip"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        # eBible.org refuses Python's default user agent
        req = urllib.request.Request(DRA_URL, headers={"User-Agent": "bible-by-claude/0.1"})
        raw.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    rows = []
    with zipfile.ZipFile(raw) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".usfm")):
            code, verses = parse_usfm(z.read(name).decode("utf-8-sig"))
            osis = get_book(code).osis
            rows += [(osis, c, v, t) for c, v, t in verses if t]
    # Typo corrections (dra_fixes.json, {"Ps 118:96": text}): eBible's text has scanning errors
    # ("sides" for "sicles", "aware" for "swore"). They were found by comparing it word for word with
    # scrollmapper's DRC and settling each disagreement with drbo.org (two of three agreeing wins; DRC alone
    # modernizes names, Josue -> Joshua, so it never wins by itself), plus a few corrections by hand.
    fixes_path = Path(__file__).with_name("dra_fixes.json")  # shipped with the package (public domain)
    n_fixed = 0
    if fixes_path.exists():
        fixes = json.loads(fixes_path.read_text())
        index = {f"{b} {c}:{v}": i for i, (b, c, v, _) in enumerate(rows)}
        for key, text in fixes.items():
            b, c, v, _ = rows[index[key]]
            rows[index[key]] = (b, c, v, clean(text))
            n_fixed += 1
    books = {r[0] for r in rows}
    if len(books) != 73:
        raise RuntimeError(f"expected 73 books, parsed {len(books)}")
    if len(rows) != len({r[:3] for r in rows}):
        raise RuntimeError("duplicate verse references")
    return write_translation("DRA", "Douay-Rheims Bible (Challoner revision, 1899 American edition)",
                             f"{DRA_URL} + {n_fixed} typo corrections",
                             rows, prompt_name="Douay-Rheims Bible")
