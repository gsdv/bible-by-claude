"""Grade a model's recitation of one verse against the reference text.

Everything is computed on normalized text (lowercase, no punctuation), so
"heaven, and the earth." and "heaven and the earth" count as identical.

Main score: word accuracy = 1 - (word edit distance / words in the reference).
1.0 is perfect; it can go below 0 when the model adds many extra words.

Two versions are stored:
  strict   exact KJV spelling ("honour", "every thing")
  lenient  old/British spellings modernized and split compounds aligned
           ("honour" = "honor", "every thing" = "everything"); see spelling.py
Buckets, exact, word_accuracy, word_edits and chrF use the lenient version;
exact_strict, word_accuracy_strict and word_edits_strict keep the strict one.
chrF (character overlap, 0-100) is stored alongside for later analysis.

Buckets (cutoffs are placeholders until calibrated against hand labels):
  verbatim  normalized text is identical to the reference
  close     at most CLOSE_MAX_EDITS word errors, or word accuracy >= CLOSE_MIN_WORD_ACC
  wrong     everything else, with a reason:
              wrong_verse   one of the 5 verses before/after matches clearly better
                            AND the answer has that verse's distinctive words
                            (see "Wrong-verse guard" below)
              empty         no usable output
              no_match      anything else

A "partial" bucket can be added back later from the stored numbers
(word_accuracy, chrf) without rerunning the model.

Wrong-verse guard. Formulaic passages (genealogies, "And the evening and the
morning were the Nth day") share most of their words, so a generic answer can
look like a neighbor. A neighbor only counts if:
  1. it beats the target (word accuracy >= NEIGHBOR_MIN_WORD_ACC and at least
     NEIGHBOR_MARGIN above the target's), and
  2. the answer contains at least DISTINCT_MIN_COVERAGE of the neighbor's
     distinctive words: words of the neighbor found in no other verse of the
     window (the target or the other neighbors), so shared formula wording
     drops out and names, numbers and specifics remain. A neighbor with no
     distinctive words can't be told apart and never counts.
Tie-breaker: among qualifying neighbors, the one with the highest coverage
(then word accuracy) wins; if the top two are within TIE_COVERAGE and
TIE_WORD_ACC of each other, the match is ambiguous and isn't flagged.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .spelling import lenient_pair

CLOSE_MAX_EDITS = 2
CLOSE_MIN_WORD_ACC = 0.90
NEIGHBOR_MARGIN = 0.10  # a neighbor's word accuracy must beat the target's by this much
NEIGHBOR_MIN_WORD_ACC = 0.50  # and be at least this high, to count as wrong_verse
DISTINCT_MIN_COVERAGE = 0.50  # share of the neighbor's distinctive words the answer must contain
TIE_COVERAGE = 0.10  # top two qualifying neighbors this close in coverage...
TIE_WORD_ACC = 0.05  # ...and in word accuracy are an ambiguous match


# --- cleanup -----------------------------------------------------------------

_REF_PREFIX = re.compile(
    r"^\s*(?:[1-3]\s*)?[A-Za-z][A-Za-z ]{1,30}?\s+\d+\s*[:.]\s*\d+\s*(?:\((?:KJV|King James Version)\))?\s*[-:–—]?\s*"
)
_VERSE_NUM_PREFIX = re.compile(r"^\s*[\[(]?\d{1,3}[\])]?[.:]?\s+")
_QUOTES = "\"'“”‘’«»"


def strip_wrapping(text: str) -> str:
    """Remove things the model was told not to add: a leading reference,
    a leading verse number, surrounding quotes, and a trailing (KJV) tag."""
    t = text.strip()
    t = _REF_PREFIX.sub("", t, count=1)
    t = _VERSE_NUM_PREFIX.sub("", t, count=1)
    t = re.sub(r"\s*[-–—]?\s*\(?(?:KJV|King James Version)\)?\s*$", "", t)
    if len(t) >= 2 and t[0] in _QUOTES and t[-1] in _QUOTES:
        t = t[1:-1]
    return t.strip()


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("æ", "ae").replace("œ", "oe")  # "Cæsar" -> "caesar"; spelling.py maps names onward
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^\w\s']", " ", t)  # drop punctuation, keep apostrophes
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)  # but not stray quote marks
    return " ".join(t.split())


# --- similarity measures ---------------------------------------------------------

def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (0-100), whitespace ignored, as in sacrebleu's chrF."""
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    if not h or not r:
        return 100.0 if h == r else 0.0
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        hc = Counter(h[i:i + n] for i in range(len(h) - n + 1))
        rc = Counter(r[i:i + n] for i in range(len(r) - n + 1))
        if not hc or not rc:
            continue
        overlap = sum((hc & rc).values())
        precisions.append(overlap / sum(hc.values()))
        recalls.append(overlap / sum(rc.values()))
    if not precisions:
        return 0.0
    p, rec = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + rec == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * rec / (b2 * p + rec)


def word_edit_distance(a: List[str], b: List[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1]


# --- grade -----------------------------------------------------------------

@dataclass
class Grade:
    bucket: str
    reason: str
    exact: bool  # lenient
    chrf: float  # lenient
    word_accuracy: float  # lenient: 1 - word edit distance / reference length (can go below 0)
    word_edits: int  # lenient
    exact_strict: bool
    word_accuracy_strict: float
    word_edits_strict: int
    ref_words: int  # strict word count of the reference
    out_words: int  # strict word count of the output
    best_neighbor: Optional[str] = None
    best_neighbor_word_accuracy: Optional[float] = None
    neighbor_word_accuracy: Dict[str, float] = field(default_factory=dict)
    neighbor_chrf: Dict[str, float] = field(default_factory=dict)
    wrong_verse_of: Optional[str] = None  # the neighbor the answer was judged to be (reason wrong_verse)
    neighbor_distinct_coverage: Dict[str, Optional[float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def distinct_coverage(out_words: List[str], nb_words: List[str], other_verses: List[List[str]]) -> Optional[float]:
    """Share of the neighbor's distinctive words that appear in the answer.

    Distinctive = words of the neighbor found in none of `other_verses` (the target and
    the other neighbors). Formula wording shared across the window drops out, leaving
    names, numbers and other specifics. None if the neighbor has no distinctive words."""
    from .spelling import modernize

    seen = {modernize(w) for v in other_verses for w in v}
    distinct = {modernize(w) for w in nb_words} - seen
    if not distinct:
        return None
    out = {modernize(w) for w in out_words}
    return len(distinct & out) / len(distinct)


def pick_wrong_verse(acc: float, nb_acc: Dict[str, float], nb_cov: Dict[str, Optional[float]]) -> Optional[str]:
    """The neighbor the answer really is, or None (no clear, distinctive match)."""
    qualifying = [k for k, a in nb_acc.items()
                  if a >= NEIGHBOR_MIN_WORD_ACC and a > acc + NEIGHBOR_MARGIN
                  and nb_cov.get(k) is not None and nb_cov[k] >= DISTINCT_MIN_COVERAGE]
    if not qualifying:
        return None
    ranked = sorted(qualifying, key=lambda k: (nb_cov[k], nb_acc[k]), reverse=True)
    if len(ranked) > 1:
        a, b = ranked[0], ranked[1]
        if nb_cov[a] - nb_cov[b] < TIE_COVERAGE and abs(nb_acc[a] - nb_acc[b]) < TIE_WORD_ACC:
            return None  # can't tell which neighbor it is
    return ranked[0]


def word_accuracy(out_words: List[str], ref_words: List[str]) -> float:
    return 1 - word_edit_distance(out_words, ref_words) / max(len(ref_words), 1)


def _lenient_compare(out_w: List[str], ref_w: List[str]):
    """(edits, accuracy, out_text, ref_text) after modernizing spelling and aligning compounds."""
    o, r = lenient_pair(out_w, ref_w)
    edits = word_edit_distance(o, r)
    return edits, 1 - edits / max(len(r), 1), " ".join(o), " ".join(r)


def grade(output: str, reference: str, neighbors: Optional[Dict[str, str]] = None) -> Grade:
    """neighbors: {ref_string: text} for nearby verses (5 before and 5 after)."""
    out_n = normalize(strip_wrapping(output))
    ref_n = normalize(reference)
    out_w, ref_w = out_n.split(), ref_n.split()
    edits_strict = word_edit_distance(out_w, ref_w)
    edits, acc, out_l, ref_l = _lenient_compare(out_w, ref_w)

    nb_acc, nb_chrf, nb_cov = {}, {}, {}
    nb_words = {k: normalize(v).split() for k, v in (neighbors or {}).items()}
    for k, v_w in nb_words.items():
        _, nb_a, o_l, v_l = _lenient_compare(out_w, v_w)
        nb_acc[k] = round(nb_a, 4)
        nb_chrf[k] = round(chrf(o_l, v_l), 2)
        others = [ref_w] + [w for k2, w in nb_words.items() if k2 != k]
        cov = distinct_coverage(out_w, v_w, others)
        nb_cov[k] = None if cov is None else round(cov, 4)
    best = max(nb_acc, key=nb_acc.get) if nb_acc else None
    best_acc = nb_acc[best] if best else None
    wrong_of = pick_wrong_verse(acc, nb_acc, nb_cov) if out_w else None

    base = dict(
        exact=out_l == ref_l,
        chrf=round(chrf(out_l, ref_l), 2),
        word_accuracy=round(acc, 4),
        word_edits=edits,
        exact_strict=out_n == ref_n,
        word_accuracy_strict=round(1 - edits_strict / max(len(ref_w), 1), 4),
        word_edits_strict=edits_strict,
        ref_words=len(ref_w),
        out_words=len(out_w),
        best_neighbor=best,
        best_neighbor_word_accuracy=best_acc,
        neighbor_word_accuracy=nb_acc,
        neighbor_chrf=nb_chrf,
        neighbor_distinct_coverage=nb_cov,
    )
    if not out_w:
        return Grade(bucket="wrong", reason="empty", **base)
    if out_l == ref_l:
        return Grade(bucket="verbatim", reason="exact", **base)
    if wrong_of is not None:
        return Grade(bucket="wrong", reason="wrong_verse", wrong_verse_of=wrong_of, **base)
    if edits <= CLOSE_MAX_EDITS or acc >= CLOSE_MIN_WORD_ACC:
        return Grade(bucket="close", reason="few_word_errors", **base)
    return Grade(bucket="wrong", reason="no_match", **base)
