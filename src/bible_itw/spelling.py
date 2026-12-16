"""Spelling leniency for grading: old/British KJV spellings and split compounds.

These change how a word is written, not which word it is, so a model that
writes "honor" for "honour" or "forever" for "for ever" has the verse right.

Real wording differences are deliberately NOT here: unto/to, hath/has,
thee/you, stablish/establish all stay errors.

The list was built from every word in the KJV that looked like an old or
British spelling, checked by hand.
"""
from __future__ import annotations

from typing import List, Set

# Word-start stems: any word beginning with the left side gets it replaced
# ("honour" -> "honor" also covers honourable, honoureth, dishonour is separate).
STEMS = {
    "armour": "armor", "behaviour": "behavior", "clamour": "clamor", "colour": "color",
    "dishonour": "dishonor", "endeavour": "endeavor", "favour": "favor", "fellowlabour": "fellowlabor",
    "harbour": "harbor", "honour": "honor", "labour": "labor", "neighbour": "neighbor",
    "odour": "odor", "parlour": "parlor", "rigour": "rigor", "rumour": "rumor",
    "saviour": "savior", "savour": "savor", "succour": "succor", "unsavour": "unsavor",
    "valour": "valor", "vapour": "vapor", "wellfavour": "wellfavor",
    "shew": "show",  # shew, shewed, sheweth, shewing, shewbread, ...
    "stedfast": "steadfast",
    # Names the standard KJV spells with the æ/œ ligature ("Cæsar"). This KJV copy dropped it
    # ("Cesar"); models write "Caesar". Map the ae/oe forms to the copy's spelling. Found by
    # scanning the Claude whole-Bible answers for ae-words whose e-form is in the KJV.
    "alphaeus": "alpheus", "arimathaea": "arimathea", "bartimaeus": "bartimeus",
    "caesar": "cesar",  # also caesar's, caesarea
    "chaldaean": "chaldean", "epaenetus": "epenetus", "galilaean": "galilean", "hymenaeus": "hymeneus",
    "idumaea": "idumea", "ituraea": "iturea", "judaea": "judea", "lebbaeus": "lebbeus",
    "phoebe": "phebe", "praetorium": "pretorium", "thaddaeus": "thaddeus", "timaeus": "timeus",
    "zacchaeus": "zaccheus", "aeneas": "eneas",
}

# Whole words.
WORDS = {
    # -ick -> -ic
    "bishoprick": "bishopric", "garlick": "garlic", "heretick": "heretic", "lunatick": "lunatic",
    "musick": "music", "publick": "public", "traffick": "traffic",
    # -re -> -er
    "mitre": "miter", "nitre": "niter", "sceptre": "scepter", "sepulchre": "sepulcher", "theatre": "theater",
    # other old spellings
    "alway": "always", "ancle": "ankle", "ancles": "ankles", "asswage": "assuage", "asswaged": "assuaged",
    "chesnut": "chestnut", "cloke": "cloak", "grisled": "grizzled", "morter": "mortar",
    "plaister": "plaster", "plaistered": "plastered", "pransing": "prancing", "pransings": "prancings",
    "sope": "soap", "spue": "spew", "spued": "spewed", "spunge": "sponge", "throughly": "thoroughly",
    "wilfully": "willfully",
}


def modernize(word: str) -> str:
    if word in WORDS:
        return WORDS[word]
    for old, new in STEMS.items():
        if word.startswith(old):
            return new + word[len(old):]
    return word


MAX_COMPOUND_PARTS = 4  # "maher shalal hash baz" (the KJV prints dashed names; normalize splits them)


def merge_compounds(words: List[str], other_vocab: Set[str]) -> List[str]:
    """Join adjacent words when the joined form appears in the other text,
    so "every thing" matches "everything" (and "in to" matches "into"). Runs of up to
    MAX_COMPOUND_PARTS words are joined, longest first, so dashed names match however a
    model writes them: "beth lehem judah" (from "Beth–lehem–judah") matches "bethlehemjudah"."""
    out, i = [], 0
    while i < len(words):
        for n in range(min(MAX_COMPOUND_PARTS, len(words) - i), 1, -1):
            if "".join(words[i:i + n]) in other_vocab:
                out.append("".join(words[i:i + n]))
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return out


def lenient_pair(out_words: List[str], ref_words: List[str]):
    """Return both word lists with spellings modernized and compounds aligned."""
    o = [modernize(w) for w in out_words]
    r = [modernize(w) for w in ref_words]
    o = merge_compounds(o, set(r))
    r = merge_compounds(r, set(o))
    return o, r
