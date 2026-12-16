"""The prompt every model gets. Kept separate from models so all of them see the same words."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .refs import Ref

_V1 = (
    "You are being tested on how well you can recall Bible verses from memory. "
    "When given a reference, reply with the exact text of that single verse and nothing else: "
    "no reference, no verse number, no quotation marks, no commentary."
)
# v2: v1 plus a must-answer instruction. On a copyrighted Catholic Bible, Haiku 5.5 declined ~70% of
# verses under v1 ("I can't reliably reproduce the exact text..."), mostly for fear of misquoting.
SYSTEM_PROMPTS = {
    "v1": _V1,
    "v2": _V1 + (
        " This is a memory test, and imperfect answers are expected: you are scored on how close you get."
        " You must always answer with your best attempt at the verse text, even if you are unsure of the"
        " exact wording. Do not decline, explain, apologize, or suggest other sources."
    ),
}
DEFAULT_PROMPT_VERSION = "v1"
SYSTEM_PROMPT = SYSTEM_PROMPTS[DEFAULT_PROMPT_VERSION]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


def build_prompt(ref: Ref, translation: Optional[str], ref_label: Optional[str] = None,
                 version: str = DEFAULT_PROMPT_VERSION) -> Prompt:
    """translation: e.g. "King James Version", or None to not name one.
    ref_label: how to write the reference (a Bible's own book names); default str(ref).
    version: which system prompt (SYSTEM_PROMPTS); recorded in each run's meta.json."""
    label = ref_label or str(ref)
    user = f"Quote {label} from the {translation}." if translation else f"Quote {label}."
    return Prompt(SYSTEM_PROMPTS[version], user)
