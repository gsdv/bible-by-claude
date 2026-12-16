"""The model plug-in interface.

A model has to do one thing: given a Prompt (system + user text), return the
text it recites. Models that expose token probabilities (local open-weight
models) can also implement `score()`.

To add a new model provider, subclass RecitationModel and register it in
models/__init__.py.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from ..prompts import Prompt  # noqa: F401


@dataclass
class Recitation:
    text: str
    meta: dict = field(default_factory=dict)  # stop reason, token counts, served model, ...

    @property
    def refused(self) -> bool:
        return self.meta.get("stop_reason") == "refusal"


@dataclass
class Score:
    """Teacher-forced probabilities of the reference text (open models only)."""

    tokens: List[str]
    logprobs: List[float]  # natural log p(token | prompt, previous tokens)
    is_top1: List[bool]  # was each reference token the model's greedy choice?

    @property
    def total(self) -> float:
        return sum(self.logprobs)

    @property
    def mean(self) -> float:
        return self.total / len(self.logprobs)

    @property
    def top1_rate(self) -> float:
        return sum(self.is_top1) / len(self.is_top1)


class RecitationModel(ABC):
    spec: str = ""  # e.g. "mlx:mlx-community/Qwen3.5-9B-8bit"
    supports_scoring: bool = False

    @abstractmethod
    def recite(self, prompt: Prompt) -> Recitation:
        """Answer the prompt once, deterministically where the provider allows it."""

    def recite_batch(self, prompts: List[Prompt]) -> List[Recitation]:
        """Answer several independent prompts. Must return one Recitation per
        prompt, in the same order. Default: one at a time."""
        return [self.recite(p) for p in prompts]

    def score(self, prompt: Prompt, text: str) -> Score:
        raise NotImplementedError(f"{type(self).__name__} can't score text")

    def score_batch(self, prompts: List[Prompt], texts: List[str]) -> List[Score]:
        """Score several (prompt, text) pairs, same order. Default: one at a time."""
        return [self.score(p, t) for p, t in zip(prompts, texts)]

    def describe(self) -> dict:
        """Everything about how the model was called; saved with every run."""
        return {"spec": self.spec, "kind": type(self).__name__, "supports_scoring": self.supports_scoring}


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks some open models print inline."""
    return _THINK.sub("", text).strip()
