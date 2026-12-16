"""Claude models via the Anthropic API (official `anthropic` SDK).

Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login` profile).

No tools are sent, so the model can't search the web. Two things differ from
local models and are recorded with every run:
  - Temperature can't be set on current Claude models, so answers aren't
    guaranteed to repeat exactly.
  - Thinking can't be turned off on some models (Opus 5.5, Fable, Mythos);
    there it runs at low effort instead.
Server-side refusal fallbacks are deliberately NOT enabled: a fallback would
answer with a different model and contaminate the results. A refusal is
recorded as a refusal.
"""
from __future__ import annotations

from typing import Optional

from ..prompts import Prompt
from .base import Recitation, RecitationModel

# Models where thinking is always on: the request omits `thinking` and lowers effort.
_ALWAYS_THINKS = ("claude-opus-5-5", "claude-fable-", "claude-mythos-")
# Models whose "thinking off" switch is {"type": "between_tools"} rather than "disabled".
_BETWEEN_TOOLS = ("claude-sonnet-5-5",)


def thinking_params(model: str, thinking: str, effort: Optional[str]) -> dict:
    """Request fields for the requested thinking mode, plus a note on what actually happens."""
    params: dict = {}
    if thinking == "on":
        params["thinking"] = {"type": "adaptive"}
        note = "on (adaptive)"
    elif model.startswith(_ALWAYS_THINKS):
        effort = effort or "low"
        note = f"on (cannot be disabled on this model), effort {effort}"
    elif model.startswith(_BETWEEN_TOOLS):
        if effort in ("xhigh", "max"):
            raise ValueError(f"{model} can't turn thinking off at effort {effort}")
        params["thinking"] = {"type": "between_tools"}
        note = "off"
    else:
        params["thinking"] = {"type": "disabled"}
        note = "off"
    if effort:
        params["output_config"] = {"effort": effort}
    return {"params": params, "note": note}


class AnthropicModel(RecitationModel):
    def __init__(self, model: str, max_tokens: int = 4000, thinking: str = "off",
                 effort: Optional[str] = None, client=None):
        self.model = model
        self.spec = f"anthropic:{model}"
        self.max_tokens = int(max_tokens)  # room for thinking on models that always think
        self.thinking = thinking
        tp = thinking_params(model, thinking, effort)
        self.extra, self.thinking_note = tp["params"], tp["note"]
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def request_params(self, prompt: Prompt) -> dict:
        """The exact Messages API request for a prompt; used by live calls and the Batch API alike."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
            **self.extra,
        }

    def recite(self, prompt: Prompt) -> Recitation:
        return self.parse(self.client.messages.create(**self.request_params(prompt)))

    @staticmethod
    def parse(resp) -> Recitation:
        """Turn a Message (live or from a batch result) into a Recitation."""
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        meta = {
            "stop_reason": resp.stop_reason,
            "served_model": resp.model,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "thinking_blocks": sum(1 for b in resp.content if b.type == "thinking"),
            "request_id": getattr(resp, "_request_id", None),
        }
        if resp.stop_reason == "refusal" and getattr(resp, "stop_details", None):
            meta["refusal_category"] = resp.stop_details.category
        return Recitation(text, meta)

    def describe(self) -> dict:
        return {**super().describe(), "model": self.model, "max_tokens": self.max_tokens,
                "thinking_requested": self.thinking, "thinking": self.thinking_note,
                "request_extra": self.extra, "decoding": "provider default (temperature not settable)",
                "tools": "none", "fallbacks": "disabled"}
