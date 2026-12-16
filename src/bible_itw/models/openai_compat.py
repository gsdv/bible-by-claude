"""Any server that speaks the OpenAI chat-completions format: Ollama, LM Studio,
vLLM, llama.cpp's server, OpenRouter, OpenAI itself, ...

Plain HTTP, no extra dependency. No tools are sent.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional

from ..prompts import Prompt
from .base import Recitation, RecitationModel, strip_think


class OpenAICompatModel(RecitationModel):
    def __init__(self, model: str, base_url: str, api_key_env: Optional[str] = None,
                 temperature: float = 0.0, max_tokens: int = 512, provider: str = "openai-compat",
                 extra_body: Optional[dict] = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.extra_body = extra_body or {}
        self.spec = f"{provider}:{model}"

    def _post(self, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"Set {self.api_key_env} to use {self.spec}")
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())

    def recite(self, prompt: Prompt) -> Recitation:
        body = self._post({
            "model": self.model,
            "messages": [{"role": "system", "content": prompt.system},
                         {"role": "user", "content": prompt.user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        })
        choice = body["choices"][0]
        text = choice["message"].get("content") or ""
        usage = body.get("usage", {})
        return Recitation(strip_think(text), {
            "stop_reason": choice.get("finish_reason"),
            "served_model": body.get("model"),
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        })

    def describe(self) -> dict:
        return {**super().describe(), "model": self.model, "base_url": self.base_url,
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                "extra_body": self.extra_body, "tools": "none"}
