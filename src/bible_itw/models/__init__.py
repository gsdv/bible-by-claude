"""Models and how to pick one by name.

    get_model("mlx:mlx-community/Qwen3.5-9B-8bit")   local, open weights, can score
    get_model("anthropic:claude-sonnet-5-5")         Claude API (ANTHROPIC_API_KEY)
    get_model("ollama:qwen3.5:9b")                   local Ollama server
    get_model("openai:<model>")                      OpenAI API (OPENAI_API_KEY)
    get_model("openrouter:<vendor/model>")           OpenRouter (OPENROUTER_API_KEY)
    get_model("openai-compat:<model>", base_url=...) any other OpenAI-format server

Extra keyword options go to the model's constructor (max_tokens, thinking,
effort, temperature, base_url, ...). On the command line: --opt key=value.

To add your own: subclass RecitationModel and call
register_model("myprovider", lambda name, **opts: MyModel(name, **opts)).
"""
from __future__ import annotations

from typing import Callable, Dict

from .base import Recitation, RecitationModel, Score

_FACTORIES: Dict[str, Callable[..., RecitationModel]] = {}


def register_model(provider: str, factory: Callable[..., RecitationModel]) -> None:
    _FACTORIES[provider.lower()] = factory


def _mlx(name, **o):
    from .mlx import MLXModel
    return MLXModel(name, **o)


def _anthropic(name, **o):
    from .anthropic import AnthropicModel
    return AnthropicModel(name, **o)


def _compat(provider, base_url, key_env):
    def make(name, **o):
        from .openai_compat import OpenAICompatModel
        o.setdefault("base_url", base_url)
        o.setdefault("api_key_env", key_env)
        return OpenAICompatModel(name, provider=provider, **o)
    return make


register_model("mlx", _mlx)
register_model("anthropic", _anthropic)
register_model("ollama", _compat("ollama", "http://localhost:11434/v1", None))
register_model("openai", _compat("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"))
register_model("openrouter", _compat("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"))
register_model("openai-compat", _compat("openai-compat", "http://localhost:8000/v1", None))


def get_model(spec: str, **options) -> RecitationModel:
    provider, sep, name = spec.partition(":")
    if not sep or provider.lower() not in _FACTORIES:
        raise KeyError(f"Model spec must be <provider>:<name>; providers: {sorted(_FACTORIES)}")
    return _FACTORIES[provider.lower()](name, **options)


__all__ = ["RecitationModel", "Recitation", "Score", "get_model", "register_model"]
