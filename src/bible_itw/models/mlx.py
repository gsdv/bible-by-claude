"""Local open-weight models via MLX on Apple silicon (any mlx-community model).

Batching: `recite_batch` runs several independent prompts through the model
side by side (mlx_lm.batch_generate); each prompt still sees only itself.
`score_batch` does the same for teacher-forced scoring, padding on the right,
which can't affect earlier positions in a causal model.

Prefix caching (batched paths, on by default): every prompt starts with the
same tokens (the system prompt and chat template). Those are run through the
model once per batch, and each prompt then starts from its own copy of that
state, so only the verse-specific tail is processed. Copies never share
mutable state. Turn it off with prefix_cache=False.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..prompts import Prompt
from .base import Recitation, RecitationModel, Score, strip_think


def common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    """Length of the longest token prefix shared by every sequence."""
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(n):
        t = first[i]
        if any(s[i] != t for s in seqs):
            return i
    return n


class MLXModel(RecitationModel):
    supports_scoring = True

    def __init__(self, model_id: str, max_tokens: int = 256, thinking: str = "off",
                 score_batch_size: int = 16, prefix_cache: bool = True):
        from mlx_lm import load  # lazy: the rest of the package works without MLX

        self.model_id = model_id
        self.spec = f"mlx:{model_id}"
        self.max_tokens = int(max_tokens)
        self.thinking = thinking
        self.score_batch_size = int(score_batch_size)
        self.prefix_cache = prefix_cache if isinstance(prefix_cache, bool) else str(prefix_cache).lower() != "false"
        self.model, self.tokenizer = load(model_id)
        self._prefix_states: dict = {}  # prefix token tuple -> per-layer state (batch 1)

    # --- prompt encoding (shared by every path so they see identical tokens) ---

    def prompt_text(self, prompt: Prompt) -> str:
        messages = [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}]
        # enable_thinking is read by Qwen-style chat templates and ignored by others.
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=self.thinking != "off"
        )

    def prompt_ids(self, prompt: Prompt) -> List[int]:
        """Token ids exactly as mlx_lm.generate would encode the prompt string."""
        text = self.prompt_text(prompt)
        bos = self.tokenizer.bos_token
        add_special = bos is None or not text.startswith(bos)
        return list(self.tokenizer.encode(text, add_special_tokens=add_special))

    def _sampler(self):
        from mlx_lm.sample_utils import make_sampler
        return make_sampler(temp=0.0)  # greedy

    # --- prefix cache ---------------------------------------------------------------

    def _shared_prefix(self, prompt_id_lists: List[List[int]]) -> int:
        """Tokens to take from the cache: the shared prefix, leaving >= 1 token per prompt to process."""
        if not self.prefix_cache:
            return 0
        return min(common_prefix_len(prompt_id_lists), min(len(p) for p in prompt_id_lists) - 1)

    def _prefix_state(self, prefix: Tuple[int, ...]) -> list:
        """Per-layer cache state after running `prefix` (batch size 1). Computed once per prefix."""
        state = self._prefix_states.get(prefix)
        if state is None:
            import mlx.core as mx
            from mlx_lm.models.cache import make_prompt_cache

            cache = make_prompt_cache(self.model)
            self.model(mx.array([list(prefix)]), cache=cache)
            state = [self._snapshot(c) for c in cache]
            mx.eval([a for s in state for a in s[1] if a is not None])
            if len(self._prefix_states) > 16:
                self._prefix_states.clear()
            self._prefix_states[prefix] = state
        return state

    @staticmethod
    def _snapshot(c):
        from mlx_lm.models.cache import ArraysCache, KVCache

        if isinstance(c, KVCache):
            return ("kv", [c.keys[..., :c.offset, :], c.values[..., :c.offset, :]], c.offset)
        if isinstance(c, ArraysCache):
            return ("arrays", list(c.cache), None)
        raise TypeError(f"prefix caching doesn't support {type(c).__name__}; use prefix_cache=False")

    def _cache_from(self, state, batch: int = 1) -> list:
        """A fresh cache holding the prefix state, repeated `batch` times along the batch axis.
        Every array is a new slice/copy, so later in-place cache writes never touch the source."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        def rep(a):
            return None if a is None else (mx.repeat(a, batch, axis=0) if batch > 1 else a[:])

        cache = make_prompt_cache(self.model)
        for c, (kind, arrays, offset) in zip(cache, state):
            if kind == "kv":
                c.keys, c.values = rep(arrays[0]), rep(arrays[1])
                c.offset = offset
            else:
                c.cache = [rep(a) for a in arrays]
        return cache

    # --- recitation ---------------------------------------------------------------

    def recite(self, prompt: Prompt) -> Recitation:
        from mlx_lm import generate

        out = generate(self.model, self.tokenizer, self.prompt_ids(prompt),
                       max_tokens=self.max_tokens, sampler=self._sampler())
        return Recitation(strip_think(out), {"raw": out} if "<think>" in out else {})

    def recite_batch(self, prompts: List[Prompt]) -> List[Recitation]:
        if len(prompts) == 1:
            return [self.recite(prompts[0])]
        from mlx_lm import batch_generate

        ids = [self.prompt_ids(p) for p in prompts]
        k = self._shared_prefix(ids)
        kwargs = {}
        if k > 0:
            state = self._prefix_state(tuple(ids[0][:k]))
            kwargs["prompt_caches"] = [self._cache_from(state) for _ in ids]
            ids = [p[k:] for p in ids]
        resp = batch_generate(self.model, self.tokenizer, ids, max_tokens=self.max_tokens,
                              sampler=self._sampler(), completion_batch_size=len(ids),
                              prefill_batch_size=len(ids), **kwargs)
        if len(resp.texts) != len(prompts):
            raise RuntimeError(f"batch_generate returned {len(resp.texts)} answers for {len(prompts)} prompts")
        return [Recitation(strip_think(t), {"raw": t} if "<think>" in t else {}) for t in resp.texts]

    # --- scoring --------------------------------------------------------------

    def _score_rows(self, pairs, cached: int = 0) -> List[Score]:
        """pairs: [(prompt_ids, target_ids)], scored in one forward pass.
        cached: number of leading prompt tokens (shared by all rows) taken from the prefix cache."""
        import mlx.core as mx

        seqs = [p[cached:] + t for p, t in pairs]
        width = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id or 0
        batch = mx.array([s + [pad] * (width - len(s)) for s in seqs])
        cache = None
        if cached:
            cache = self._cache_from(self._prefix_state(tuple(pairs[0][0][:cached])), batch=len(pairs))
        logits = self.model(batch, cache=cache)  # right padding can't change earlier positions
        out = []
        for i, (p, t) in enumerate(pairs):
            # Within the processed tokens, position j predicts j+1, so target token k
            # (at index len(p)-cached+k) is predicted at len(p)-cached+k-1.
            start = len(p) - cached - 1
            pred = logits[i, start:start + len(t)].astype(mx.float32)
            logp = pred - mx.logsumexp(pred, axis=-1, keepdims=True)
            tgt = mx.array(t)
            chosen = mx.take_along_axis(logp, tgt[:, None], axis=-1)[:, 0]
            top1 = mx.argmax(pred, axis=-1) == tgt
            mx.eval(chosen, top1)
            out.append(Score([self.tokenizer.decode([x]) for x in t], chosen.tolist(), top1.tolist()))
        return out

    def _pair(self, prompt: Prompt, text: str):
        target = list(self.tokenizer.encode(text, add_special_tokens=False))
        if not target:
            raise ValueError("can't score empty text")
        return self.prompt_ids(prompt), target

    def score(self, prompt: Prompt, text: str) -> Score:
        return self._score_rows([self._pair(prompt, text)])[0]

    def score_batch(self, prompts: List[Prompt], texts: List[str]) -> List[Score]:
        if len(prompts) != len(texts):
            raise ValueError("prompts and texts must have the same length")
        pairs = [self._pair(p, t) for p, t in zip(prompts, texts)]
        out: List[Score] = []
        for i in range(0, len(pairs), self.score_batch_size):
            group = pairs[i:i + self.score_batch_size]
            k = self._shared_prefix([p for p, _ in group]) if len(group) > 1 else 0
            out += self._score_rows(group, cached=k)
        return out

    def describe(self) -> dict:
        return {**super().describe(), "model_id": self.model_id, "decoding": "greedy (temp 0)",
                "thinking": self.thinking, "max_tokens": self.max_tokens,
                "score_batch_size": self.score_batch_size, "prefix_cache": self.prefix_cache}
