# Bible by Claude

How much of the Bible can Claude recite from memory?

Three Claude models (Opus 5.5, Sonnet 5.5 and Haiku 5.5) were asked for every verse of two Bibles, one
verse at a time, given only the reference ("Quote Genesis 1:1 from the King James Version.") and no
tools or search. Each answer was compared with the printed text, word for word.

| Model | King James Bible (Protestant) | Douay-Rheims Bible (Catholic) |
|---|---|---|
| Opus 5.5 | 99.8% exact | 72.1% exact |
| Sonnet 5.5 | 98.3% exact | 32.3% exact |
| Haiku 5.5 | 75.3% exact | 7.9% exact |

See it all, verse by verse: **[gsdv.me/bible-itw](https://gsdv.me/bible-itw)**

## What's here

- `data/<KJV|DRA>/<model>.jsonl.gz`: every verse, with the real text, the model's answer and its grade
  (31,102 KJV verses, 35,811 Douay-Rheims verses per model).
- `data/<KJV|DRA>/<model>.meta.json`: the model's settings, the exact prompt, and tokens and cost.
- `summary.csv`: share exact, close and wrong per model, Bible and book.
- `DATA.md`: what every column means and how answers were graded.
- `src/`: the harness that asked the models and graded the answers (below).

Both Bibles are in the public domain. The site also covers the New American Bible, Revised Edition;
its text is copyrighted, so it isn't included here.

## Run it yourself

Needs [uv](https://docs.astral.sh/uv/) and, for Claude, an `ANTHROPIC_API_KEY`.

```bash
uv sync
uv run bible import-kjv             # download the King James Bible
uv run bible import-douay-rheims    # download the Douay-Rheims (with the typo fixes)
uv run bible run --model anthropic:claude-haiku-5-5 --bible KJV --book Jude
```

Results go to `runs/<run>/`: every answer, its grade, and the run's settings. Pick any book (and
`--chapter`), or `--all` for the whole Bible. The Douay-Rheims runs used `--prompt v2`.

Other models: `openai:<model>`, `openrouter:<model>`, `ollama:<model>`, any OpenAI-compatible server
(`openai-compat:<model> --opt base_url=...`), or local models on Apple silicon (`mlx:<hf-repo>`, after
`uv sync --extra mlx`).

**Whole Bibles cost real money.** Use the Batch API (half price); without `--yes` it only prints a cost
estimate:

```bash
uv run bible batch submit --model anthropic:claude-haiku-5-5 --bible KJV --all --opt max_tokens=300
uv run bible batch submit --model anthropic:claude-haiku-5-5 --bible KJV --all --opt max_tokens=300 --yes
uv run bible batch collect runs/<run> --wait
```

Set `max_tokens` so the worst case stays affordable: every answer could hit it. Tests:
`uv run python -m unittest discover -s tests`.
