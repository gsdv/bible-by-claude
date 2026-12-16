# Data

## Files

| File | What |
|---|---|
| `data/KJV/<model>.jsonl.gz` | King James Bible (1769 text): 31,102 verses, one JSON object per line, gzipped |
| `data/DRA/<model>.jsonl.gz` | Douay-Rheims Bible (Challoner revision, 1899 American edition): 35,811 verses |
| `data/<bible>/<model>.meta.json` | model settings, prompt, dates, tokens and cost of the run |
| `summary.csv` | per model, Bible and book: verses, exact, close, wrong, and their percentages (`book_id` `ALL` = whole Bible) |

Models: `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`. Rows are in Bible order.

```python
import pandas as pd
df = pd.read_json("data/KJV/claude-opus-5-5.jsonl.gz", lines=True)
```

## Columns

| Column | Meaning |
|---|---|
| `ref` | the reference asked for, e.g. `Genesis 1:1` |
| `book`, `chapter`, `verse` | the same, split (book as an OSIS id: `Gen`, `1Sam`, `Ps`, …) |
| `verse_text` | the printed verse |
| `answer` | the model's answer, exactly as it wrote it |
| `grade` | `exact`, `close` or `wrong` (below) |
| `reason` | `exact`, `few_word_errors` (close), `no_match` or `wrong_verse` (wrong) |
| `word_accuracy` | 1 − word errors ÷ words in the verse; can go below 0 when the answer adds many words |
| `word_errors` | word edit distance between the answer and the verse |
| `chrf` | character n-gram F-score, 0–100 (how much of the wording overlaps, letter by letter) |
| `exact_strict`, `word_accuracy_strict`, `word_errors_strict` | the same, without forgiving old spellings |
| `wrong_verse_of` | when `reason` is `wrong_verse`: the nearby verse the answer actually is |
| `wrong_verse_offset` | how far away that verse is (−5 to +5) |
| `stop_reason` | why the answer ended (`end_turn`; `max_tokens` if cut off) |
| `output_tokens` | tokens the model wrote for this verse, thinking included |

## How answers were asked

One instruction (the system prompt), then one reference at a time. The full prompt is in each
`meta.json`.

- **King James runs (prompt v1):** recall the verse from memory and reply with only its text.
- **Douay-Rheims runs (prompt v2):** the same, plus: imperfect answers are expected, always give your
  best attempt, don't decline. With the first prompt, Haiku declined most verses of a copyrighted
  Catholic Bible rather than risk misquoting them.

No tools, no search. Haiku and Sonnet ran with thinking off. Opus 5.5 can't turn thinking off, so it
ran at effort `low`. Runs went through Anthropic's Message Batches API.

## How answers were graded

Both texts are lowercased, punctuation is removed, and anything the model was told not to add (a
leading reference or verse number, quotes) is stripped. Then:

- **Old spellings are forgiven** (honour = honor, shew = show, sepulchre = sepulcher, Cæsar = Caesar),
  and so are split or joined words (every thing = everything, Beth-lehem-judah = Bethlehemjudah).
  **Real wording changes are not** (thee ≠ you, hath ≠ has, unto ≠ to).
- **exact:** identical after that.
- **close:** at most 2 word errors, or at least 90% of the words right.
- **wrong:** everything else. `wrong_verse` means the answer is clearly one of the 5 verses before or
  after the one asked for (it matches that verse much better and contains its distinctive words).

## Notes

- **Each Bible uses its own numbering.** The Douay-Rheims follows the Latin Vulgate: most Psalms are
  numbered one lower than in the King James, Psalm titles are verse 1, and Esther, Daniel and Malachi
  differ. Models sometimes answer with King James numbering, which is graded wrong. Compare the two
  Bibles by book (as in `summary.csv`), not verse by verse.
- **King James text:** from scrollmapper/bible_databases. The Psalm titles, Psalm 119's Hebrew-letter
  headings and the old endnotes of Paul's letters, which that file glues onto verses, were removed, as
  in the printed King James.
- **Douay-Rheims text:** from eBible.org (`engDRA`), with 972 scanning errors corrected by comparing it
  with two other public-domain copies.
- The two Bibles were asked with different prompt versions (above).
