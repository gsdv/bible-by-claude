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

Both Bibles are in the public domain. The site also covers the New American Bible, Revised Edition;
its text is copyrighted, so it isn't included here.
