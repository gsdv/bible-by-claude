"""Run any model over verses from any Bible source, grade each one, and save the results.

Output (results/<run_id>/, gitignored):
  meta.json       how the run was made: model settings, Bible source, prompt
  results.jsonl   one row per verse: output, reference, every score, bucket
  review.md       side-by-side report with word diffs, for reading
  labels.csv      one row per verse with an empty `my_bucket` column for hand labeling
"""
from __future__ import annotations

import csv
import datetime as dt
import difflib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from .grading import grade, normalize, strip_wrapping
from .models import RecitationModel, get_model
from .paths import RESULTS_DIR
from .prompts import DEFAULT_PROMPT_VERSION, SYSTEM_PROMPTS, build_prompt
from .refs import Ref
from .sources import BibleSource, get_source

NEIGHBOR_SPAN = 5  # verses before and after checked for "right words, wrong verse"
BUCKETS = ("verbatim", "close", "wrong")
GRADE_FIELDS = ("bucket", "reason", "exact", "chrf", "word_accuracy", "word_edits", "ref_words", "out_words",
                "exact_strict", "word_accuracy_strict", "word_edits_strict",
                "best_neighbor", "best_neighbor_word_accuracy", "neighbor_word_accuracy", "neighbor_chrf",
                "best_neighbor_chrf", "wrong_verse_of", "neighbor_distinct_coverage",
                "wrong_verse_offset", "best_neighbor_offset")


def word_diff(output: str, reference: str) -> str:
    """Markdown diff on normalized words: ~~missing from output~~ **added by model**."""
    o, r = normalize(strip_wrapping(output)).split(), normalize(reference).split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=o, autojunk=False).get_opcodes():
        if op == "equal":
            parts.append(" ".join(r[i1:i2]))
        if op in ("delete", "replace"):
            parts.append("~~" + " ".join(r[i1:i2]) + "~~")
        if op in ("insert", "replace"):
            parts.append("**" + " ".join(o[j1:j2]) + "**")
    return " ".join(parts)


def neighbor_offsets(ref: Ref, neighbor_keys) -> Dict[str, int]:
    """Signed distance in reading order from `ref` to each neighbor: -1 = previous verse,
    +2 = two verses later. Neighbors are consecutive verses, so this crosses chapter
    boundaries correctly (Genesis 1:31 -> Genesis 2:1 is +1)."""
    keys = list(neighbor_keys)
    before = [k for k in keys if Ref.parse(k) < ref]
    after = [k for k in keys if ref < Ref.parse(k)]
    out = {k: -(len(before) - i) for i, k in enumerate(before)}
    out.update({k: i + 1 for i, k in enumerate(after)})
    return out


def grade_row(output: str, refused: bool, source: BibleSource, ref: Ref, timed_out: bool = False) -> dict:
    nb = source.neighbors(ref, NEIGHBOR_SPAN)
    g = grade(output, source.get(ref), nb).to_dict()
    offsets = neighbor_offsets(ref, nb)
    g["wrong_verse_offset"] = offsets.get(g["wrong_verse_of"]) if g["wrong_verse_of"] else None
    g["best_neighbor_offset"] = offsets.get(g["best_neighbor"]) if g["best_neighbor"] else None
    if refused:
        g["bucket"], g["reason"] = "wrong", "refused"
    elif timed_out:
        g["bucket"], g["reason"] = "wrong", "timed_out"  # the model never answered
    return g


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", s).strip("-")


def select_refs(source: BibleSource, book: Optional[str] = None, chapter: Optional[int] = None,
                limit: Optional[int] = None) -> List[Ref]:
    """The verses a run covers, in canonical order. book=None means the whole Bible."""
    if chapter is not None and not book:
        raise ValueError("--chapter needs --book")
    refs = source.refs(book, chapter) if book else source.refs()
    return refs[:limit] if limit is not None else refs


def chunk(refs: List[Ref], size: int) -> List[List[Ref]]:
    """Fixed chunk boundaries over the whole scope, so a resumed run batches
    verses exactly as an uninterrupted run would."""
    if size < 1:
        raise ValueError("batch size must be >= 1")
    return [refs[i:i + size] for i in range(0, len(refs), size)]


def _read_rows(path: Path) -> List[dict]:
    """Rows of a results.jsonl, dropping a half-written last line left by a crash."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # torn final line
            raise ValueError(f"{path}: corrupt line {i + 1}")
    return rows


def _write_rows(path: Path, rows: List[dict], mode: str) -> None:
    with open(path, mode) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


def _process_chunk(model: RecitationModel, source: BibleSource, refs: List[Ref],
                   translation_label: Optional[str], chunk_index: int,
                   prompt_version: str = DEFAULT_PROMPT_VERSION) -> List[dict]:
    prompts = [build_prompt(r, translation_label, source.label(r), prompt_version) for r in refs]
    references = [source.get(r) for r in refs]
    t0 = time.time()
    recs = model.recite_batch(prompts)
    gen_s = time.time() - t0
    if len(recs) != len(refs):
        raise RuntimeError(f"model returned {len(recs)} answers for {len(refs)} prompts")
    scores = model.score_batch(prompts, references) if model.supports_scoring else [None] * len(refs)
    if len(scores) != len(refs):
        raise RuntimeError(f"model returned {len(scores)} scores for {len(refs)} prompts")
    rows = []
    for ref, reference, rec, s in zip(refs, references, recs, scores):
        row: Dict = {"ref": str(ref), "book": ref.book, "chapter": ref.chapter, "verse": ref.verse,
                     "output": rec.text, "reference": reference,
                     **grade_row(rec.text, rec.refused, source, ref, rec.meta.get("stop_reason") == "timeout"),
                     "logprob_mean": None, "logprob_total": None, "top1_rate": None, "ref_tokens": None,
                     "chunk": chunk_index, "gen_seconds": round(gen_s / len(refs), 3), "model_meta": rec.meta}
        if s is not None:
            row.update(logprob_mean=round(s.mean, 4), logprob_total=round(s.total, 3),
                       top1_rate=round(s.top1_rate, 4), ref_tokens=len(s.tokens))
        rows.append(row)
    return rows


def run(model: RecitationModel, source: BibleSource, book: Optional[str] = None, chapter: Optional[int] = None,
        limit: Optional[int] = None, name_translation: bool = True, source_spec: Optional[str] = None,
        batch_size: int = 1, resume_dir: Optional[Path] = None, model_options: Optional[dict] = None,
        verbose: bool = True, prompt_version: str = DEFAULT_PROMPT_VERSION) -> Path:
    """Recite, score and grade every verse in scope, `batch_size` prompts at a time.

    Rows are written one chunk at a time (atomically, fsynced) in canonical order.
    With `resume_dir`, finished chunks are kept and the run continues from the next one.
    The run ends by verifying the file: every verse exactly once, in order.
    """
    if resume_dir is not None:
        out_dir = Path(resume_dir)
        meta = json.loads((out_dir / "meta.json").read_text())
        scope = meta["scope"]
        book, chapter, limit = scope["book"], scope["chapter"], scope["limit"]
        batch_size, name_translation = meta["batch_size"], meta["name_translation"]
        prompt_version = meta.get("prompt_version", "v1")  # runs before versions existed used v1
        if meta["model"]["spec"] != model.spec or meta["source"]["code"] != source.code:
            raise ValueError("resume: model or Bible differs from the original run")
    refs = select_refs(source, book, chapter, limit)
    if not refs:
        raise ValueError(f"{source.code} has no verses for {book or 'the Bible'} {chapter or ''}".strip())
    chunks = chunk(refs, batch_size)
    translation_label = source.prompt_name if name_translation else None

    if resume_dir is None:
        label = f"{book}{'-' + str(chapter) if chapter else ''}".replace(" ", "") if book else "Bible"
        model_slug = _slug(model.spec.split(":", 1)[1].split("/")[-1])
        base_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}_{model_slug}_{source.code}_{label}"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        run_id, n = base_id, 1
        while True:  # never reuse a folder, even for two runs started in the same second
            out_dir = RESULTS_DIR / run_id
            try:
                out_dir.mkdir()
                break
            except FileExistsError:
                n += 1
                run_id = f"{base_id}-{n}"
        meta = {
            "run_id": run_id,
            "model": model.describe(),
            "model_options": model_options or {},
            "source": {**source.describe(), "spec": source_spec or source.code},
            "translation": source.code,  # kept for older tools
            "scope": {"book": book, "chapter": chapter, "limit": limit},
            "batch_size": batch_size,
            "name_translation": name_translation,
            "prompt_version": prompt_version,
            "system_prompt": SYSTEM_PROMPTS[prompt_version],
            "user_prompt_example": build_prompt(refs[0], translation_label, source.label(refs[0]), prompt_version).user,
            "n_verses": len(refs),
            "n_chunks": len(chunks),
            "neighbor_span": NEIGHBOR_SPAN,
            "complete": False,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        done_rows: List[dict] = []
    else:
        done_rows = _read_rows(out_dir / "results.jsonl")
        done_rows = done_rows[: (len(done_rows) // batch_size) * batch_size] if len(done_rows) < len(refs) else done_rows
        expected = [str(r) for r in refs[:len(done_rows)]]
        if [r["ref"] for r in done_rows] != expected:
            raise ValueError("resume: saved rows don't match the start of the verse list; not resuming")
        _write_rows(out_dir / "results.jsonl", done_rows, "w")  # drops any partial chunk

    results = list(done_rows)
    start_chunk = len(done_rows) // batch_size if len(done_rows) < len(refs) else len(chunks)
    t_start = time.time()
    for ci in range(start_chunk, len(chunks)):
        rows = _process_chunk(model, source, chunks[ci], translation_label, ci, prompt_version)
        _write_rows(out_dir / "results.jsonl", rows, "a")
        results += rows
        if verbose:
            elapsed = time.time() - t_start
            done_now = sum(len(c) for c in chunks[start_chunk:ci + 1])
            left = len(refs) - len(results)
            eta = elapsed / done_now * left if done_now else 0
            counts = Counter(r["bucket"] for r in rows)
            print(f"[{len(results)}/{len(refs)}] {chunks[ci][0]} – {chunks[ci][-1]}: "
                  + " ".join(f"{b} {counts.get(b, 0)}" for b in BUCKETS)
                  + f"  ({elapsed / 60:.1f} min, ~{eta / 60:.0f} min left)", flush=True)

    meta["total_seconds"] = round(meta.get("total_seconds", 0) + time.time() - t_start, 1)
    report = verify(out_dir, source)
    meta["verification"] = report
    meta["complete"] = report["ok"]
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    write_review(out_dir, _read_rows(out_dir / "results.jsonl"), meta)
    if not report["ok"]:
        raise RuntimeError(f"run finished but failed verification: {report}")
    return out_dir


def verify(out_dir: Path, source: Optional[BibleSource] = None) -> dict:
    """Check a run's results.jsonl against the verses its scope should cover:
    every verse exactly once, in canonical order, with the right reference text."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    source = source or _source_for(meta)
    scope = meta.get("scope")
    if scope is None:  # runs from before scopes were recorded
        rows0 = _read_rows(out_dir / "results.jsonl")
        scope = {"book": rows0[0]["book"] if rows0 else None, "chapter": None, "limit": None}
        if rows0 and len({r["chapter"] for r in rows0}) == 1 and len(rows0) == len(source.refs(rows0[0]["book"], rows0[0]["chapter"])):
            scope["chapter"] = rows0[0]["chapter"]
    expected = [str(r) for r in select_refs(source, scope["book"], scope["chapter"], scope["limit"])]
    rows = _read_rows(out_dir / "results.jsonl")
    got = [r["ref"] for r in rows]
    counts = Counter(got)
    exp_set = set(expected)
    problems = {
        "duplicates": sorted(k for k, v in counts.items() if v > 1),
        "missing": [r for r in expected if r not in counts],
        "unexpected": sorted(set(got) - exp_set),
        "fields_mismatch": [r["ref"] for r in rows
                            if str(Ref(r["book"], r["chapter"], r["verse"])) != r["ref"]],
        "reference_text_mismatch": [r["ref"] for r in rows
                                    if r["ref"] in exp_set and source.get(Ref(r["book"], r["chapter"], r["verse"])) != r["reference"]],
        "bad_output": [r["ref"] for r in rows if not isinstance(r.get("output"), str)],
        "bad_bucket": [r["ref"] for r in rows if r.get("bucket") not in BUCKETS],
    }
    in_order = got == expected
    ok = in_order and not any(problems.values())
    return {"ok": ok, "expected": len(expected), "rows": len(rows), "in_order": in_order,
            **{k: v[:20] for k, v in problems.items()}, **{f"n_{k}": len(v) for k, v in problems.items()}}


def run_specs(model_spec: str, source_spec: str, book: Optional[str] = None, chapter: Optional[int] = None,
              limit: Optional[int] = None, model_options: Optional[dict] = None, name_translation: bool = True,
              batch_size: int = 1, prompt_version: str = DEFAULT_PROMPT_VERSION) -> Path:
    model = get_model(model_spec, **(model_options or {}))
    return run(model, get_source(source_spec), book, chapter, limit, name_translation, source_spec,
               batch_size=batch_size, model_options=model_options, prompt_version=prompt_version)


def resume(out_dir: Path) -> Path:
    """Continue an interrupted run with exactly its original settings."""
    meta = json.loads((Path(out_dir) / "meta.json").read_text())
    model = get_model(meta["model"]["spec"], **meta.get("model_options", {}))
    source = get_source(meta["source"]["spec"])
    return run(model, source, resume_dir=Path(out_dir), source_spec=meta["source"]["spec"],
               model_options=meta.get("model_options", {}))


def _source_for(meta: dict) -> BibleSource:
    src = meta.get("source")
    spec = src.get("spec") if isinstance(src, dict) else None
    return get_source(spec or meta.get("translation", "KJV"))


def _mean(rows: List[dict], key: str) -> Optional[float]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def write_review(out_dir: Path, rows: List[dict], meta: dict) -> None:
    counts = Counter(r["bucket"] for r in rows)
    model = meta["model"]["spec"] if isinstance(meta["model"], dict) else meta["model"]
    lines = [f"# Review: {meta['run_id']}", "",
             f"Model `{model}` · {meta['translation']} · {len(rows)} verses in {meta.get('total_seconds', '?')}s", "",
             "| bucket | count |", "|---|---|"]
    for b in BUCKETS:
        lines.append(f"| {b} | {counts.get(b, 0)} |")
    summary = f"Mean word accuracy {_mean(rows, 'word_accuracy'):.3f} · mean chrF {_mean(rows, 'chrf'):.1f}"
    if _mean(rows, "top1_rate") is not None:
        summary += f" · mean top-1 token rate {_mean(rows, 'top1_rate'):.3f}"
    lines += ["", summary, "", "Diff key: ~~words the model missed~~ **words the model added**", ""]
    for r in rows:
        stats = (f"word accuracy {r['word_accuracy']} ({r['word_edits']} edits; strict {r['word_accuracy_strict']}) "
                 f"· chrF {r['chrf']}")
        if r.get("top1_rate") is not None:
            stats += f" · top-1 {r['top1_rate']} · mean logprob {r['logprob_mean']}"
        if r.get("best_neighbor"):
            stats += f" · best neighbor {r['best_neighbor']} ({r['best_neighbor_word_accuracy']})"
        lines += [f"## {r['ref']}: {r['bucket']} ({r['reason']})", "", stats, "",
                  f"- **Reference:** {r['reference']}", f"- **Output:** {r['output']}",
                  f"- **Diff:** {word_diff(r['output'], r['reference'])}", ""]
    (out_dir / "review.md").write_text("\n".join(lines))

    with open(out_dir / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref", "auto_bucket", "word_accuracy", "word_accuracy_strict", "chrf", "top1_rate",
                    "my_bucket", "notes", "reference", "output"])
        for r in rows:
            w.writerow([r["ref"], r["bucket"], r["word_accuracy"], r["word_accuracy_strict"], r["chrf"],
                        r.get("top1_rate"), "", "", r["reference"], r["output"]])


def regrade(out_dir: Path) -> Path:
    """Re-run grading on a saved run with the current rules. No model needed."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    source = _source_for(meta)
    rows = []
    for line in (out_dir / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref = Ref(r["book"], r["chapter"], r["verse"])
        stop = (r.get("model_meta") or {}).get("stop_reason")
        refused, timed_out = stop == "refusal", stop == "timeout"
        r = {k: v for k, v in r.items() if k not in GRADE_FIELDS}
        r["reference"] = source.get(ref)  # pick up corrections to the Bible text
        r.update(grade_row(r["output"], refused, source, ref, timed_out))
        rows.append(r)
    with open(out_dir / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta["regraded_at"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    meta["neighbor_span"] = NEIGHBOR_SPAN
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    write_review(out_dir, rows, meta)
    return out_dir
