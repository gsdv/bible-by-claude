"""Claude runs through the Message Batches API (half price, asynchronous).

    bible batch submit  --model anthropic:claude-opus-5-5 --all            # dry run: shows the plan and cost
    bible batch submit  --model anthropic:claude-opus-5-5 --all --yes      # actually creates the batch(es)
    bible batch status  results/<run>
    bible batch collect results/<run> [--wait]                             # download, grade, verify
    bible batch retry   results/<run> --yes                                # resubmit errored/expired verses

A batch run writes the same results/<run_id>/ layout as `bible run`. Each verse
is its own request (custom_id = Book_Chapter_Verse); results are mapped back by
custom_id, never by position, and written in canonical order. Collect can be
re-run safely; the run is marked complete only when every verse in scope has a
successful answer and `verify` passes.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import runner
from .models import get_model
from .models.anthropic import AnthropicModel
from .prompts import DEFAULT_PROMPT_VERSION, SYSTEM_PROMPTS, build_prompt
from .refs import Ref, norm_chapter
from .sources import BibleSource, get_source

MAX_REQUESTS_PER_BATCH = 100_000
MAX_BYTES_PER_BATCH = 200 * 1024 * 1024  # stay under the 256 MB limit

# Standard API prices per million tokens (input, output); batches cost half.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Output tokens per verse, thinking included. "low" measured on Opus 5.5 / Genesis 1 (avg 59, max 174);
# the others are guesses until measured.
# "off" = thinking disabled: just the verse (~26 words on average).
ASSUMED_OUTPUT_TOKENS = {"off": 40, "low": 60, "medium": 435, "high": 1035}


def custom_id(ref: Ref) -> str:
    return f"{ref.book}_{ref.chapter}_{ref.verse}"  # matches ^[a-zA-Z0-9_-]{1,64}$


def ref_from_custom_id(cid: str) -> Ref:
    book, chapter, verse = cid.rsplit("_", 2)
    return Ref(book, norm_chapter(chapter), int(verse))


def _model(meta_or_spec, options=None) -> AnthropicModel:
    m = get_model(meta_or_spec, **(options or {}))
    if not isinstance(m, AnthropicModel):
        raise ValueError("Batch runs are for anthropic:<model> specs")
    return m


def _requests(model: AnthropicModel, source: BibleSource, refs: List[Ref], label: Optional[str],
              prompt_version: str = DEFAULT_PROMPT_VERSION) -> List[dict]:
    return [{"custom_id": custom_id(r), "params": model.request_params(build_prompt(r, label, source.label(r), prompt_version))}
            for r in refs]


def _split(requests: List[dict]) -> List[List[dict]]:
    groups, cur, size = [], [], 0
    for r in requests:
        n = len(json.dumps(r))
        if cur and (len(cur) >= MAX_REQUESTS_PER_BATCH or size + n > MAX_BYTES_PER_BATCH):
            groups.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    if cur:
        groups.append(cur)
    return groups


def estimate(model: AnthropicModel, requests: List[dict], effort: Optional[str]) -> dict:
    """Rough cost before submitting: input ~ chars/3.5, output from an assumption per effort."""
    in_tok = sum(len(r["params"]["system"]) + len(r["params"]["messages"][0]["content"]) for r in requests) / 3.5 + 10 * len(requests)
    out_each = ASSUMED_OUTPUT_TOKENS.get(effort or "medium", 435)
    out_tok = out_each * len(requests)
    price = PRICES.get(model.model)
    cost = None if price is None else (in_tok * price[0] + out_tok * price[1]) / 1e6 / 2
    return {"requests": len(requests), "input_tokens": int(in_tok), "output_tokens_assumed": out_tok,
            "assumed_output_per_verse": out_each, "batch_cost_usd": None if cost is None else round(cost, 2)}


def _save(out_dir: Path, meta: dict) -> None:
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def submit(model_spec: str, source_spec: str, book: Optional[str] = None, chapter: Optional[int] = None,
           limit: Optional[int] = None, model_options: Optional[dict] = None, name_translation: bool = True,
           yes: bool = False, client=None, prompt_version: str = DEFAULT_PROMPT_VERSION) -> dict:
    model = _model(model_spec, model_options)
    if client is not None:
        model._client = client
    source = get_source(source_spec)
    refs = runner.select_refs(source, book, chapter, limit)
    if not refs:
        raise ValueError("no verses in scope")
    label = source.prompt_name if name_translation else None
    requests = _requests(model, source, refs, label, prompt_version)
    if len({r["custom_id"] for r in requests}) != len(requests):
        raise RuntimeError("duplicate custom_ids")  # can't happen with Book_Chapter_Verse, but never send one
    effort = "off" if model.thinking_note == "off" else (
        (model_options or {}).get("effort") or model.extra.get("output_config", {}).get("effort"))
    est = estimate(model, requests, effort)
    plan = {"verses": len(refs), "batches": len(_split(requests)), "estimate": est,
            "example_request": requests[0]}
    if not yes:
        return {"dry_run": True, **plan}

    scope_label = f"{book}{'-' + str(chapter) if chapter else ''}".replace(" ", "") if book else "Bible"
    base_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}_{runner._slug(model.model)}_{source.code}_{scope_label}"
    runner.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id, n = base_id, 1
    while (runner.RESULTS_DIR / run_id).exists():
        n += 1
        run_id = f"{base_id}-{n}"
    out_dir = runner.RESULTS_DIR / run_id
    out_dir.mkdir()
    meta = {
        "run_id": run_id, "mode": "anthropic_batch",
        "model": model.describe(), "model_options": model_options or {},
        "source": {**source.describe(), "spec": source_spec}, "translation": source.code,
        "scope": {"book": book, "chapter": chapter, "limit": limit}, "name_translation": name_translation,
        "neighbor_span": runner.NEIGHBOR_SPAN, "batch_size": 1,
        "prompt_version": prompt_version, "system_prompt": SYSTEM_PROMPTS[prompt_version],
        "user_prompt_example": build_prompt(refs[0], label, source.label(refs[0]), prompt_version).user,
        "n_verses": len(refs), "estimate": est, "batches": [], "complete": False,
        "submitted_at": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    _save(out_dir, meta)
    for group in _split(requests):
        b = model.client.messages.batches.create(requests=group)
        meta["batches"].append({"id": b.id, "n": len(group), "kind": "initial"})
        _save(out_dir, meta)  # record each batch id the moment it exists
    return {"dry_run": False, "run_dir": str(out_dir), **plan, "batch_ids": [b["id"] for b in meta["batches"]]}


def status(out_dir, client=None) -> List[dict]:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    model = _model(meta["model"]["spec"], meta.get("model_options"))
    c = client or model.client
    out = []
    for b in meta["batches"]:
        r = c.messages.batches.retrieve(b["id"])
        rc = r.request_counts
        out.append({"id": b["id"], "status": r.processing_status, "processing": rc.processing,
                    "succeeded": rc.succeeded, "errored": rc.errored, "canceled": rc.canceled, "expired": rc.expired})
    return out


def collect(out_dir, wait: bool = False, poll_seconds: int = 60, client=None, verbose: bool = True) -> dict:
    """Download results of every ended batch, grade, write rows in canonical order, verify."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    model = _model(meta["model"]["spec"], meta.get("model_options"))
    c = client or model.client
    source = get_source(meta["source"]["spec"])
    scope = meta["scope"]
    refs = runner.select_refs(source, scope["book"], scope["chapter"], scope["limit"])
    expected = {custom_id(r) for r in refs}

    while True:
        states = status(out_dir, client=c)
        if all(s["status"] == "ended" for s in states) or not wait:
            break
        if verbose:
            done = sum(s["succeeded"] + s["errored"] + s["canceled"] + s["expired"] for s in states)
            print(f"waiting: {done}/{sum(b['n'] for b in meta['batches'])} finished", flush=True)
        time.sleep(poll_seconds)

    answers: Dict[str, dict] = {}  # custom_id -> {"rec": Recitation, "batch": id}
    failures: Dict[str, str] = {}
    superseded = {"answers": 0, "input_tokens": 0, "output_tokens": 0}
    for b, st in zip(meta["batches"], states):
        if st["status"] != "ended":
            continue
        for res in c.messages.batches.results(b["id"]):
            cid = res.custom_id
            if cid not in expected:
                raise RuntimeError(f"result for unexpected custom_id {cid!r}")
            if res.result.type == "succeeded":
                if cid in answers:  # replaced by a later batch (rerun): still paid for, so keep its tokens
                    old = answers[cid]["rec"].meta
                    superseded["input_tokens"] += old.get("input_tokens") or 0
                    superseded["output_tokens"] += old.get("output_tokens") or 0
                    superseded["answers"] += 1
                answers[cid] = {"rec": AnthropicModel.parse(res.result.message), "batch": b["id"]}
                failures.pop(cid, None)
            elif cid not in answers:  # a later retry may already have succeeded
                failures[cid] = res.result.type

    rows = []
    for r in refs:
        a = answers.get(custom_id(r))
        if a is None:
            continue
        rec = a["rec"]
        rows.append({"ref": str(r), "book": r.book, "chapter": r.chapter, "verse": r.verse,
                     "output": rec.text, "reference": source.get(r),
                     **runner.grade_row(rec.text, rec.refused, source, r),
                     "logprob_mean": None, "logprob_total": None, "top1_rate": None, "ref_tokens": None,
                     "batch_id": a["batch"], "model_meta": rec.meta})
    runner._write_rows(out_dir / "results.jsonl", rows, "w")

    missing = sorted(expected - set(answers))
    in_tok = sum(r["model_meta"].get("input_tokens") or 0 for r in rows)
    out_tok = sum(r["model_meta"].get("output_tokens") or 0 for r in rows)
    price = PRICES.get(model.model)
    paid_in, paid_out = in_tok + superseded["input_tokens"], out_tok + superseded["output_tokens"]
    meta["usage"] = {"input_tokens": in_tok, "output_tokens": out_tok,
                     "output_per_verse": round(out_tok / len(rows), 1) if rows else None,
                     "superseded": superseded,  # answers replaced by reruns; their tokens are in the cost
                     "batch_cost_usd": None if price is None else round((paid_in * price[0] + paid_out * price[1]) / 1e6 / 2, 2)}
    meta["batch_status"] = states
    meta["failed"] = {k: failures.get(k, "not returned yet") for k in missing}
    meta["collected_at"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    if not missing:
        report = runner.verify(out_dir, source)
        meta["verification"], meta["complete"] = report, report["ok"]
    else:
        meta["complete"] = False
    _save(out_dir, meta)
    if rows:
        runner.write_review(out_dir, rows, meta)
    return {"rows": len(rows), "expected": len(refs), "missing": len(missing), "complete": meta["complete"],
            "usage": meta["usage"], "batches": states}


def rerun_truncated(out_dir, max_tokens: int, yes: bool = False, client=None,
                    max_worst_case_usd: float = 50.0) -> dict:
    """Resubmit verses whose answer was cut off (stop_reason max_tokens) with a higher max_tokens.
    `collect` then uses the newer answer (later batches win) and still counts the old one's cost.
    Refuses if the worst case (every rerun hitting the new limit) exceeds max_worst_case_usd."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    if not meta.get("complete") and any(s["status"] != "ended" for s in meta.get("batch_status", [{}])):
        raise RuntimeError("collect the run (all batches ended) first")
    rows = runner._read_rows(out_dir / "results.jsonl")
    todo = [Ref(r["book"], r["chapter"], r["verse"]) for r in rows
            if (r.get("model_meta") or {}).get("stop_reason") == "max_tokens"]
    if not todo:
        return {"rerun": 0}
    opts = {**meta.get("model_options", {}), "max_tokens": max_tokens}
    model = _model(meta["model"]["spec"], opts)
    source = get_source(meta["source"]["spec"])
    label = source.prompt_name if meta["name_translation"] else None
    reqs = _requests(model, source, todo, label, meta.get("prompt_version", "v1"))
    price = PRICES[model.model]
    worst = sum(len(json.dumps(r["params"])) / 4 for r in reqs) * price[0] / 1e6 / 2 + len(reqs) * max_tokens * price[1] / 1e6 / 2
    plan = {"rerun": len(reqs), "max_tokens": max_tokens, "worst_case_usd": round(worst, 2)}
    if worst > max_worst_case_usd:
        raise RuntimeError(f"worst case ${worst:.2f} exceeds cap ${max_worst_case_usd}: {plan}")
    if not yes:
        return {"dry_run": True, **plan}
    c = client or model.client
    for group in _split(reqs):
        b = c.messages.batches.create(requests=group)
        meta["batches"].append({"id": b.id, "n": len(group), "kind": "rerun", "max_tokens": max_tokens})
        meta["complete"] = False
        _save(out_dir, meta)
    return {"dry_run": False, **plan, "batch_ids": [b["id"] for b in meta["batches"] if b.get("kind") == "rerun"]}


def retry(out_dir, yes: bool = False, client=None) -> dict:
    """Resubmit verses that errored, expired or were canceled (after `collect`)."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    if any(s["status"] != "ended" for s in meta.get("batch_status", [])) or "failed" not in meta:
        raise RuntimeError("run `collect` after all batches have ended first")
    todo = sorted(k for k, why in meta["failed"].items() if why != "not returned yet")
    if not todo:
        return {"resubmitted": 0}
    model = _model(meta["model"]["spec"], meta.get("model_options"))
    source = get_source(meta["source"]["spec"])
    label = source.prompt_name if meta["name_translation"] else None
    reqs = _requests(model, source, [ref_from_custom_id(k) for k in todo], label, meta.get("prompt_version", "v1"))
    if not yes:
        return {"dry_run": True, "would_resubmit": len(reqs)}
    c = client or model.client
    for group in _split(reqs):
        b = c.messages.batches.create(requests=group)
        meta["batches"].append({"id": b.id, "n": len(group), "kind": "retry"})
        _save(out_dir, meta)
    return {"resubmitted": len(reqs)}
