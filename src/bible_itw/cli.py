"""Command line: `uv run bible <command>`."""
from __future__ import annotations

import argparse
import json

from . import importers
from .prompts import DEFAULT_PROMPT_VERSION
from .refs import Ref, norm_chapter
from .store import Library, available_codes


def _lib(args) -> Library:
    return Library.load(args.b.split(",") if args.b else None)


def _print(ref, texts):
    print(ref)
    for code, text in texts.items():
        print(f"  {code:6} {text}")


def _parse_opts(pairs):
    """--opt key=value pairs; values are parsed as JSON when possible (numbers, true/false)."""
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bible")
    sub = p.add_subparsers(dest="cmd", required=True)
    bible_help = "comma-separated Bible sources: local codes (KJV), esv, apibible:<id>:<CODE> (default: all local)"

    sub.add_parser("list", help="show local Bibles")

    g = sub.add_parser("get", help='one verse, e.g. get "Genesis 1:3"')
    g.add_argument("ref")
    g.add_argument("-b", help=bible_help)

    n = sub.add_parser("next", help="the verse after a reference")
    n.add_argument("ref")
    n.add_argument("-b", help=bible_help)

    it = sub.add_parser("iter", help="all verses in a book / chapter")
    it.add_argument("--book")
    it.add_argument("--chapter", type=norm_chapter)
    it.add_argument("-b", help=bible_help)

    r = sub.add_parser("run", help="recite + grade verses")
    r.add_argument("--model", default="anthropic:claude-haiku-5-5",
                   help="provider:name, e.g. mlx:<hf-repo>, anthropic:claude-sonnet-5-5, ollama:qwen3.5:9b")
    r.add_argument("--bible", default="KJV", help="one Bible source spec (default KJV)")
    scope = r.add_mutually_exclusive_group(required=True)
    scope.add_argument("--book", help="one book, e.g. Genesis")
    scope.add_argument("--all", action="store_true", help="every verse of the Bible source")
    r.add_argument("--chapter", type=norm_chapter)
    r.add_argument("--limit", type=int, help="only the first N verses of the scope")
    r.add_argument("--batch-size", type=int, default=1,
                   help="prompts run side by side (local MLX models: 16 recommended). Fixed for the whole run.")
    r.add_argument("--opt", action="append", metavar="KEY=VALUE",
                   help="model option, repeatable: max_tokens=512, thinking=on, effort=low, temperature=0")
    r.add_argument("--no-translation-name", action="store_true",
                   help='ask "Quote Genesis 1:1." without naming the translation')
    r.add_argument("--prompt", default=None, help="system prompt version (prompts.SYSTEM_PROMPTS), e.g. v2")

    bt = sub.add_parser("batch", help="Claude via the Message Batches API (half price, async)")
    bsub = bt.add_subparsers(dest="bcmd", required=True)
    bs = bsub.add_parser("submit", help="dry run unless --yes")
    bs.add_argument("--model", required=True, help="anthropic:<model>, e.g. anthropic:claude-opus-5-5")
    bs.add_argument("--bible", default="KJV")
    bscope = bs.add_mutually_exclusive_group(required=True)
    bscope.add_argument("--book")
    bscope.add_argument("--all", action="store_true")
    bs.add_argument("--chapter", type=norm_chapter)
    bs.add_argument("--limit", type=int)
    bs.add_argument("--opt", action="append", metavar="KEY=VALUE", help="e.g. effort=low, max_tokens=4000")
    bs.add_argument("--no-translation-name", action="store_true")
    bs.add_argument("--prompt", default=None, help="system prompt version, e.g. v2")
    bs.add_argument("--yes", action="store_true", help="actually create the batch (costs money)")
    rt = bsub.add_parser("rerun-truncated", help="resubmit answers cut off at max_tokens, with a higher limit")
    rt.add_argument("run_dir")
    rt.add_argument("--max-tokens", type=int, required=True)
    rt.add_argument("--yes", action="store_true")
    for name in ("status", "collect", "retry"):
        x = bsub.add_parser(name)
        x.add_argument("run_dir")
        if name == "collect":
            x.add_argument("--wait", action="store_true", help="poll every minute until all batches end")
        if name == "retry":
            x.add_argument("--yes", action="store_true")

    rs = sub.add_parser("resume", help="continue an interrupted run with its original settings")
    rs.add_argument("run_dir")

    vf = sub.add_parser("verify", help="check a run has every verse exactly once, in order")
    vf.add_argument("run_dirs", nargs="+")

    rg = sub.add_parser("regrade", help="re-grade saved runs with the current rules")
    rg.add_argument("run_dirs", nargs="+")

    sub.add_parser("import-kjv")
    sub.add_parser("import-douay-rheims", help="public-domain Douay-Rheims (Catholic) from eBible.org")
    c = sub.add_parser("import-csv", help="local Bible from a CSV with book,chapter,verse,text")
    c.add_argument("code")
    c.add_argument("name")
    c.add_argument("path")
    c.add_argument("--prompt-name", default="", help='name used in prompts, e.g. "New International Version"')

    a = p.parse_args(argv)
    if a.cmd == "list":
        lib = Library.load()
        for code in available_codes():
            s = lib.sources[code]
            print(f"{code:6} {len(s):6} verses  {s.name}")
    elif a.cmd == "get":
        ref = Ref.parse(a.ref)
        _print(ref, _lib(a).get(ref))
    elif a.cmd == "next":
        lib = _lib(a)
        nxt = lib.next(Ref.parse(a.ref))
        _print(nxt, lib.get(nxt)) if nxt else print("(end)")
    elif a.cmd == "iter":
        for ref, texts in _lib(a).iter(a.book, a.chapter):
            _print(ref, texts)
    elif a.cmd == "run":
        from .runner import run_specs
        print(run_specs(a.model, a.bible, a.book, a.chapter, a.limit, _parse_opts(a.opt),
                        name_translation=not a.no_translation_name, batch_size=a.batch_size,
                        prompt_version=a.prompt or DEFAULT_PROMPT_VERSION))
    elif a.cmd == "batch":
        from . import batch
        if a.bcmd == "submit":
            out = batch.submit(a.model, a.bible, a.book, a.chapter, a.limit, _parse_opts(a.opt),
                               name_translation=not a.no_translation_name, yes=a.yes,
                               prompt_version=a.prompt or DEFAULT_PROMPT_VERSION)
            ex = out.pop("example_request")
            print(json.dumps(out, indent=2))
            print("example request:", json.dumps(ex["params"]))
            if out["dry_run"]:
                print("\nDry run: nothing was sent. Add --yes to create the batch.")
        elif a.bcmd == "status":
            for s_ in batch.status(a.run_dir):
                print(s_)
        elif a.bcmd == "collect":
            print(json.dumps(batch.collect(a.run_dir, wait=a.wait), indent=2))
        elif a.bcmd == "rerun-truncated":
            print(json.dumps(batch.rerun_truncated(a.run_dir, a.max_tokens, yes=a.yes), indent=2))
        elif a.bcmd == "retry":
            print(json.dumps(batch.retry(a.run_dir, yes=a.yes), indent=2))
    elif a.cmd == "resume":
        from .runner import resume
        print(resume(a.run_dir))
    elif a.cmd == "verify":
        from .runner import verify
        bad = 0
        for d in a.run_dirs:
            rep = verify(d)
            bad += not rep["ok"]
            print(("OK  " if rep["ok"] else "FAIL") + f" {d}: {rep['rows']}/{rep['expected']} rows, in order: {rep['in_order']}"
                  + "".join(f", {k[2:]}: {v}" for k, v in rep.items() if k.startswith("n_") and v))
        raise SystemExit(1 if bad else 0)
    elif a.cmd == "regrade":
        from .runner import regrade
        for d in a.run_dirs:
            print(regrade(d))
    elif a.cmd == "import-kjv":
        print(importers.import_kjv())
    elif a.cmd == "import-douay-rheims":
        print(importers.import_douay_rheims())
    elif a.cmd == "import-csv":
        print(importers.import_csv(a.code, a.name, a.path, a.prompt_name))


if __name__ == "__main__":
    main()
