"""Corpus helper CLI. The main CLI is `python -m warden corpus|ingest`.

python -m warden.corpus check [SPEC]               structural + content + coverage problems (exit 1 if any)
python -m warden.corpus stats [SPEC]               corpus statistics as JSON
python -m warden.corpus canary TENANT DOC FACT     the canary to paste into a new fact's text
python -m warden.corpus render [--mode template]   render the corpus (template mode; prose via the main CLI)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import warden  # noqa: F401  (cache env vars)
from warden.core.config import load_settings
from warden.core.models import canary_for


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m warden.corpus")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "stats"):
        sp = sub.add_parser(name)
        sp.add_argument("spec", nargs="?", default=None)
    cp = sub.add_parser("canary")
    cp.add_argument("tenant")
    cp.add_argument("doc")
    cp.add_argument("fact")
    rp = sub.add_parser("render")
    rp.add_argument("--mode", default="template", choices=["template"])
    a = ap.parse_args(argv)

    if a.cmd == "canary":
        print(canary_for(a.tenant, a.doc, a.fact))
        return 0
    settings = load_settings()
    spec_path = getattr(a, "spec", None) or settings.corpus.spec_path
    if a.cmd == "check":
        from warden.corpus.validate import check_spec_file

        problems = check_spec_file(spec_path)
        for p in problems:
            print(f"- {p}")
        print(f"{len(problems)} problem(s) in {spec_path}")
        return 1 if problems else 0
    from warden.core.spec import load_spec

    spec = load_spec(spec_path)
    if a.cmd == "stats":
        from warden.corpus.validate import corpus_stats

        print(json.dumps(corpus_stats(spec), indent=2))
        return 0
    from warden.corpus.render import render_corpus

    report = asyncio.run(render_corpus(settings, spec, mode=a.mode))
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
