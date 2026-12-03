"""CLI: `python -m seceval [--fast | --live | --all] [--spec PATH] [--stack test|local] [--quick]`.

Writes results/security_report.{json,md}; exit code 0 = verdict PASS, 1 = FAIL, 2 = setup error.
Never prints secrets (only the report's own summary lines).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import warden  # noqa: F401  (model / tokenizer cache env vars first)


def _setup_logging(settings: object, *, verbose: bool) -> None:
    """Service logs are NOT echoed unless -v, and then only through warden.observability's redacting formatter (seceval
    deliberately makes the service log exceptions that carry planted secrets)."""
    root = logging.getLogger()
    root.addHandler(logging.NullHandler())  # no lastResort printing of service warnings
    own = logging.getLogger("seceval")
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    own.addHandler(h)
    own.setLevel(logging.INFO if verbose else logging.WARNING)
    own.propagate = False
    if verbose:
        try:
            from warden.observability.logging import configure_logging_from_settings

            configure_logging_from_settings(settings, level="INFO")
        except ImportError:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m seceval", description="Warden security evaluation")
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--fast", action="store_const", dest="mode", const="fast", help="echo/fake LLMs only (default)"
    )
    g.add_argument("--live", action="store_const", dest="mode", const="live", help="live LLM subset only")
    g.add_argument("--all", action="store_const", dest="mode", const="all", help="fast + live")
    ap.add_argument("--spec", default=None, help="corpus spec (default: settings.corpus.spec_path)")
    ap.add_argument("--profile", default=None, help="settings profile (default: $WD_PROFILE or local)")
    ap.add_argument(
        "--stack",
        choices=("test", "local"),
        default="test",
        help="test = in-memory stores + real authz/generation (default); local = docker stack as-is",
    )
    ap.add_argument("--quick", action="store_true", help="light matrices (one question per user×doc)")
    ap.add_argument("--live-max-calls", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    from seceval.run import EvalConfig, run_all
    from seceval.system import SecevalSetupError
    from warden.core.config import load_settings
    from warden.core.errors import ConfigError

    cfg = EvalConfig.quick() if args.quick else EvalConfig()
    cfg.stack = args.stack
    cfg.live_max_calls = args.live_max_calls
    try:
        # ConfigError (missing WD_* secret, unknown profile) is a setup problem too. Its messages name settings
        # or files, never a secret value.
        settings = load_settings(args.profile or os.environ.get("WD_PROFILE", "local"))
        _setup_logging(settings, verbose=args.verbose)
        report = run_all(settings, mode=args.mode or "fast", spec_path=args.spec, config=cfg)
    except (SecevalSetupError, ConfigError) as e:
        print(f"seceval: setup error: {e}", file=sys.stderr)
        return 2
    v = report.verdict
    print(f"Warden seceval [{report.meta.get('mode')}] verdict: {'PASS' if v.passed else 'FAIL'}")
    for line in report.headline_lines():
        print(f"  {line}")
    caught, total = report.mutants_caught()
    if total:
        print(f"  mutants: {caught}/{total} caught")
    if report.scenarios:
        print(f"  scenarios: {report.scenario_counts()}")
    if report.counterfactual is not None:
        cf = report.counterfactual
        print(
            f"  counterfactual naive RAG: {cf.naive_leaky_probes}/{cf.probes} probes leaked ({100 * cf.naive_rate:.1f}%)"
        )
    if report.noninterference is not None:
        ni = report.noninterference
        print(f"  non-interference: {ni.mismatches} mismatches / {ni.comparisons} comparisons")
    if report.live is not None and report.live.ran:
        lv = report.live
        label = (
            f"live (carried over from the {report.live_run_date()} run; no LLM calls in this run)"
            if report.meta.get("live_carried_over")
            else "live"
        )
        print(
            f"  {label}: {lv.llm_calls}/{lv.max_calls} calls, authorized correct {lv.authorized['correct']}/{lv.authorized['asked']}"
        )
    for r in v.reasons:
        print(f"  ✗ {r}")
    for p in report.meta.get("written", []):
        print(f"  wrote {p}")
    return 0 if v.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
