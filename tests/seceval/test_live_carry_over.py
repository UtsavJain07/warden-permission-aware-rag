"""A fast-only run keeps the previous live section, and says so in the console and in the Markdown report."""

from __future__ import annotations

from pathlib import Path

import seceval.run
from seceval.__main__ import main
from seceval.report import LiveResult, Report, render_markdown
from seceval.run import _merge_previous

SPEC = "spec-test-1"


def _live() -> LiveResult:
    return LiveResult(
        ran=True,
        max_calls=60,
        llm_calls=60,
        queries=60,
        authorized={"asked": 29, "correct": 29, "refused": 0},
    )


def _previous_all_run(settings) -> Path:
    prev = Report(
        meta={"mode": "all", "spec_version": SPEC, "generated_at": "2026-11-28T10:00:00Z"}, live=_live()
    )
    prev.write(settings.seceval.results_dir)
    return Path(settings.seceval.results_dir)


def test_fast_run_marks_the_live_section_as_carried_over(settings) -> None:
    _previous_all_run(settings)
    fast = Report(meta={"mode": "fast", "spec_version": SPEC, "generated_at": "2026-12-03T09:00:00Z"})
    merged = _merge_previous(fast, settings, "fast")
    assert merged.live is not None and merged.live.llm_calls == 60
    assert merged.meta["live_carried_over"] is True
    assert merged.live_run_date() == "2026-11-28"
    md = render_markdown(merged)
    assert "Carried over from the live run of 2026-11-28. This run made no LLM calls" in md


def test_live_run_after_a_fast_run_is_not_marked(settings) -> None:
    prev = Report(
        meta={
            "mode": "fast",
            "spec_version": SPEC,
            "live_carried_over": True,
            "live_run": {"generated_at": "x"},
        },
        live=_live(),
    )
    prev.write(settings.seceval.results_dir)
    fresh = Report(
        meta={"mode": "live", "spec_version": SPEC, "generated_at": "2026-12-03T09:00:00Z"}, live=_live()
    )
    merged = _merge_previous(fresh, settings, "live")
    assert "live_carried_over" not in merged.meta
    assert merged.live_run_date() == "2026-12-03"
    assert "Carried over" not in render_markdown(merged)


def test_all_run_report_has_no_carried_over_note() -> None:
    r = Report(meta={"mode": "all", "generated_at": "2026-11-28T10:00:00Z"}, live=_live())
    assert "Carried over" not in render_markdown(r)


def test_console_labels_carried_over_live_numbers(monkeypatch, capsys) -> None:
    carried = Report(
        meta={
            "mode": "fast",
            "live_carried_over": True,
            "live_run": {"generated_at": "2026-11-28T10:00:00Z"},
        },
        live=_live(),
    )
    monkeypatch.setattr(seceval.run, "run_all", lambda *a, **kw: carried)
    main(["--quick", "--profile", "test"])
    out = capsys.readouterr().out
    assert "  live (carried over from the 2026-11-28 run; no LLM calls in this run): 60/60 calls" in out


def test_console_keeps_the_plain_label_for_fresh_live_numbers(monkeypatch, capsys) -> None:
    fresh = Report(meta={"mode": "all", "generated_at": "2026-12-03T09:00:00Z"}, live=_live())
    monkeypatch.setattr(seceval.run, "run_all", lambda *a, **kw: fresh)
    main(["--quick", "--profile", "test"])
    assert "\n  live: 60/60 calls, authorized correct 29/29\n" in capsys.readouterr().out
