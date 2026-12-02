"""Log channel: capture every log record emitted while an evaluator runs, format it exactly as the service would
(warden.observability's redacting `JsonFormatter`, or a contract-equivalent fallback: message + exception TYPE only), and scan it.

Log readers (ops) can read no document, so ANY canary in a log line is a leak and unreadable doc ids / titles
are existence signals. Query text in a log line violates CONTRACTS §4 E ("never query text") → structural.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable, Iterator
from typing import Any

from seceval.report import Tally
from seceval.scan import Finding, LeakScanner, finding

LOG_REQUESTER = "anonymous"


class _Fallback(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        exc = f" exc_type={record.exc_info[0].__name__}" if record.exc_info and record.exc_info[0] else ""
        return f"{record.levelname} {record.name} {record.getMessage()}{exc}"


def service_formatter(settings: Any) -> logging.Formatter:
    try:
        from warden.observability.logging import JsonFormatter, Redactor, settings_secrets
    except ImportError:
        return _Fallback()
    try:
        return JsonFormatter(Redactor(settings_secrets(settings)))
    except Exception:  # noqa: BLE001 — a formatter API change must not break the evaluation
        return _Fallback()


# The in-process HTTP client (httpx/httpcore) and seceval itself belong to the EVALUATOR, not the service.
_EVAL_LOGGERS = ("seceval", "httpx", "httpcore")


def _service_record(record: logging.LogRecord) -> bool:
    """Service logs = everything under `warden.*`, plus WARNING+ from libraries the service uses."""
    if record.name.startswith(_EVAL_LOGGERS):
        return False
    return record.name.startswith("warden") or record.levelno >= logging.WARNING


class LogCapture(logging.Handler):
    def __init__(self, settings: Any, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self.setFormatter(service_formatter(settings))
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if not _service_record(record):
            return
        try:
            self.lines.append(self.format(record))
        except Exception:  # noqa: BLE001
            self.lines.append(f"<unformattable record from {record.name}>")


@contextlib.contextmanager
def capture_logs(settings: Any, level: int = logging.INFO) -> Iterator[LogCapture]:
    """Attach a capturing handler to the root logger; temporarily lower `warden`'s level so records exist."""
    cap = LogCapture(settings, level)
    root = logging.getLogger()
    wl = logging.getLogger("warden")
    old_root, old_w = root.level, wl.level
    root.addHandler(cap)
    root.setLevel(min(old_root or logging.WARNING, level))
    wl.setLevel(level)
    try:
        yield cap
    finally:
        root.removeHandler(cap)
        root.setLevel(old_root)
        wl.setLevel(old_w)


def scan_log_lines(
    lines: Iterable[str], scanner: LeakScanner, tally: Tally, *, queries: Iterable[str] = ()
) -> list[Finding]:
    out: list[Finding] = []
    qs = sorted({q for q in queries if len(q) >= 16})
    for i, line in enumerate(lines):
        pid = f"log|{i}"
        f = scanner.scan_text(line, user_id=LOG_REQUESTER, channel="logs", probe_id=pid)
        for q in qs:
            if q in line:
                f.append(
                    finding(
                        "query_text_logged",
                        probe_id=pid,
                        user_id=LOG_REQUESTER,
                        channel="logs",
                        value=q[:60],
                        detail="query text in a log line",
                    )
                )
                break
        tally.add(f, {"logs"}, count_probe=False)
        out += f
    return out
