"""Structured logging with redaction: JSON lines (default) or a plain human format.

Every line carries the current request id. Rules (CONTRACTS §4 E): logs NEVER contain query text, answers,
tokens or secrets. Enforced in the formatter, independently of what the caller passes:

- `extra=` fields whose key names sensitive content (query, answer, text, snippet, token, authorization,
  *_key, *_secret, ...) are replaced by "[redacted]" (recursively for nested dicts);
- every string value and the message itself are scrubbed of: the configured secrets (JWT / audit / fp / ops
  keys, provider API keys), JWT-shaped strings, `Bearer ...` credentials, provider key shapes, fake test tokens,
  and the sensitive strings registered for the current request (`context.mark_sensitive`, i.e. the query);
- exceptions are logged as their TYPE plus a short frame list (file:line func) — never the exception message,
  which may embed user input (e.g. pydantic errors echo the offending value).
"""

from __future__ import annotations

import json as _json
import logging
import re
import sys
import traceback
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import IO, Any

from warden.observability.context import current_request_id, sensitive_strings

REDACTED = "[redacted]"

# Attributes every LogRecord has; anything else was passed via `extra=` and is emitted as a field.
_STD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
        "request_id",
        "color_message",  # uvicorn duplicate of msg with ANSI codes
    }
)

SENSITIVE_KEYS = frozenset(
    {
        "q",
        "query",
        "query_text",
        "question",
        "answer",
        "answer_text",
        "prompt",
        "messages",
        "text",
        "chunk_text",
        "snippet",
        "snippets",
        "citations",
        "content",
        "body",
        "token",
        "jwt",
        "authorization",
        "auth_header",
        "headers",
        "cookie",
        "set_cookie",
        "password",
        "secret",
        "api_key",
        "apikey",
        "reasoning",
        "credentials",
    }
)
_SENSITIVE_SUFFIXES = ("_token", "_secret", "_key", "_password", "_apikey")
# Any key starting with "reasoning" (model chain-of-thought fields) is redacted.
_SENSITIVE_PREFIXES = ("reasoning",)

_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/:=-]+")
_PROVIDER_KEY_RE = re.compile(r"\b(?:gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9_-]{20,})")
_FAKE_TOKEN_RE = re.compile(r"\bfake:[a-z0-9._-]+:[a-z0-9._-]+")
_MIN_SECRET_LEN = 8
_MAX_FRAMES = 8
_HANDLER_MARK = "_warden_log_handler"


def is_sensitive_key(key: str) -> bool:
    k = key.lower()
    return k in SENSITIVE_KEYS or k.endswith(_SENSITIVE_SUFFIXES) or k.startswith(_SENSITIVE_PREFIXES)


class Redactor:
    """Scrubs secrets / credentials / request-sensitive strings out of log values."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        # Longest first so a secret that contains another is removed whole.
        self.secrets = tuple(
            sorted({s for s in secrets if s and len(s) >= _MIN_SECRET_LEN}, key=len, reverse=True)
        )

    def scrub(self, s: str) -> str:
        for sec in self.secrets:
            if sec in s:
                s = s.replace(sec, REDACTED)
        for sens in sorted(sensitive_strings(), key=len, reverse=True):
            if sens in s:
                s = s.replace(sens, REDACTED)
        s = _JWT_RE.sub(REDACTED, s)
        s = _BEARER_RE.sub("Bearer " + REDACTED, s)
        s = _PROVIDER_KEY_RE.sub(REDACTED, s)
        s = _FAKE_TOKEN_RE.sub(REDACTED, s)
        return s

    def value(self, v: Any, depth: int = 0) -> Any:
        if depth > 6:
            return REDACTED
        if isinstance(v, str):
            return self.scrub(v)
        if isinstance(v, bool | int | float) or v is None:
            return v
        if isinstance(v, dict):
            return {
                str(k): (REDACTED if is_sensitive_key(str(k)) else self.value(x, depth + 1))
                for k, x in v.items()
            }
        if isinstance(v, list | tuple | set | frozenset):
            return [self.value(x, depth + 1) for x in v]
        return self.scrub(str(v))

    def extras(self, record: logging.LogRecord) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in record.__dict__.items():
            if k in _STD_ATTRS or k.startswith("_"):
                continue
            out[k] = REDACTED if is_sensitive_key(k) else self.value(v)
        return out

    def message(self, record: logging.LogRecord) -> str:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001  (bad %-args must not kill logging)
            msg = str(record.msg)
        return self.scrub(msg)


def _short_path(path: str) -> str:
    p = path.replace("\\", "/")
    for marker in ("/site-packages/", "/src/", "/tests/"):
        i = p.rfind(marker)
        if i >= 0:
            return p[i + len(marker) :]
    return p.rsplit("/", 1)[-1]


def exception_summary(exc_info: Any) -> dict[str, Any]:
    """Type + frames of an exception (and its cause chain types) — deliberately WITHOUT the message."""
    if not exc_info or exc_info is True:
        exc_info = sys.exc_info()
    etype, evalue, tb = exc_info
    if etype is None:
        return {}
    frames = traceback.extract_tb(tb)[-_MAX_FRAMES:] if tb is not None else []
    out: dict[str, Any] = {
        "exc_type": etype.__name__,
        "exc_where": [f"{_short_path(f.filename)}:{f.lineno} {f.name}" for f in frames],
    }
    chain: list[str] = []
    cur = (evalue.__cause__ or evalue.__context__) if evalue is not None else None
    while cur is not None and len(chain) < 4:
        chain.append(type(cur).__name__)
        cur = cur.__cause__ or cur.__context__
    if chain:
        out["exc_chain"] = chain
    return out


class JsonFormatter(logging.Formatter):
    def __init__(self, redactor: Redactor | None = None) -> None:
        super().__init__()
        self.redactor = redactor or Redactor()

    def format(self, record: logging.LogRecord) -> str:
        rid = getattr(record, "request_id", None) or current_request_id()
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": self.redactor.message(record),
            "request_id": rid if isinstance(rid, str) else None,
        }
        out.update(self.redactor.extras(record))
        if record.exc_info:
            out.update(exception_summary(record.exc_info))
        line = _json.dumps(out, ensure_ascii=False, default=str)
        return self.redactor.scrub(line)  # second pass over the serialized line


class PlainFormatter(logging.Formatter):
    def __init__(self, redactor: Redactor | None = None) -> None:
        super().__init__()
        self.redactor = redactor or Redactor()

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%H:%M:%S.%f")[:-3]
        rid = getattr(record, "request_id", None) or current_request_id() or "-"
        base = f"{ts} {record.levelname:<7} {record.name} [{rid}] {self.redactor.message(record)}"
        extras = self.redactor.extras(record)
        if extras:
            base += " " + " ".join(f"{k}={v}" for k, v in extras.items())
        if record.exc_info:
            s = exception_summary(record.exc_info)
            if s:
                base += f" exc_type={s['exc_type']} at={' <- '.join(reversed(s['exc_where']))}"
        return self.redactor.scrub(base)


def configure_logging(
    json: bool = True,
    level: str | int = "INFO",
    *,
    secrets: Iterable[str] = (),
    stream: IO[str] | None = None,
) -> logging.Handler:
    """Install ONE redacting handler on the root logger (idempotent: replaces a previous Warden handler)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, _HANDLER_MARK, False):
            root.removeHandler(h)
    handler = logging.StreamHandler(stream or sys.stderr)
    setattr(handler, _HANDLER_MARK, True)
    redactor = Redactor(secrets)
    handler.setFormatter(JsonFormatter(redactor) if json else PlainFormatter(redactor))
    root.addHandler(handler)
    root.setLevel(level.upper() if isinstance(level, str) else level)
    # uvicorn installs its own handlers; route its loggers through ours instead.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    # Third-party HTTP clients log full URLs / headers at DEBUG; keep them quiet.
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return handler


def settings_secrets(settings: Any) -> list[str]:
    """Secret values known to the settings (used only to scrub them from logs; never printed)."""
    out: list[str] = []
    for attr in ("jwt_secret", "audit_key", "fp_key", "ops_token", "groq_api_key", "gemini_api_key"):
        v = getattr(settings, attr, None)
        if v is None:
            continue
        raw = v.get_secret_value() if hasattr(v, "get_secret_value") else str(v)
        if raw:
            out.append(raw)
    return out


def configure_logging_from_settings(
    settings: Any, level: str | int = "INFO", *, stream: IO[str] | None = None
) -> logging.Handler:
    json = bool(getattr(getattr(settings, "observability", None), "log_json", True))
    return configure_logging(json=json, level=level, secrets=settings_secrets(settings), stream=stream)
