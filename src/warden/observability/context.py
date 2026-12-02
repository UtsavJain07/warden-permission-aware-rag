"""Per-request context carried through async code via contextvars.

Besides the request id, the context holds a list of *sensitive strings* for the current request (the query text,
registered by the API before the pipeline runs). The log redaction filter scrubs them from every log line emitted
while the request is in flight, so even a careless `log.info("q=%s", query)` deep in another module cannot write
the query text to the logs.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

# Shorter strings are not scrubbed (they would mangle unrelated log text and carry little information).
MIN_SENSITIVE_LEN = 4
MAX_SENSITIVE_PER_REQUEST = 16


@dataclass
class RequestContext:
    request_id: str
    # Mutable on purpose: appends are visible to every holder of the context, even across copied contexts.
    sensitive: list[str] = field(default_factory=list)


_current: ContextVar[RequestContext | None] = ContextVar("warden_request_context", default=None)


def new_request_id() -> str:
    """Server-generated request id: uuid4 hex (32 chars)."""
    return uuid.uuid4().hex


def current() -> RequestContext | None:
    return _current.get()


def current_request_id() -> str | None:
    ctx = _current.get()
    return ctx.request_id if ctx is not None else None


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[RequestContext]:
    ctx = RequestContext(request_id=request_id or new_request_id())
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)


def mark_sensitive(*texts: str | None) -> None:
    """Register strings that must never appear in log output for the rest of the current request."""
    ctx = _current.get()
    if ctx is None:
        return
    for t in texts:
        if not t or not isinstance(t, str):
            continue
        for candidate in {t, t.strip()}:
            if (
                len(candidate) >= MIN_SENSITIVE_LEN
                and candidate not in ctx.sensitive
                and len(ctx.sensitive) < MAX_SENSITIVE_PER_REQUEST
            ):
                ctx.sensitive.append(candidate)


def sensitive_strings() -> tuple[str, ...]:
    ctx = _current.get()
    return tuple(ctx.sensitive) if ctx is not None else ()
