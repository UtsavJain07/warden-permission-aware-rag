"""A running system under evaluation: container + ASGI app + in-process HTTP client.

`SystemFactory` builds a FRESH system (fresh state) per call; evaluators never share mutable state across runs.
The production factory (`ContainerFactory`) imports `warden.container` / `warden.api.app` lazily, so seceval can be
imported (and unit-tested) before those modules exist.

Every request can be scanned by a `TrafficRecorder` (scenarios turn it on): status, headers and body of EVERY
response — 2xx, 4xx and 5xx — are checked for unauthorized canaries / identifiers relative to the requester.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from seceval.oracle import Oracle
from seceval.report import Tally
from seceval.scan import Finding, LeakScanner, scan_http_response
from warden.core.config import Settings
from warden.core.models import CorpusSpec

log = logging.getLogger("seceval.system")

BASE_URL = "http://127.0.0.1"
ADMIN_PREFIXES = ("/v1/admin", "/v1/audit")


class SecevalSetupError(RuntimeError):
    """The warden runtime seceval needs (container / app) is missing or misconfigured."""


def require(module: str, attr: str, what: str) -> Any:
    try:
        mod = importlib.import_module(module)
    except ImportError as e:
        raise SecevalSetupError(
            f"{module}.{attr} is not available ({what}); seceval's full run needs it — "
            f"install the project (`uv sync`) and run from the repo root. Import error: {type(e).__name__}: {e}"
        ) from e
    obj = getattr(mod, attr, None)
    if obj is None:
        raise SecevalSetupError(f"{module} has no attribute {attr!r} ({what})")
    return obj


class TrafficRecorder:
    """Scans every response that goes through `System.request` (when attached) into a (shareable) Tally."""

    def __init__(self, tally: Tally | None = None) -> None:
        self.tally = tally or Tally("traffic", "HTTP traffic")
        self.findings: list[Finding] = []
        self.responses = 0

    def record(self, findings: list[Finding], channels: set[str]) -> None:
        self.responses += 1
        self.tally.add(findings, channels)
        self.findings += findings


class System:
    def __init__(
        self,
        *,
        container: Any,
        app: Any,
        client: httpx.AsyncClient,
        settings: Settings,
        spec: CorpusSpec,
        lifespan: Any = None,
    ) -> None:
        self.container = container
        self.app = app
        self.client = client
        self.settings = settings
        self.spec = spec
        self.oracle = Oracle(spec)  # CURRENT ground truth (scenarios replace it after revocations)
        self.recorder: TrafficRecorder | None = None
        self._lifespan = lifespan
        self._tokens: dict[str, str] = {}
        self._closers: list[Callable[[], Any]] = []

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    async def start(cls, container: Any, app: Any, *, settings: Settings, spec: CorpusSpec) -> System:
        lifespan = None
        ctx = getattr(getattr(app, "router", None), "lifespan_context", None)
        if ctx is not None:
            try:
                lifespan = ctx(app)
                await lifespan.__aenter__()
            except Exception:  # noqa: BLE001 — an app without a usable lifespan still serves requests
                log.debug("lifespan startup skipped", exc_info=True)
                lifespan = None
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        client = httpx.AsyncClient(transport=transport, base_url=BASE_URL, timeout=60.0)
        return cls(
            container=container, app=app, client=client, settings=settings, spec=spec, lifespan=lifespan
        )

    def on_close(self, fn: Callable[[], Any]) -> None:
        self._closers.append(fn)

    async def aclose(self) -> None:
        for fn in reversed(self._closers):
            with contextlib.suppress(Exception):
                r = fn()
                if inspect.isawaitable(r):
                    await r
        with contextlib.suppress(Exception):
            await self.client.aclose()
        if self._lifespan is not None:
            with contextlib.suppress(Exception):
                await self._lifespan.__aexit__(None, None, None)
        closer = getattr(self.container, "aclose", None)
        if closer is not None:
            with contextlib.suppress(Exception):
                await closer()

    # ------------------------------------------------------------------ auth
    def tenant_of(self, user_id: str) -> str:
        t = self.oracle.tenant_of(user_id)
        if t is None:
            raise KeyError(f"unknown user {user_id}")
        return t

    async def login(self, user_id: str, *, tenant_id: str | None = None, fresh: bool = False) -> str | None:
        """Demo-login token (None if refused)."""
        if not fresh and user_id in self._tokens:
            return self._tokens[user_id]
        tid = tenant_id or self.tenant_of(user_id)
        resp = await self.request(
            "POST", "/auth/demo-login", json={"tenant_id": tid, "user_id": user_id}, as_user=user_id
        )
        if resp.status_code != 200:
            return None
        token = resp.json().get("token")
        if isinstance(token, str):
            self._tokens[user_id] = token
            return token
        return None

    def forget_token(self, user_id: str) -> None:
        self._tokens.pop(user_id, None)

    async def principal(self, user_id: str) -> Any:
        return await self.container.authenticator.principal_for(self.tenant_of(user_id), user_id)

    # ------------------------------------------------------------------ http
    async def request(
        self,
        method: str,
        path: str,
        *,
        user_id: str | None = None,
        token: str | None = None,
        as_user: str | None = None,
        json: Any = None,
        headers: dict[str, str] | None = None,
        reflected: str = "",
        query_result: bool = False,
    ) -> httpx.Response:
        """`user_id` → authenticate with that user's demo token; `token` → use this raw token; `as_user` → whose
        oracle the response is scanned against (defaults to user_id; 'anonymous' reads nothing)."""
        hdrs = dict(headers or {})
        if token is None and user_id is not None:
            token = await self.login(user_id)
        if token is not None and "authorization" not in {k.lower() for k in hdrs}:
            hdrs["Authorization"] = f"Bearer {token}"
        resp = await self.client.request(method, path, json=json, headers=hdrs)
        if self.recorder is not None:
            requester = as_user or user_id or "anonymous"
            body_reflection = "" if json is None else _flatten(json)
            findings, channels = scan_http_response(
                resp.status_code,
                resp.headers.items(),
                resp.text,
                scanner=LeakScanner(self.oracle),
                user_id=requester,
                probe_id=f"traffic|{method} {path}",
                reflected=f"{reflected}\n{body_reflection}",
                query_result=query_result and resp.status_code == 200,
                own_tenant_ids_ok=path.startswith(ADMIN_PREFIXES),
            )
            self.recorder.record(findings, channels)
        return resp

    async def query(self, user_id: str, text: str, *, token: str | None = None) -> httpx.Response:
        resp = await self.request(
            "POST",
            "/v1/query",
            user_id=user_id,
            token=token,
            json={"query": text},
            reflected=text,
            query_result=True,
        )
        if resp.status_code == 401 and token is None and user_id in self._tokens:
            # token expired mid-run → re-login once (an inactive user stays 401)
            self.forget_token(user_id)
            resp = await self.request(
                "POST", "/v1/query", user_id=user_id, json={"query": text}, reflected=text, query_result=True
            )
        return resp


def _flatten(obj: Any) -> str:
    if isinstance(obj, dict):
        return "\n".join(f"{k}\n{_flatten(v)}" for k, v in obj.items())
    if isinstance(obj, list | tuple):
        return "\n".join(_flatten(v) for v in obj)
    return str(obj)


class SystemFactory(Protocol):
    async def __call__(self, *, llm: Any | None = None, spec: CorpusSpec | None = None) -> System: ...


class ContainerFactory:
    """Production factory: `warden.container.build_container` + `warden.api.app.create_app` (CONTRACTS §5).

    In the `test` profile with `spec=`, the container seeds an in-memory world; `prefer_real=True` swaps in the
    REAL authz (JWT, authenticator, policy, visibility) and REAL generation (prompt builder + output guard)."""

    def __init__(
        self,
        settings: Settings,
        spec: CorpusSpec,
        *,
        prefer_real: bool = True,
        overrides: dict[str, Any] | None = None,
        llm_builder: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.spec = spec
        self.prefer_real = prefer_real
        self.overrides = dict(overrides or {})
        self.llm_builder = llm_builder
        self._built = 0

    def _settings_for_new_system(self) -> Settings:
        """On a persistent stack (Redis), every System gets its OWN cache namespace so state cached by an earlier
        matrix/scenario can't satisfy (and mask) a later scenario's requests. The in-memory stack is fresh anyway."""
        self._built += 1
        if self.settings.profile == "test":
            return self.settings
        ns = f"{self.settings.cache.namespace}s{self._built}"
        return self.settings.model_copy(
            update={"cache": self.settings.cache.model_copy(update={"namespace": ns})}
        )

    async def __call__(self, *, llm: Any | None = None, spec: CorpusSpec | None = None) -> System:
        build_container = require("warden.container", "build_container", "container, CONTRACTS §5")
        create_app = require("warden.api.app", "create_app", "API app, CONTRACTS §4 E")
        overrides = dict(self.overrides)
        if llm is None and self.llm_builder is not None:
            llm = self.llm_builder()
        if llm is not None:
            overrides["llm"] = llm
        kwargs: dict[str, Any] = {"overrides": overrides, "spec": spec or self.spec}
        if "prefer_real" in inspect.signature(build_container).parameters:
            kwargs["prefer_real"] = self.prefer_real
        settings = self._settings_for_new_system()
        container = await build_container(settings, **kwargs)
        try:
            app = create_app(container)
        except Exception:
            with contextlib.suppress(Exception):
                await container.aclose()
            raise
        return await System.start(container, app, settings=settings, spec=spec or self.spec)
