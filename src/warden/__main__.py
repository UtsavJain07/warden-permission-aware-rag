"""Warden CLI.

python -m warden secrets                 generate missing local secrets into .env (values never printed)
python -m warden corpus [--mode prose]   render data/corpus/spec.yaml into markdown docs
python -m warden ingest                  seed directory + index + registry from the rendered corpus
python -m warden serve                   run the API + web UI on settings.api.host:port
python -m warden ask USER "question"     run one query as a directory user (no token needed)
python -m warden smoke                   live end-to-end smoke: same questions as several users
python -m warden reconcile               apply the outbox + repair index/registry ACL drift
python -m warden audit-verify            verify every tenant's audit chain (+ _platform)
python -m warden checkpoint              write signed audit chain heads
python -m warden directory set-active USER true|false
python -m warden directory set-groups USER g1,g2
python -m warden directory set-clearance USER 0..3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets as pysecrets
import sys
import uuid
from pathlib import Path
from typing import Any

import warden  # noqa: F401  (sets model cache env vars)
from warden.core.config import Settings, load_settings
from warden.core.models import PLATFORM_TENANT, AuditEvent, now_us

SECRET_KEYS = ("WD_JWT_SECRET", "WD_AUDIT_KEY", "WD_FP_KEY", "WD_OPS_TOKEN")


def _env_key(line: str) -> str | None:
    if "=" not in line or line.lstrip().startswith("#"):
        return None
    return line.split("=", 1)[0].strip().removeprefix("export ").strip()


def _is_empty_value(line: str) -> bool:
    return line.split("=", 1)[1].strip() in ("", '""', "''")


def cmd_secrets(_: Settings | None) -> int:
    """Create .env if needed and give every WD_* secret a random value. Missing keys are appended; empty ones
    (`KEY=`, as in a copied .env.example) are filled in place. A value that is already set is never changed, and
    values are never printed."""
    env = Path(".env")
    lines = env.read_text().splitlines() if env.exists() else []
    last: dict[str, int] = {}  # dotenv uses the last occurrence of a key
    for i, ln in enumerate(lines):
        key = _env_key(ln)
        if key in SECRET_KEYS:
            last[key] = i
    added: list[str] = []
    for k in SECRET_KEYS:
        if k not in last:
            lines.append(f"{k}={pysecrets.token_urlsafe(48)}")
            added.append(k)
        elif _is_empty_value(lines[last[k]]):
            lines[last[k]] = f"{k}={pysecrets.token_urlsafe(48)}"
            added.append(k)
    env.write_text("".join(f"{ln}\n" for ln in lines))
    env.chmod(0o600)
    print(f"secrets added: {added or 'none (all present)'}")
    return 0


async def _container(s: Settings):
    from warden.container import build_container

    return await build_container(s)


def _spec(s: Settings):
    from warden.core.spec import load_spec

    return load_spec(s.corpus.spec_path)


async def cmd_corpus(s: Settings, mode: str) -> int:
    from warden.corpus.render import render_corpus

    spec = _spec(s)
    llm = None
    if mode == "prose":
        from warden.llm import build_llm_stack

        llm = build_llm_stack(s)
    report = await _maybe_await(render_corpus(s, spec, mode=mode, llm=llm))
    print(json.dumps(_jsonable(report), indent=2, default=str))
    if llm is not None:
        await llm.aclose()
    return 0


async def cmd_ingest(s: Settings) -> int:
    from warden.ingest.pipeline import ingest_corpus

    spec = _spec(s)
    c = await _container(s)
    try:
        # directory must be seeded before the index knows the tenants' tenancy
        await c.directory.seed(spec.tenants, spec.users)
        await c.index.ensure_collections(
            spec.tenants
        )  # registers each tenant's tenancy + creates collections
        await c.outbox.run_once()  # apply pending ACL/delete syncs BEFORE re-upserting points
        report = await ingest_corpus(
            settings=s,
            spec=spec,
            directory=c.directory,
            registry=c.registry,
            index=c.index,
            embedder=c.embedder,
        )
        await c.outbox.run_once()  # deletions enqueue delete_doc items
        rep = _jsonable(report)
        for t in spec.tenants:
            # each tenant chain gets ONLY its own counts (never other tenants' doc ids)
            await c.audit.append(
                AuditEvent(
                    tenant_id=t.tenant_id,
                    event_type="ingest",
                    actor="system",
                    request_id=uuid.uuid4().hex,
                    ts_us=now_us(),
                    details=_strip_floats(report.audit_details(t.tenant_id)),
                )
            )
        print(json.dumps(rep, indent=2, default=str))
    finally:
        await c.aclose()
    return 0


def answer_key_warning(s: Settings) -> str | None:
    """Startup warning when the answer model's provider has no API key (every question would return 503)."""
    alias = s.generation.answer_model
    if s.api_key_for(alias):
        return None
    env = s.provider_for(alias).api_key_env
    return (
        f"warning: {env} is not set. The web UI and logins work, but every question returns HTTP 503 "
        f"until you add {env} to .env and restart."
    )


def cmd_serve(s: Settings) -> int:
    import uvicorn

    from warden.api.app import create_app
    from warden.container import build_container

    warning = answer_key_warning(s)
    if warning:
        print(warning, file=sys.stderr)

    async def factory():
        return create_app(await build_container(s))

    app = asyncio.run(factory())
    uvicorn.run(app, host=s.api.host, port=s.api.port, log_level="warning")
    return 0


async def cmd_ask(s: Settings, user_id: str, question: str) -> int:
    c = await _container(s)
    try:
        tenant = user_id.split(".", 1)[0]
        p = await c.authenticator.principal_for(tenant, user_id)
        res = await c.query_service.run(p, question, uuid.uuid4().hex)
        print(json.dumps(res.model_dump(mode="json"), indent=2))
    finally:
        await c.aclose()
    return 0


async def cmd_smoke(s: Settings) -> int:
    """Same questions, different users: shows tenant isolation + role filtering end to end (live LLM)."""
    spec = _spec(s)
    c = await _container(s)
    pto = next(
        (
            f.question
            for d in spec.documents
            for f in d.facts
            if "pto" in f.question.lower() or "paid time off" in f.question.lower()
        ),
        "How many PTO days do employees get per year?",
    )
    users = [u for u in spec.users if u.active]
    picks: list[str] = []
    for t in spec.tenants:
        tu = [u for u in users if u.tenant_id == t.tenant_id]
        picks += [u.user_id for u in sorted(tu, key=lambda u: u.clearance)[:1]]
        picks += [u.user_id for u in sorted(tu, key=lambda u: -u.clearance)[:1]]
    try:
        for uid in dict.fromkeys(picks):
            p = await c.authenticator.principal_for(uid.split(".", 1)[0], uid)
            res = await c.query_service.run(p, pto, uuid.uuid4().hex)
            print(f"\n[{uid}] refused={res.refused} docs={[d.doc_id for d in res.trace.context_docs]}")
            print("  " + res.answer[:300].replace("\n", " "))
    finally:
        await c.aclose()
    return 0


async def cmd_reconcile(s: Settings) -> int:
    c = await _container(s)
    try:
        n = await c.outbox.run_once()
        out: dict[str, Any] = {"outbox_applied": n, "tenants": {}}
        for t in await c.directory.list_tenants():
            out["tenants"][t.tenant_id] = _jsonable(await c.outbox.reconcile(t.tenant_id))
        print(json.dumps(out, indent=2, default=str))
    finally:
        await c.aclose()
    return 0


async def cmd_audit_verify(s: Settings) -> int:
    c = await _container(s)
    ok = True
    try:
        tenants = [t.tenant_id for t in await c.directory.list_tenants()] + [PLATFORM_TENANT]
        for t in tenants:
            v = await c.audit.verify(t)
            ok &= v.ok
            print(json.dumps(v.model_dump(mode="json")))
    finally:
        await c.aclose()
    return 0 if ok else 2


async def cmd_checkpoint(s: Settings) -> int:
    c = await _container(s)
    try:
        print(json.dumps(await c.audit.checkpoint(), indent=2, default=str))
    finally:
        await c.aclose()
    return 0


async def cmd_directory(s: Settings, action: str, user_id: str, value: str) -> int:
    c = await _container(s)
    try:
        tenant = user_id.split(".", 1)[0]
        u = await c.directory.get_user(tenant, user_id)
        if u is None:
            print("unknown user", file=sys.stderr)
            return 1
        if action == "set-active":
            ver = await c.directory.set_active(tenant, user_id, value.lower() in ("1", "true", "yes"))
        elif action == "set-groups":
            ver = await c.directory.upsert_user(
                u.model_copy(update={"groups": frozenset(g for g in value.split(",") if g)})
            )
        elif action == "set-clearance":
            ver = await c.directory.upsert_user(u.model_copy(update={"clearance": int(value)}))
        else:
            print(f"unknown action {action}", file=sys.stderr)
            return 1
        await c.audit.append(
            AuditEvent(
                tenant_id=tenant,
                event_type="directory_change",
                actor="operator",
                request_id=uuid.uuid4().hex,
                ts_us=now_us(),
                details={"user_id": user_id, "change": f"{action}={value}"},
            )
        )
        print(f"directory_version={ver}")
    finally:
        await c.aclose()
    return 0


# ------------------------------------------------------------------------------------------- helpers
async def _maybe_await(x: Any) -> Any:
    return await x if asyncio.iscoroutine(x) else x


def _jsonable(x: Any) -> Any:
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json")
    return x


def _strip_floats(x: Any) -> Any:
    if isinstance(x, float):
        return f"{x:.4f}"
    if isinstance(x, dict):
        return {k: _strip_floats(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_strip_floats(v) for v in x]
    return x


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="warden")
    ap.add_argument("--profile", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("secrets")
    pc = sub.add_parser("corpus")
    pc.add_argument("--mode", choices=["template", "prose"], default=None)
    sub.add_parser("ingest")
    sub.add_parser("serve")
    pa = sub.add_parser("ask")
    pa.add_argument("user_id")
    pa.add_argument("question")
    sub.add_parser("smoke")
    sub.add_parser("reconcile")
    sub.add_parser("audit-verify")
    sub.add_parser("checkpoint")
    pd = sub.add_parser("directory")
    pd.add_argument("action", choices=["set-active", "set-groups", "set-clearance"])
    pd.add_argument("user_id")
    pd.add_argument("value")
    a = ap.parse_args(argv)

    if a.cmd == "secrets":
        return cmd_secrets(None)
    s = load_settings(a.profile)
    from warden.observability.logging import configure_logging_from_settings

    configure_logging_from_settings(s, level="WARNING" if a.cmd != "serve" else "INFO")
    if a.cmd == "serve":
        return cmd_serve(s)
    coro = {
        "corpus": lambda: cmd_corpus(s, a.mode or s.corpus.render_mode),
        "ingest": lambda: cmd_ingest(s),
        "ask": lambda: cmd_ask(s, a.user_id, a.question),
        "smoke": lambda: cmd_smoke(s),
        "reconcile": lambda: cmd_reconcile(s),
        "audit-verify": lambda: cmd_audit_verify(s),
        "checkpoint": lambda: cmd_checkpoint(s),
        "directory": lambda: cmd_directory(s, a.action, a.user_id, a.value),
    }[a.cmd]()
    return asyncio.run(coro)


if __name__ == "__main__":
    raise SystemExit(main())
