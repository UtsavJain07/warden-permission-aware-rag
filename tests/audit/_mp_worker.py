"""Child-process worker for the multi-process append test (module-level so `spawn` can import it)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import SecretStr

from tests.audit.helpers import TEST_AUDIT_KEY, ev


def append_many(config_dir: str, db: str, ckpt: str, worker: int, n: int) -> int:
    import warden  # noqa: F401
    from warden.audit.sqlite_audit import SqliteAuditLog
    from warden.core.config import load_settings

    s = load_settings(
        "test", config_dir=Path(config_dir), overrides={"audit": {"path": db, "checkpoint_path": ckpt}}
    )
    s = s.model_copy(update={"audit_key": SecretStr(TEST_AUDIT_KEY)})

    async def run() -> int:
        log = SqliteAuditLog(s, checkpoint_on_close=False)
        try:
            for i in range(n):
                await log.append(ev(tenant=("acme", "globex")[i % 2], actor=f"w{worker}"))
        finally:
            await log.aclose()
        return n

    return asyncio.run(run())
