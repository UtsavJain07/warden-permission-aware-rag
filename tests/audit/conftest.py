"""Audit fixtures: settings with a fixed dummy audit key + an initialised SqliteAuditLog in tmp_path."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from pydantic import SecretStr

from tests.audit.helpers import TEST_AUDIT_KEY
from warden.audit.sqlite_audit import SqliteAuditLog
from warden.core.config import Settings


@pytest.fixture
def audit_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"audit_key": SecretStr(TEST_AUDIT_KEY)})


@pytest.fixture
async def audit(audit_settings: Settings) -> AsyncIterator[SqliteAuditLog]:
    log = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    await log.init()
    yield log
    await log.aclose()
