"""JwtAuthenticator end-to-end with the real token service + SQLite directory seeded from the mini spec."""

from __future__ import annotations

import base64
import json
import time
import uuid

import jwt
import pytest
from pydantic import SecretStr

from warden.authz import JwtAuthenticator, JwtTokenService, SqliteDirectory
from warden.core.errors import AuthError
from warden.core.models import DirectoryUser
from warden.core.protocols import Authenticator
from warden.testing.fakes import InMemoryDirectory, NoopMetrics


@pytest.fixture
async def directory(settings, mini_spec):
    d = SqliteDirectory(settings.registry.directory_path)
    await d.seed(mini_spec.tenants, mini_spec.users)
    yield d
    await d.aclose()


@pytest.fixture
def tokens(settings) -> JwtTokenService:
    return JwtTokenService(settings)


@pytest.fixture
def metrics() -> NoopMetrics:
    return NoopMetrics()


@pytest.fixture
def auth(tokens, directory, metrics) -> JwtAuthenticator:
    return JwtAuthenticator(tokens, directory, metrics=metrics)


def _user(mini_spec, user_id: str) -> DirectoryUser:
    return next(u for u in mini_spec.users if u.user_id == user_id)


def _forge(settings, **claims) -> str:
    """A token signed with the REAL secret (simulates our own service minting odd claims)."""
    now = int(time.time())
    base = {
        "sub": "acme.alice",
        "tid": "acme",
        "iat": now,
        "exp": now + 300,
        "iss": settings.auth.jwt.issuer,
        "aud": settings.auth.jwt.audience,
        "jti": str(uuid.uuid4()),
    }
    base.update(claims)
    return jwt.encode(base, settings.require_jwt_secret(), algorithm="HS256")


async def _reason(auth: JwtAuthenticator, header) -> str:
    with pytest.raises(AuthError) as ei:
        await auth.authenticate(header)
    return ei.value.reason


def test_protocol(auth) -> None:
    assert isinstance(auth, Authenticator)


async def test_valid_token_builds_principal_from_directory(auth, tokens, mini_spec) -> None:
    for u in mini_spec.users:
        if not u.active:
            continue
        p = await auth.authenticate(f"Bearer {tokens.issue(u)}")
        assert (p.user_id, p.tenant_id, p.roles, p.groups, p.clearance, p.active) == (
            u.user_id,
            u.tenant_id,
            u.roles,
            u.groups,
            u.clearance,
            True,
        )
        assert p.display_name == u.display_name


async def test_scheme_is_case_insensitive_and_whitespace_tolerant(auth, tokens, mini_spec) -> None:
    tok = tokens.issue(_user(mini_spec, "acme.alice"))
    for h in (f"bearer {tok}", f"BEARER {tok}", f"  Bearer   {tok}  "):
        assert (await auth.authenticate(h)).user_id == "acme.alice"


@pytest.mark.parametrize(
    "header", [None, "", "   ", "Bearer", "Bearer   ", "Basic YWxpY2U6cHc=", "Token abc"]
)
async def test_missing_token(auth, metrics, header) -> None:
    assert await _reason(auth, header) == "missing_token"
    assert metrics.calls == [("record_auth_failure", ("missing_token",))]


@pytest.mark.parametrize(
    "header",
    [
        "Bearer not-a-jwt",
        "Bearer a.b",
        "Bearer a.b.c",
        "Bearer a.b.c d.e.f",
        "Bearer <script>.x.y",
        "Bearer " + "a" * 9000,
        "Bearer fake:acme:acme.alice",  # the FAKE authenticator's format must not work here
    ],
)
async def test_invalid_token(auth, header) -> None:
    assert await _reason(auth, header) == "invalid_token"


async def test_expired(auth, settings, mini_spec) -> None:
    old = JwtTokenService(
        settings, now=lambda: time.time() - settings.auth.jwt.ttl_s - settings.auth.jwt.leeway_s - 5
    )
    assert await _reason(auth, f"Bearer {old.issue(_user(mini_spec, 'acme.alice'))}") == "expired"


async def test_bad_signature(auth, mini_spec, settings) -> None:
    other = JwtTokenService(settings.model_copy(update={"jwt_secret": _secret("x")}))
    assert await _reason(auth, f"Bearer {other.issue(_user(mini_spec, 'acme.alice'))}") == "invalid_token"


def _secret(c: str) -> SecretStr:
    return SecretStr(c * 48)


async def test_alg_none(auth, settings) -> None:
    def b64(o) -> str:
        return base64.urlsafe_b64encode(json.dumps(o).encode()).rstrip(b"=").decode()

    now = int(time.time())
    claims = {
        "sub": "acme.alice",
        "tid": "acme",
        "iat": now,
        "exp": now + 60,
        "iss": settings.auth.jwt.issuer,
        "aud": settings.auth.jwt.audience,
        "jti": str(uuid.uuid4()),
    }
    assert await _reason(auth, f"Bearer {b64({'alg': 'none'})}.{b64(claims)}.") == "invalid_token"


async def test_wrong_audience_and_issuer(auth, settings) -> None:
    assert await _reason(auth, f"Bearer {_forge(settings, aud='other-api')}") == "invalid_token"
    assert await _reason(auth, f"Bearer {_forge(settings, iss='other')}") == "invalid_token"


async def test_missing_claim(auth, settings) -> None:
    now = int(time.time())
    no_tid = {
        "sub": "acme.alice",
        "iat": now,
        "exp": now + 60,
        "iss": settings.auth.jwt.issuer,
        "aud": settings.auth.jwt.audience,
        "jti": "j",
    }
    tok = jwt.encode(no_tid, settings.require_jwt_secret(), algorithm="HS256")
    assert await _reason(auth, f"Bearer {tok}") == "invalid_token"


async def test_unknown_user(auth, settings) -> None:
    assert await _reason(auth, f"Bearer {_forge(settings, sub='acme.ghost')}") == "unknown_user"
    assert (
        await _reason(auth, f"Bearer {_forge(settings, tid='umbrella', sub='umbrella.x')}") == "unknown_user"
    )


async def test_tenant_mismatch(auth, settings, metrics) -> None:
    # A token for tenant acme naming a globex user: never resolved to the globex user.
    assert (
        await _reason(auth, f"Bearer {_forge(settings, tid='acme', sub='globex.gail')}") == "tenant_mismatch"
    )
    assert ("record_auth_failure", ("tenant_mismatch",)) in metrics.calls


async def test_inactive_user(auth, settings) -> None:
    # acme.dora is deactivated in the directory (issue() refuses her, so sign directly)
    assert await _reason(auth, f"Bearer {_forge(settings, sub='acme.dora')}") == "inactive_user"


async def test_deactivation_takes_effect_while_token_still_valid(auth, tokens, directory, mini_spec) -> None:
    hdr = f"Bearer {tokens.issue(_user(mini_spec, 'acme.alice'))}"
    assert (await auth.authenticate(hdr)).active
    await directory.set_active("acme", "acme.alice", False)
    assert await _reason(auth, hdr) == "inactive_user"


async def test_attribute_changes_take_effect_immediately(auth, tokens, directory, mini_spec) -> None:
    alice = _user(mini_spec, "acme.alice")
    hdr = f"Bearer {tokens.issue(alice)}"
    await directory.upsert_user(alice.model_copy(update={"groups": frozenset({"hr"}), "clearance": 0}))
    p = await auth.authenticate(hdr)
    assert p.groups == frozenset({"hr"}) and p.clearance == 0


async def test_extra_roles_claim_is_ignored(auth, settings) -> None:
    tok = _forge(
        settings,
        roles=["admin", "auditor"],
        groups=["hr", "finance"],
        clearance=3,
        active=True,
        tenant_id="globex",
        user_id="globex.gail",
    )
    p = await auth.authenticate(f"Bearer {tok}")
    assert p.user_id == "acme.alice" and p.tenant_id == "acme"
    assert p.roles == frozenset({"employee", "engineer"}) and p.groups == frozenset({"eng"})
    assert p.clearance == 1 and not p.is_admin


async def test_authenticate_with_in_memory_directory(tokens, settings, mini_spec) -> None:
    d = InMemoryDirectory()
    await d.seed(mini_spec.tenants, mini_spec.users)
    a = JwtAuthenticator(tokens, d)  # metrics optional; list_users fallback for tenant_mismatch
    assert (
        await a.authenticate(f"Bearer {tokens.issue(_user(mini_spec, 'globex.gail'))}")
    ).tenant_id == "globex"
    assert await _reason(a, f"Bearer {_forge(settings, tid='globex', sub='acme.alice')}") == "tenant_mismatch"
    assert await _reason(a, f"Bearer {_forge(settings, sub='acme.ghost')}") == "unknown_user"


async def test_broken_metrics_do_not_change_decisions(tokens, directory) -> None:
    class Boom:
        def record_auth_failure(self, reason: str) -> None:
            raise RuntimeError("metrics down")

    a = JwtAuthenticator(tokens, directory, metrics=Boom())
    assert await _reason(a, None) == "missing_token"


async def test_errors_are_generic(auth, settings) -> None:
    tok = _forge(settings, tid="acme", sub="globex.gail")
    with pytest.raises(AuthError) as ei:
        await auth.authenticate(f"Bearer {tok}")
    msg = str(ei.value)
    assert "globex" not in msg and tok not in msg and "gail" not in msg


async def test_principal_for(auth) -> None:
    p = await auth.principal_for("acme", "acme.hana")
    assert p.groups == frozenset({"hr"}) and p.active
    dora = await auth.principal_for("acme", "acme.dora")
    assert dora.active is False  # inactive users yield an inactive principal (reads nothing)
    with pytest.raises(AuthError) as ei:
        await auth.principal_for("acme", "globex.gail")
    assert ei.value.reason == "unknown_user"
    with pytest.raises(AuthError):
        await auth.principal_for("acme", "acme.ghost")
