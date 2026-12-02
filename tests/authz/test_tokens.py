"""JwtTokenService: issue/verify round trip and every negative case (HS256 only, 7 required claims)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from typing import Any

import jwt
import pytest
from pydantic import SecretStr

from warden.authz.tokens import REQUIRED_CLAIMS, JwtTokenService
from warden.core.errors import AuthError, ConfigError
from warden.core.models import DirectoryUser
from warden.core.protocols import TokenService

OTHER_SECRET = "another-secret-that-is-long-enough-000000000000"


@pytest.fixture
def svc(settings) -> JwtTokenService:
    return JwtTokenService(settings)


@pytest.fixture
def secret(settings) -> str:
    return settings.require_jwt_secret()


@pytest.fixture
def user() -> DirectoryUser:
    return DirectoryUser(
        user_id="acme.alice",
        tenant_id="acme",
        display_name="Alice",
        roles=frozenset({"engineer"}),
        groups=frozenset({"eng"}),
        clearance=1,
    )


def _b64(obj: Any) -> str:
    raw = obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _claims(settings, **over: Any) -> dict[str, Any]:
    now = int(time.time())
    c = {
        "sub": "acme.alice",
        "tid": "acme",
        "iat": now,
        "exp": now + 300,
        "iss": settings.auth.jwt.issuer,
        "aud": settings.auth.jwt.audience,
        "jti": str(uuid.uuid4()),
    }
    c.update(over)
    return c


def _sign(claims: dict[str, Any], key: str, alg: str = "HS256", headers: dict | None = None) -> str:
    return jwt.encode(claims, key, algorithm=alg, headers=headers)


def _sign_raw(claims: dict[str, Any], key: str, header: dict | None = None) -> str:
    """Hand-built HS256 JWS (PyJWT refuses to *encode* some malformed claims we still must reject)."""
    head, body = _b64(header or {"alg": "HS256", "typ": "JWT"}), _b64(claims)
    sig = hmac.new(key.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(sig)}"


def _reason(svc: JwtTokenService, token: Any) -> str:
    with pytest.raises(AuthError) as ei:
        svc.verify(token)
    assert str(ei.value) in {"invalid token", "token expired"}  # generic, never echoes token contents
    return ei.value.reason


# --------------------------------------------------------------------------- happy path
def test_protocol(svc) -> None:
    assert isinstance(svc, TokenService)


def test_roundtrip(svc, settings, user) -> None:
    tok = svc.issue(user)
    c = svc.verify(tok)
    assert (c.sub, c.tid, c.iss, c.aud) == ("acme.alice", "acme", settings.auth.jwt.issuer, "warden-api")
    assert c.exp - c.iat == settings.auth.jwt.ttl_s == svc.ttl_s
    assert uuid.UUID(c.jti).version == 4


def test_token_carries_only_identity_claims(svc, user) -> None:
    tok = svc.issue(user)
    assert jwt.get_unverified_header(tok) == {"alg": "HS256", "typ": "JWT"}
    body = jwt.decode(tok, options={"verify_signature": False})
    assert set(body) == set(REQUIRED_CLAIMS)
    assert "roles" not in body and "groups" not in body and "clearance" not in body


def test_jti_unique(svc, user) -> None:
    assert len({svc.verify(svc.issue(user)).jti for _ in range(50)}) == 50


def test_issue_refuses_inactive_user(svc, user) -> None:
    with pytest.raises(AuthError) as ei:
        svc.issue(user.model_copy(update={"active": False}))
    assert ei.value.reason == "inactive_user"


def test_extra_claims_are_ignored(svc, settings, secret) -> None:
    tok = _sign(
        _claims(settings, roles=["admin"], groups=["hr"], clearance=3, tenant_id="globex", admin=True), secret
    )
    c = svc.verify(tok)
    assert set(c.model_dump()) == set(REQUIRED_CLAIMS)
    assert c.tid == "acme"


def test_within_leeway_accepted(settings, user) -> None:
    leeway = settings.auth.jwt.leeway_s
    assert 2 < leeway <= 30
    past = JwtTokenService(settings, now=lambda: time.time() - settings.auth.jwt.ttl_s - (leeway - 2))
    JwtTokenService(settings).verify(past.issue(user))


def test_repr_hides_secret(svc, secret) -> None:
    assert secret not in repr(svc) and secret not in str(svc)


# --------------------------------------------------------------------------- negative cases
def test_expired(settings, svc, user) -> None:
    leeway = settings.auth.jwt.leeway_s
    old = JwtTokenService(settings, now=lambda: time.time() - settings.auth.jwt.ttl_s - leeway - 5)
    assert _reason(svc, old.issue(user)) == "expired"


def test_bad_signature(svc, settings) -> None:
    assert _reason(svc, _sign(_claims(settings), OTHER_SECRET)) == "invalid_token"


def test_tampered_payload(svc, user) -> None:
    tok = svc.issue(user)
    h, _p, s = tok.split(".")
    forged = _b64(jwt.decode(tok, options={"verify_signature": False}) | {"sub": "acme.hana"})
    assert _reason(svc, f"{h}.{forged}.{s}") == "invalid_token"


@pytest.mark.parametrize("alg", ["none", "None", "NONE", "nOnE"])
def test_alg_none(svc, settings, alg) -> None:
    tok = f"{_b64({'alg': alg, 'typ': 'JWT'})}.{_b64(_claims(settings))}."
    assert _reason(svc, tok) == "invalid_token"


def test_alg_none_with_signature_segment(svc, settings, secret) -> None:
    assert _reason(svc, _sign_raw(_claims(settings), secret, {"alg": "none"})) == "invalid_token"


@pytest.mark.filterwarnings("ignore::jwt.warnings.InsecureKeyLengthWarning")
@pytest.mark.parametrize("alg", ["HS384", "HS512"])
def test_other_hmac_algorithms_rejected(svc, settings, secret, alg) -> None:
    assert _reason(svc, _sign(_claims(settings), secret, alg=alg)) == "invalid_token"


def test_header_claims_rs256_but_hmac_signed(svc, settings, secret) -> None:
    tok = _sign_raw(_claims(settings), secret, {"alg": "RS256", "typ": "JWT"})
    assert _reason(svc, tok) == "invalid_token"


def test_crit_header_rejected(svc, settings, secret) -> None:
    tok = _sign(_claims(settings), secret, headers={"crit": ["exp"]})
    assert _reason(svc, tok) == "invalid_token"


def test_wrong_audience(svc, settings, secret) -> None:
    assert _reason(svc, _sign(_claims(settings, aud="someone-else"), secret)) == "invalid_token"


def test_audience_list_rejected(svc, settings, secret) -> None:
    aud = settings.auth.jwt.audience
    assert _reason(svc, _sign(_claims(settings, aud=[aud]), secret)) == "invalid_token"
    assert _reason(svc, _sign(_claims(settings, aud=[aud, "other"]), secret)) == "invalid_token"


def test_wrong_issuer(svc, settings, secret) -> None:
    assert _reason(svc, _sign(_claims(settings, iss="evil"), secret)) == "invalid_token"


@pytest.mark.parametrize("claim", REQUIRED_CLAIMS)
def test_missing_claim(svc, settings, secret, claim) -> None:
    c = _claims(settings)
    del c[claim]
    assert _reason(svc, _sign(c, secret)) == "invalid_token"


@pytest.mark.parametrize("claim", REQUIRED_CLAIMS)
def test_null_claim(svc, settings, secret, claim) -> None:
    assert _reason(svc, _sign_raw(_claims(settings, **{claim: None}), secret)) == "invalid_token"


def test_raw_signer_produces_valid_tokens(svc, settings, secret) -> None:
    # Guards the negative tests above: a well-formed hand-signed token IS accepted.
    assert svc.verify(_sign_raw(_claims(settings), secret)).sub == "acme.alice"


@pytest.mark.parametrize(
    "over",
    [
        {"sub": 42},
        {"sub": ""},
        {"sub": "Acme.Alice"},
        {"sub": "acme alice"},
        {"tid": ""},
        {"tid": "ACME"},
        {"tid": ["acme"]},
        {"jti": 7},
        {"jti": ""},
        {"jti": "x" * 200},
        {"iat": "1700000000"},
        {"iat": True},
    ],
)
def test_bad_claim_types(svc, settings, secret, over) -> None:
    assert _reason(svc, _sign(_claims(settings, **over), secret)) == "invalid_token"


def test_float_exp_rejected(svc, settings, secret) -> None:
    now = time.time()
    assert _reason(svc, _sign(_claims(settings, iat=int(now), exp=now + 300.5), secret)) == "invalid_token"


def test_iat_in_future(svc, settings, secret) -> None:
    now = int(time.time())
    assert _reason(svc, _sign(_claims(settings, iat=now + 120, exp=now + 300), secret)) == "invalid_token"


def test_nbf_in_future(svc, settings, secret) -> None:
    tok = _sign(_claims(settings, nbf=int(time.time()) + 120), secret)
    assert _reason(svc, tok) == "invalid_token"


def test_lifetime_longer_than_ttl_rejected(svc, settings, secret) -> None:
    now = int(time.time())
    tok = _sign(_claims(settings, iat=now, exp=now + settings.auth.jwt.ttl_s * 10), secret)
    assert _reason(svc, tok) == "invalid_token"


@pytest.mark.parametrize(
    "tok",
    ["", " ", "abc", "a.b", "a.b.c", "a.b.c.d", "....", "x" * 5000, None, 123, b"a.b.c"],
)
def test_garbage_tokens(svc, tok) -> None:
    assert _reason(svc, tok) == "invalid_token"


def test_unsigned_variant_of_valid_token(svc, user) -> None:
    h, p, _s = svc.issue(user).split(".")
    assert _reason(svc, f"{h}.{p}.") == "invalid_token"


# --------------------------------------------------------------------------- configuration
def test_short_secret_is_config_error(settings) -> None:
    with pytest.raises(ConfigError):
        JwtTokenService(settings.model_copy(update={"jwt_secret": SecretStr("too-short")}))


def test_missing_secret_is_config_error(settings) -> None:
    with pytest.raises(ConfigError):
        JwtTokenService(settings.model_copy(update={"jwt_secret": None}))
