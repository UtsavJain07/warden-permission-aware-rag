"""JwtTokenService: HS256 access tokens carrying ONLY identity claims (sub, tid, iat, exp, iss, aud, jti).

Authorization attributes (roles, groups, clearance, active) are NEVER put in or read from the token: the
authenticator resolves them from the directory on every request, so a role change or deactivation is effective
immediately and a forged/extra claim cannot grant anything.

Verification is strict:
- algorithms=["HS256"] only (rejects alg=none, HS384/512, RS*/ES* and algorithm-confusion attempts), plus an
  explicit header check before decoding;
- all 7 claims required and type-checked (ints are real ints, strings are non-empty strings, `aud` must be the
  single configured audience — `strict_aud`), `sub`/`tid` must be valid ids;
- issuer + audience checked, leeway ≤ 30 s, `iat` not in the future, lifetime ≤ the configured TTL;
- every failure maps to AuthError(reason="expired") for an expired token, else AuthError(reason="invalid_token").
  Messages are generic (never echo token contents).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import jwt

from warden.core.config import Settings
from warden.core.errors import AuthError, ConfigError
from warden.core.models import DirectoryUser, TokenClaims, check_id

__all__ = ["REQUIRED_CLAIMS", "JwtTokenService"]

log = logging.getLogger(__name__)

REQUIRED_CLAIMS: tuple[str, ...] = ("sub", "tid", "iat", "exp", "iss", "aud", "jti")
_ALGORITHM = "HS256"
_MAX_LEEWAY_S = 30
_MAX_TOKEN_CHARS = 4096
_MAX_JTI_CHARS = 128


def _invalid() -> AuthError:
    return AuthError("invalid token", reason="invalid_token")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class JwtTokenService:
    """TokenService implementation. `now` is injectable for tests (issue side only; PyJWT checks real time)."""

    def __init__(self, settings: Settings, *, now: Callable[[], float] = time.time) -> None:
        cfg = settings.auth.jwt
        if cfg.algorithm != _ALGORITHM:
            raise ConfigError("only HS256 is supported for access tokens")
        self._secret = settings.require_jwt_secret()  # raises ConfigError if missing / < 32 chars
        self._issuer = cfg.issuer
        self._audience = cfg.audience
        self._ttl_s = int(cfg.ttl_s)
        self._leeway_s = max(0, min(int(cfg.leeway_s), _MAX_LEEWAY_S))
        self._now = now
        if not self._issuer or not self._audience:
            raise ConfigError("jwt issuer and audience must be non-empty")

    @property
    def ttl_s(self) -> int:
        return self._ttl_s

    def __repr__(self) -> str:  # never show the secret
        return f"JwtTokenService(iss={self._issuer!r}, aud={self._audience!r}, ttl_s={self._ttl_s})"

    # ------------------------------------------------------------------ issue
    def issue(self, user: DirectoryUser) -> str:
        """Mint a token for an ACTIVE directory user. Only the 7 identity claims are included."""
        if not isinstance(user, DirectoryUser):
            raise TypeError("issue() expects a DirectoryUser")
        if not user.active:
            raise AuthError("inactive user", reason="inactive_user")
        iat = int(self._now())
        claims = {
            "sub": user.user_id,
            "tid": user.tenant_id,
            "iat": iat,
            "exp": iat + self._ttl_s,
            "iss": self._issuer,
            "aud": self._audience,
            "jti": str(uuid.uuid4()),
        }
        return jwt.encode(claims, self._secret, algorithm=_ALGORITHM, headers={"typ": "JWT"})

    # ------------------------------------------------------------------ verify
    def verify(self, token: str) -> TokenClaims:
        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_CHARS:
            raise _invalid()
        try:
            header = jwt.get_unverified_header(token)
        except Exception:  # noqa: BLE001  (any parse problem is just an invalid token)
            raise _invalid() from None
        if not isinstance(header, dict) or header.get("alg") != _ALGORITHM:
            raise _invalid()
        if header.get("crit") is not None:  # we understand no critical extensions
            raise _invalid()
        try:
            payload = jwt.decode(
                token,
                self._secret,
                algorithms=[_ALGORITHM],
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway_s,
                options={
                    "require": list(REQUIRED_CLAIMS),
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                    "verify_iss": True,
                    "verify_aud": True,
                    "verify_sub": True,
                    "verify_jti": True,
                    "strict_aud": True,
                },
            )
        except jwt.ExpiredSignatureError:
            raise AuthError("token expired", reason="expired") from None
        except Exception:  # noqa: BLE001  (InvalidTokenError and anything unexpected → invalid, fail closed)
            raise _invalid() from None
        return self._claims(payload)

    def _claims(self, p: Any) -> TokenClaims:
        if not isinstance(p, dict):
            raise _invalid()
        for k in ("sub", "tid", "iss", "aud", "jti"):
            if not isinstance(p.get(k), str) or not p[k]:
                raise _invalid()
        if not (_is_int(p.get("iat")) and _is_int(p.get("exp"))):
            raise _invalid()
        if p["iss"] != self._issuer or p["aud"] != self._audience:  # re-checked: never trust a single layer
            raise _invalid()
        if len(p["jti"]) > _MAX_JTI_CHARS:
            raise _invalid()
        iat, exp = p["iat"], p["exp"]
        if exp <= iat or exp - iat > self._ttl_s + self._leeway_s:
            raise _invalid()  # longer-lived than anything we issue → not ours
        try:
            check_id(p["sub"])
            check_id(p["tid"])
        except ValueError:
            raise _invalid() from None
        # Extra claims (e.g. "roles", "groups", "clearance") are deliberately DROPPED here.
        return TokenClaims(
            sub=p["sub"], tid=p["tid"], iat=iat, exp=exp, jti=p["jti"], iss=p["iss"], aud=p["aud"]
        )
