"""JwtAuthenticator: 'Bearer <jwt>' → verified claims → directory lookup (tid, sub) → Principal.

The Principal is built from the DIRECTORY row only. From the token we use exactly two claims, `tid` and `sub`, as
the lookup key; any other claim (roles, groups, clearance, ...) is ignored, so stale or forged attributes in a
token can never grant access, and role changes / deactivation take effect on the next request.

Failure reasons (AuthError.reason → metric label / audit detail; the HTTP body is always a generic 401):
  missing_token   no Authorization header, empty, or not a Bearer credential
  invalid_token   malformed header/token, bad signature, wrong alg/iss/aud, missing claims, ...
  expired         token past `exp` (+ leeway)
  unknown_user    (tid, sub) not in the directory
  tenant_mismatch the user exists, but in a different tenant than the token's `tid`
  inactive_user   the directory says the user is deactivated
"""

from __future__ import annotations

import logging
import re
from typing import Any

from warden.core.errors import AuthError
from warden.core.models import DirectoryUser, Principal
from warden.core.protocols import Directory, TokenService

__all__ = ["JwtAuthenticator"]

log = logging.getLogger(__name__)

_MAX_HEADER_CHARS = 8192
_JWT_SHAPE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*$")


def _principal_from_user(u: DirectoryUser) -> Principal:
    """The ONE place a Principal is built from a directory row (kept private on purpose)."""
    return Principal(
        user_id=u.user_id,
        tenant_id=u.tenant_id,
        display_name=u.display_name,
        roles=frozenset(u.roles),
        groups=frozenset(u.groups),
        clearance=u.clearance,
        active=u.active,
    )


class JwtAuthenticator:
    """Authenticator protocol on top of a TokenService (JwtTokenService) and a Directory (SqliteDirectory)."""

    def __init__(self, tokens: TokenService, directory: Directory, metrics: Any | None = None) -> None:
        self.tokens = tokens
        self.directory = directory
        self.metrics = metrics

    def __repr__(self) -> str:
        return "JwtAuthenticator()"

    # ------------------------------------------------------------------ helpers
    def _fail(self, reason: str, msg: str) -> AuthError:
        if self.metrics is not None:
            try:
                self.metrics.record_auth_failure(reason)
            except Exception:  # noqa: BLE001  (metrics must never change an auth decision)
                log.debug("auth failure metric not recorded", exc_info=True)
        return AuthError(msg, reason=reason)

    def _bearer_token(self, authorization_header: str | None) -> str:
        if authorization_header is None or not isinstance(authorization_header, str):
            raise self._fail("missing_token", "missing token")
        if len(authorization_header) > _MAX_HEADER_CHARS:
            raise self._fail("invalid_token", "invalid token")
        parts = authorization_header.strip().split()
        if not parts or parts[0].lower() != "bearer":
            raise self._fail("missing_token", "missing token")  # no Bearer credential presented
        if len(parts) == 1:
            raise self._fail("missing_token", "missing token")
        if len(parts) != 2 or not _JWT_SHAPE.match(parts[1]):
            raise self._fail("invalid_token", "invalid token")
        return parts[1]

    async def _absent_reason(self, tenant_id: str, user_id: str) -> str:
        """unknown_user vs tenant_mismatch (the user id exists, but under another tenant)."""
        try:
            finder = getattr(self.directory, "find_user_tenants", None)
            if finder is not None:
                tenants = await finder(user_id)
            else:
                tenants = [u.tenant_id for u in await self.directory.list_users() if u.user_id == user_id]
        except Exception:  # noqa: BLE001  (labelling only; the request is rejected either way)
            log.debug("could not classify absent user", exc_info=True)
            return "unknown_user"
        return "tenant_mismatch" if any(t != tenant_id for t in tenants) else "unknown_user"

    # ------------------------------------------------------------------ protocol
    async def authenticate(self, authorization_header: str | None) -> Principal:
        token = self._bearer_token(authorization_header)
        try:
            claims = self.tokens.verify(token)
        except AuthError as e:
            reason = e.reason if e.reason in {"expired", "invalid_token"} else "invalid_token"
            raise self._fail(reason, "token expired" if reason == "expired" else "invalid token") from None
        except Exception:  # noqa: BLE001  (a buggy verifier must fail closed)
            raise self._fail("invalid_token", "invalid token") from None

        user = await self.directory.get_user(claims.tid, claims.sub)
        if user is None:
            reason = await self._absent_reason(claims.tid, claims.sub)
            raise self._fail(reason, "unknown user" if reason == "unknown_user" else "tenant mismatch")
        if (
            user.tenant_id != claims.tid or user.user_id != claims.sub
        ):  # defense in depth vs a buggy directory
            raise self._fail("tenant_mismatch", "tenant mismatch")
        if not user.active:
            raise self._fail("inactive_user", "inactive user")
        return _principal_from_user(user)

    async def principal_for(self, tenant_id: str, user_id: str) -> Principal:
        """Principal from the directory without a token (CLI / seceval). Inactive → Principal(active=False)."""
        user = await self.directory.get_user(tenant_id, user_id)
        if user is None or user.tenant_id != tenant_id or user.user_id != user_id:
            raise AuthError("unknown user", reason="unknown_user")
        return _principal_from_user(user)
