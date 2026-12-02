"""Interfaces. Real implementations live in their packages; fakes live in warden.testing.fakes.

The module map (who implements what) is in CONTRACTS.md §1.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import numpy as np

from warden.core.models import (
    AccessDecision,
    Acl,
    AclChange,
    AclUpdate,
    AdminDocumentView,
    AttemptOutcome,
    AuditEvent,
    AuthzFilter,
    CachedAnswer,
    ChainVerification,
    Chunk,
    DirectoryUser,
    DocumentRecord,
    DocumentView,
    EmbedKind,
    GenerationResult,
    GuardReport,
    LLMRequest,
    LLMResponse,
    OutboxItem,
    Principal,
    QueryResult,
    RateLimitSnapshot,
    RetrievalResult,
    RetrievedChunk,
    StoredAuditEvent,
    StreamChunk,
    Tenant,
    TokenClaims,
    Visibility,
)


# --------------------------------------------------------------------------- infra
@runtime_checkable
class Clock(Protocol):
    is_virtual: bool

    def now(self) -> float: ...  # monotonic seconds

    def wall(self) -> datetime: ...

    async def sleep(self, seconds: float) -> None: ...


@runtime_checkable
class Embedder(Protocol):
    dim: int

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        """(n, dim) float32, L2-normalized. kind="query" prepends the BGE query prefix; "passage" is raw."""
        ...


# --------------------------------------------------------------------------- identity & authz
@runtime_checkable
class Directory(Protocol):
    """Source of truth for tenants and users. Keyed by (tenant_id, user_id)."""

    async def get_tenant(self, tenant_id: str) -> Tenant | None: ...

    async def list_tenants(self) -> list[Tenant]: ...

    async def get_user(self, tenant_id: str, user_id: str) -> DirectoryUser | None:
        """None if absent OR if the stored user's tenant differs from tenant_id."""
        ...

    async def list_users(self, tenant_id: str | None = None) -> list[DirectoryUser]: ...

    async def upsert_user(self, user: DirectoryUser) -> int:
        """Insert/replace; bumps and returns directory_version."""
        ...

    async def set_active(self, tenant_id: str, user_id: str, active: bool) -> int: ...

    async def version(self) -> int: ...

    async def seed(self, tenants: Sequence[Tenant], users: Sequence[DirectoryUser]) -> int:
        """Idempotent load from the corpus spec; returns directory_version."""
        ...


@runtime_checkable
class TokenService(Protocol):
    def issue(self, user: DirectoryUser) -> str:
        """HS256 JWT with ONLY sub, tid, iat, exp, iss, aud, jti (no roles/groups/clearance)."""
        ...

    def verify(self, token: str) -> TokenClaims:
        """Raises AuthError(reason=expired|invalid_token). Requires all 7 claims; algorithms=["HS256"] only."""
        ...


@runtime_checkable
class Authenticator(Protocol):
    async def authenticate(self, authorization_header: str | None) -> Principal:
        """'Bearer <jwt>' → verified claims → directory lookup (tid, sub) → Principal.
        Raises AuthError(missing_token|invalid_token|expired|unknown_user|inactive_user|tenant_mismatch)."""
        ...

    async def principal_for(self, tenant_id: str, user_id: str) -> Principal:
        """Build a principal from the directory without a token (CLI / seceval). Raises AuthError(unknown_user).
        An inactive user yields Principal(active=False) (it can read nothing)."""
        ...


@runtime_checkable
class PolicyEngine(Protocol):
    version: str

    def evaluate(self, principal: Principal, acl: Acl) -> AccessDecision:
        """Must delegate to warden.core.policy.evaluate."""
        ...

    def compile(self, principal: Principal) -> AuthzFilter:
        """Qdrant filter equivalent to evaluate(). Raises SecurityInvariantViolation(kind='filter_missing')
        for an inactive principal (callers must not search on behalf of inactive users)."""
        ...


@runtime_checkable
class VisibilityResolver(Protocol):
    async def resolve(self, principal: Principal) -> Visibility:
        """Snapshot: epoch + directory_version + {doc_id: acl_version} readable + HMAC fingerprint.
        Memoized per (tenant, epoch, directory_version, principal.attrs_key())."""
        ...


# --------------------------------------------------------------------------- registry & index
@runtime_checkable
class Registry(Protocol):
    """Authoritative document metadata + ACLs (SQLite). PK = (tenant_id, doc_id)."""

    async def init(self) -> None: ...

    async def upsert_documents(self, records: Sequence[DocumentRecord], actor: str) -> int:
        """ONE transaction: upsert rows (acl_version bumps when the ACL changed), ACL history rows,
        and acl_epoch += 1 for every affected tenant. Returns the number of rows written."""
        ...

    async def get(self, tenant_id: str, doc_id: str) -> DocumentRecord | None: ...

    async def get_many(self, tenant_id: str, doc_ids: Sequence[str]) -> dict[str, DocumentRecord]: ...

    async def list_docs(self, tenant_id: str, include_deleted: bool = False) -> list[DocumentRecord]: ...

    async def list_acls(self, tenant_id: str) -> list[tuple[str, Acl, int]]:
        """(doc_id, acl, acl_version) for every NON-deleted doc of the tenant."""
        ...

    async def acl_epoch(self, tenant_id: str) -> int: ...

    async def update_acl(
        self, tenant_id: str, doc_id: str, new_acl: Acl, expected_version: int, actor: str
    ) -> DocumentRecord:
        """ONE transaction: check version (else raise RegistryError('version_conflict')), update, history row,
        acl_epoch += 1, outbox row (op=set_acl). Raises NotFound if missing/deleted/other tenant."""
        ...

    async def mark_deleted(self, tenant_id: str, doc_id: str, actor: str) -> DocumentRecord:
        """ONE transaction: deleted=1, history row (new_acl=None), acl_epoch += 1, outbox row (op=delete_doc)."""
        ...

    async def acl_history(self, tenant_id: str, doc_id: str) -> list[AclChange]: ...

    async def pending_outbox(self, limit: int = 100) -> list[OutboxItem]: ...

    async def complete_outbox(self, outbox_id: int) -> None: ...

    async def fail_outbox(self, outbox_id: int, error: str) -> None: ...

    async def canary_owner(self, canary: str) -> tuple[str, str] | None:
        """(tenant_id, doc_id) that contains this canary, or None. Used by seceval/reporting only."""
        ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class VectorIndex(Protocol):
    """Qdrant pooled + siloed collections. The collection is chosen from the tenant's tenancy (never input)."""

    async def ensure_collections(self, tenants: Sequence[Tenant]) -> None: ...

    async def upsert_chunks(self, tenant_id: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int: ...

    async def search(self, vector: np.ndarray, authz: AuthzFilter, k: int) -> list[RetrievedChunk]:
        """The ONLY search method. Collection = tenancy of authz.tenant_id; query_filter = authz.qdrant_filter."""
        ...

    async def set_acl_payload(self, tenant_id: str, doc_id: str, acl: Acl, acl_version: int) -> int: ...

    async def delete_doc(self, tenant_id: str, doc_id: str) -> int: ...

    async def doc_acl_versions(self, tenant_id: str) -> dict[str, set[int]]:
        """doc_id -> set of acl_version values found in payloads (for reconcile / drift detection)."""
        ...

    def collection_for(self, tenant_id: str) -> str: ...

    async def count(self, tenant_id: str | None = None) -> int: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class SecureRetriever(Protocol):
    async def retrieve(self, principal: Principal, query: str, k: int) -> RetrievalResult:
        """embed → policy.compile → index.search(k + overfetch) → recheck EVERY hit against the registry
        (missing/deleted/tenant-mismatch/ACL-denied → drop) → trim to k → re-rank 1..k."""
        ...


@runtime_checkable
class OutboxProcessor(Protocol):
    async def run_once(self, limit: int = 100) -> int:
        """Apply pending outbox items to the index (set_acl_payload / delete_doc). Returns # completed."""
        ...

    async def reconcile(self, tenant_id: str) -> dict[str, Any]:
        """Compare index payload acl_versions with the registry; re-sync drifted docs. Returns a report."""
        ...


# --------------------------------------------------------------------------- LLM & generation
@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, req: LLMRequest) -> LLMResponse: ...

    def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Async generator: yields StreamChunk(delta=...)*, then exactly one StreamChunk(final=LLMResponse)."""
        ...

    async def aclose(self) -> None: ...


@runtime_checkable
class LLMMetricsSink(Protocol):
    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None: ...

    def record_wait(self, model: str, seconds: float) -> None: ...

    def record_failover(self, from_model: str, to_model: str) -> None: ...

    def set_quota(self, snap: RateLimitSnapshot) -> None: ...

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None: ...


@runtime_checkable
class OutputGuard(Protocol):
    def check(self, answer: str, query: str, context: Sequence[RetrievedChunk]) -> GuardReport:
        """Block iff the answer contains a canary-shaped token that is NOT in the context text AND NOT in the
        user's query. Also report citation numbers outside 1..len(context)."""
        ...


@runtime_checkable
class Generator(Protocol):
    async def generate(self, query: str, hits: Sequence[RetrievedChunk]) -> GenerationResult:
        """Prompt (authorized chunks only, no principal attributes) → LLM → parse citations → refusal mapping
        → OutputGuard. Blocked or refused → answer == REFUSAL_TEXT, refused=True, citations=[].
        Empty `hits` → refusal WITHOUT calling the LLM."""
        ...


# --------------------------------------------------------------------------- audit & cache
@runtime_checkable
class AuditLog(Protocol):
    async def init(self) -> None: ...

    async def append(self, event: AuditEvent) -> StoredAuditEvent:
        """Append to the event's tenant chain (BEGIN IMMEDIATE). Raises AuditError on any failure."""
        ...

    async def query(
        self,
        tenant_id: str,
        *,
        event_type: str | None = None,
        actor: str | None = None,
        doc_id: str | None = None,
        after_tseq: int = 0,
        limit: int = 100,
    ) -> list[StoredAuditEvent]: ...

    async def verify(self, tenant_id: str) -> ChainVerification: ...

    async def checkpoint(self) -> dict[str, Any]:
        """Write HMAC-signed chain heads for all tenants to the checkpoint file; return them."""
        ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class AnswerCache(Protocol):
    async def get(self, key: str) -> CachedAnswer | None: ...

    async def put(self, key: str, entry: CachedAnswer, ttl_s: int) -> None: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


# --------------------------------------------------------------------------- services
@runtime_checkable
class QueryService(Protocol):
    async def run(self, principal: Principal, query: str, request_id: str) -> QueryResult: ...

    async def health(self) -> dict[str, Any]: ...


@runtime_checkable
class AdminService(Protocol):
    async def readable_documents(self, principal: Principal) -> list[DocumentView]: ...

    async def list_documents(self, actor: Principal) -> list[AdminDocumentView]:
        """Tenant admin only (else Forbidden)."""
        ...

    async def set_acl(
        self, actor: Principal, doc_id: str, update: AclUpdate, request_id: str
    ) -> AdminDocumentView:
        """Admin only (403); doc must exist in the actor's tenant (404); version check (409);
        anti self-grant: if the change would let the ACTOR read a doc they couldn't before → Forbidden +
        security_alert. Users in allow/deny lists must exist in the actor's tenant (422)."""
        ...

    async def delete_document(self, actor: Principal, doc_id: str, request_id: str) -> None: ...

    async def audit_events(
        self, actor: Principal, *, event_type: str | None, after_tseq: int, limit: int, request_id: str
    ) -> list[StoredAuditEvent]:
        """Admin/auditor only; own tenant only; writes an audit_read event."""
        ...

    async def audit_verify(self, actor: Principal, request_id: str) -> ChainVerification: ...


# --------------------------------------------------------------------------- metrics
@runtime_checkable
class AppMetrics(LLMMetricsSink, Protocol):
    """Label allowlist: route, status, outcome, result, stage, kind, reason, model, from_model, to_model.
    NEVER tenant/user/doc/query/request ids as labels."""

    def record_http(self, route: str, status: int) -> None: ...

    def record_query(self, outcome: str) -> None: ...  # answered | refused | error

    def record_cache(self, result: str) -> None: ...  # hit | miss | disabled | error | revalidation_failed

    def observe_stage(
        self, stage: str, seconds: float
    ) -> None: ...  # auth|visibility|cache|retrieve|generate|audit|total

    def record_recheck_dropped(self, n: int) -> None: ...

    def record_guard_block(self) -> None: ...

    def record_security_alert(self, kind: str) -> None: ...

    def record_auth_failure(self, reason: str) -> None: ...

    def observe_audit_append(self, seconds: float) -> None: ...

    def record_audit_failure(self) -> None: ...

    def record_tokens(self, model: str, prompt: int, reasoning: int, output: int) -> None: ...

    def set_outbox_pending(self, n: int) -> None: ...

    def set_acl_drift(self, n: int) -> None: ...

    def render(self) -> tuple[bytes, str]:
        """(body, content_type) for GET /metrics."""
        ...
