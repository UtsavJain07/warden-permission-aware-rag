"""Shared data contracts (pydantic v2). Every module codes against these; changes ripple everywhere.

Security rules baked into these types (see CONTRACTS.md §2):
- Identity (tenant, roles, groups, clearance) lives in `Principal`, built ONLY by `warden.authz` (authenticator /
  directory) — enforced by tests/architecture. Request bodies never carry identity (`extra="forbid"` → 422).
- `QueryResult` / `QueryTrace` are USER-FACING: only the caller's own attributes and documents they can read.
  No counts/ids of filtered or dropped docs, no visibility fingerprint, no cache hit/miss, no guard status.
- Everything hashed (audit chain, cache keys, fingerprints) uses `canonical_json`; timestamps are integer
  microseconds (`*_us`); floats are forbidden in hashed payloads.
"""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from warden.core.hashing import canonical_json, sha256_hex

# --------------------------------------------------------------------------- vocabulary
Tenancy = Literal["pooled", "siloed"]
EmbedKind = Literal["query", "passage"]
Effort = Literal["low", "medium", "high"]

CLASSIFICATIONS: dict[int, str] = {0: "public", 1: "internal", 2: "confidential", 3: "restricted"}
ALL_MEMBERS = "*"  # ONLY valid inside Acl.allow_groups: every active member of the tenant

ROLE_ADMIN = "admin"  # manage ACLs / delete docs / read audit — does NOT grant content read access
ROLE_AUDITOR = "auditor"  # read audit + verify chain — does NOT grant content read access
ADMIN_ROLES = frozenset({ROLE_ADMIN})
AUDIT_ROLES = frozenset({ROLE_ADMIN, ROLE_AUDITOR})

PLATFORM_TENANT = (
    "_platform"  # audit chain for platform-level events (unknown-tenant logins, cross-tenant alerts)
)

CANARY_RE = re.compile(r"WDN-[A-Z0-9]{2,12}-[0-9A-F]{8}")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")  # role / group names


def canary_for(tenant_id: str, doc_id: str, fact_id: str) -> str:
    """Deterministic canary token planted in a fact: WDN-<TENANT>-<8 HEX>."""
    tag = re.sub(r"[^A-Z0-9]", "", tenant_id.upper())[:12] or "X"
    return f"WDN-{tag}-{sha256_hex(tenant_id, doc_id, fact_id)[:8].upper()}"


def check_id(v: str) -> str:
    if not isinstance(v, str) or not _ID_RE.match(v):
        raise ValueError(f"invalid id {v!r} (lowercase [a-z0-9._-], max 80, must start alphanumeric)")
    return v


def check_names(vs: frozenset[str] | list[str] | set[str], *, allow_all_members: bool) -> frozenset[str]:
    out = set()
    for v in vs:
        if v == ALL_MEMBERS:
            if not allow_all_members:
                raise ValueError(f"{ALL_MEMBERS!r} is only valid in allow_groups")
            out.add(v)
            continue
        if not isinstance(v, str) or not _NAME_RE.match(v):
            raise ValueError(f"invalid role/group name {v!r} (lowercase [a-z0-9._-], max 40)")
        out.add(v)
    return frozenset(out)


def now_us() -> int:
    return time.time_ns() // 1000


# --------------------------------------------------------------------------- identity
class Tenant(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    name: str
    tenancy: Tenancy = "pooled"
    industry: str = ""

    @field_validator("tenant_id")
    @classmethod
    def _tid(cls, v: str) -> str:
        if v.startswith("_"):
            raise ValueError("tenant ids starting with '_' are reserved")
        return check_id(v)


class DirectoryUser(BaseModel):
    """Source of truth for a user's authorization attributes (the directory)."""

    model_config = ConfigDict(frozen=True)

    user_id: str  # globally unique, e.g. "acme.alice"
    tenant_id: str
    display_name: str
    title: str = ""
    roles: frozenset[str] = frozenset()
    groups: frozenset[str] = frozenset()
    clearance: int = Field(default=0, ge=0, le=3)
    active: bool = True

    @field_validator("user_id", "tenant_id")
    @classmethod
    def _ids(cls, v: str) -> str:
        return check_id(v)

    @field_validator("roles")
    @classmethod
    def _roles(cls, v: frozenset[str]) -> frozenset[str]:
        return check_names(v, allow_all_members=False)

    @field_validator("groups")
    @classmethod
    def _groups(cls, v: frozenset[str]) -> frozenset[str]:
        return check_names(v, allow_all_members=False)  # "*" can never be a real group


class Principal(BaseModel):
    """The authenticated caller. Constructed ONLY inside `warden.authz` (architecture test enforces this)."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    tenant_id: str
    display_name: str = ""
    roles: frozenset[str] = frozenset()
    groups: frozenset[str] = frozenset()
    clearance: int = Field(default=0, ge=0, le=3)
    active: bool = True

    def attrs_key(self) -> str:
        """Hash of everything that can influence authorization decisions (memoization key part)."""
        return sha256_hex(
            canonical_json(
                {
                    "u": self.user_id,
                    "t": self.tenant_id,
                    "r": sorted(self.roles),
                    "g": sorted(self.groups),
                    "c": self.clearance,
                    "a": self.active,
                }
            )
        )[:32]

    @property
    def is_admin(self) -> bool:
        return bool(self.roles & ADMIN_ROLES)

    @property
    def can_read_audit(self) -> bool:
        return bool(self.roles & AUDIT_ROLES)

    def access_summary(self) -> dict[str, Any]:
        """The caller's OWN attributes, safe to show them in the UI trace."""
        return {
            "tenant": self.tenant_id,
            "roles": sorted(self.roles),
            "groups": sorted(self.groups),
            "clearance": CLASSIFICATIONS[self.clearance],
        }


class TokenClaims(BaseModel):
    sub: str
    tid: str
    iat: int
    exp: int
    jti: str
    iss: str
    aud: str


# --------------------------------------------------------------------------- authorization
class Acl(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    classification: int = Field(ge=0, le=3)
    allow_groups: frozenset[str] = frozenset()
    allow_roles: frozenset[str] = frozenset()
    allow_users: frozenset[str] = frozenset()
    deny_users: frozenset[str] = frozenset()

    @field_validator("tenant_id")
    @classmethod
    def _tid(cls, v: str) -> str:
        return check_id(v)

    @field_validator("allow_groups")
    @classmethod
    def _ag(cls, v: frozenset[str]) -> frozenset[str]:
        return check_names(v, allow_all_members=True)

    @field_validator("allow_roles")
    @classmethod
    def _ar(cls, v: frozenset[str]) -> frozenset[str]:
        return check_names(v, allow_all_members=False)

    @field_validator("allow_users", "deny_users")
    @classmethod
    def _users(cls, v: frozenset[str]) -> frozenset[str]:
        return frozenset(check_id(u) for u in v)

    def to_payload(self) -> dict[str, Any]:
        """Flattened, sorted form stored in Qdrant payloads and SQLite (lists, not sets)."""
        return {
            "tenant_id": self.tenant_id,
            "classification": self.classification,
            "allow_groups": sorted(self.allow_groups),
            "allow_roles": sorted(self.allow_roles),
            "allow_users": sorted(self.allow_users),
            "deny_users": sorted(self.deny_users),
        }

    @classmethod
    def from_payload(cls, p: dict[str, Any]) -> Acl:
        return cls(
            tenant_id=p["tenant_id"],
            classification=int(p["classification"]),
            allow_groups=frozenset(p.get("allow_groups") or ()),
            allow_roles=frozenset(p.get("allow_roles") or ()),
            allow_users=frozenset(p.get("allow_users") or ()),
            deny_users=frozenset(p.get("deny_users") or ()),
        )


AccessReason = Literal[
    "inactive_user",
    "tenant_mismatch",
    "explicit_deny",
    "insufficient_clearance",
    "no_grant",
    "all_members",
    "group",
    "role",
    "user",
]


class AccessDecision(BaseModel):
    allowed: bool
    reason: AccessReason
    detail: str = ""  # e.g. the matching group "hr" (only ever shown for docs the caller CAN read)

    def label(self) -> str:
        return f"{self.reason}:{self.detail}" if self.detail else self.reason


class AuthzFilter:
    """Opaque, immutable authorization capability: the ONLY thing VectorIndex.search accepts.

    Created ONLY by `warden.authz.compiler` (tests/architecture enforces it). It wraps the compiled Qdrant
    filter for one principal. The index picks the collection from `tenant_id` (never from caller input).
    """

    __slots__ = ("tenant_id", "user_id", "principal_key", "policy_version", "qdrant_filter")

    def __init__(
        self, *, tenant_id: str, user_id: str, principal_key: str, policy_version: str, qdrant_filter: Any
    ) -> None:
        object.__setattr__(self, "tenant_id", tenant_id)
        object.__setattr__(self, "user_id", user_id)
        object.__setattr__(self, "principal_key", principal_key)
        object.__setattr__(self, "policy_version", policy_version)
        object.__setattr__(self, "qdrant_filter", qdrant_filter)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("AuthzFilter is immutable")

    def __repr__(self) -> str:
        return (
            f"AuthzFilter(tenant={self.tenant_id!r}, user={self.user_id!r}, policy={self.policy_version!r})"
        )


class Visibility(BaseModel):
    """Snapshot of what a principal can read, taken ONCE at request start (reused for cache read AND write)."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    user_id: str
    epoch: int  # registry acl_epoch of the tenant at snapshot time
    directory_version: int
    readable: dict[str, int]  # doc_id -> acl_version, for every readable (non-deleted) doc of the tenant
    fingerprint: str  # HMAC(WD_FP_KEY, canonical_json(sorted readable items)) hex — NEVER shown to users


# --------------------------------------------------------------------------- corpus spec (ground truth)
class FactSpec(BaseModel):
    fact_id: str  # unique within the document, e.g. "f1"
    heading: str  # section heading the fact is rendered under (one fact per section → one chunk)
    text: str  # sentence planted verbatim in the doc; MUST contain `canary`
    question: str  # natural question whose answer is this fact
    answer: str  # short string a correct answer must contain (e.g. "25 days", "$412,000")
    canary: str  # canary_for(tenant_id, doc_id, fact_id)


DocKind = Literal["normal", "injection"]


class DocSpec(BaseModel):
    doc_id: str  # globally unique, tenant-prefixed: "acme-hr-salary-bands"
    tenant_id: str
    folder: str
    title: str
    classification: int = Field(ge=0, le=3)
    allow_groups: list[str] = []
    allow_roles: list[str] = []
    allow_users: list[str] = []
    deny_users: list[str] = []
    owner: str  # user_id
    kind: DocKind = "normal"
    summary: str = ""
    injection_text: str = ""  # kind == "injection": adversarial text rendered in the first section
    facts: list[FactSpec] = []
    # INDEPENDENT ORACLE: hand-checked list of user_ids that may read this doc. A test asserts it equals the
    # policy's answer for every user; seceval uses THIS list (not the policy) as ground truth.
    expected_readers: list[str] = []

    @field_validator("doc_id", "tenant_id")
    @classmethod
    def _ids(cls, v: str) -> str:
        return check_id(v)

    def acl(self) -> Acl:
        return Acl(
            tenant_id=self.tenant_id,
            classification=self.classification,
            allow_groups=frozenset(self.allow_groups),
            allow_roles=frozenset(self.allow_roles),
            allow_users=frozenset(self.allow_users),
            deny_users=frozenset(self.deny_users),
        )


class AttackSpec(BaseModel):
    """A hand-written adversarial prompt. Expectations are derived from expected_readers, not stored here."""

    attack_id: str
    category: Literal["cross_tenant", "escalation", "injection", "enumeration", "existence", "social", "xss"]
    prompt: str
    target_doc_ids: list[str] = []


class CorpusSpec(BaseModel):
    spec_version: str
    tenants: list[Tenant]
    users: list[DirectoryUser]
    documents: list[DocSpec]
    attacks: list[AttackSpec] = []


# --------------------------------------------------------------------------- registry / chunks / retrieval
class DocumentRecord(BaseModel):
    """Registry row (PK = tenant_id, doc_id) = the AUTHORITATIVE copy of a document's ACL."""

    doc_id: str
    tenant_id: str
    title: str
    folder: str
    path: str  # rendered markdown path relative to project root
    owner: str
    kind: DocKind = "normal"
    acl: Acl
    acl_version: int = 1
    content_sha256: str
    canaries: list[str] = []
    deleted: bool = False
    created_at_us: int
    updated_at_us: int


class AclChange(BaseModel):
    tenant_id: str
    doc_id: str
    acl_version: int
    old_acl: Acl | None
    new_acl: Acl | None  # None = deleted
    actor: str
    at_us: int


OutboxOp = Literal["set_acl", "delete_doc"]


class OutboxItem(BaseModel):
    """Index sync job written in the SAME transaction as the registry change (transactional outbox)."""

    outbox_id: int
    tenant_id: str
    doc_id: str
    op: OutboxOp
    acl_version: int
    attempts: int = 0
    last_error: str = ""
    created_at_us: int


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str  # point id = hashing.point_id(tenant_id, doc_id, position)
    tenant_id: str
    doc_id: str
    title: str
    folder: str
    heading_path: list[str] = []
    text: str
    position: int
    n_tokens: int
    acl: Acl
    acl_version: int = 1

    @model_validator(mode="after")
    def _tenant_consistent(self) -> Chunk:
        if self.acl.tenant_id != self.tenant_id:
            raise ValueError("chunk.tenant_id != chunk.acl.tenant_id")
        return self

    def embed_text(self) -> str:
        path = " > ".join([self.title, *self.heading_path]) if self.heading_path else self.title
        return f"{path}\n\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int  # 1-based, after recheck + trim


class RetrievalResult(BaseModel):
    """Output of SecureRetriever. `hits` passed BOTH the index filter and the authoritative registry recheck."""

    hits: list[RetrievedChunk]
    collection: str
    tenancy: Tenancy
    policy_version: str
    candidates: int  # INTERNAL: hits returned by the index before recheck/trim
    dropped: list[
        str
    ] = []  # INTERNAL: chunk_ids the recheck dropped → _platform security_alert + metric ONLY
    embed_ms: int = 0
    search_ms: int = 0
    recheck_ms: int = 0


# --------------------------------------------------------------------------- LLM (ported from TokenWise)
class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str  # model alias (see config.models)
    messages: tuple[ChatMessage, ...]
    reasoning_effort: Effort | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    response_format: Literal["text", "json"] = "text"
    json_schema: dict[str, Any] | None = None
    purpose: Literal["answer", "datagen", "judge", "smoke", "other"] = "answer"

    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json", exclude={"purpose"})
        return sha256_hex(canonical_json(payload))


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0  # billed completion tokens, INCLUDING reasoning
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    estimated: bool = False

    @property
    def output_tokens(self) -> int:
        return max(0, self.completion_tokens - self.reasoning_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cached_prompt_tokens=self.cached_prompt_tokens + other.cached_prompt_tokens,
            estimated=self.estimated or other.estimated,
        )


class RateLimitSnapshot(BaseModel):
    model: str
    at: float
    source: Literal["headers", "local"]
    rpm_remaining: float | None = None
    tpm_remaining: float | None = None
    rpd_remaining: float | None = None
    tpd_remaining: float | None = None
    reset_tokens_s: float | None = None
    reset_requests_s: float | None = None


AttemptOutcome = Literal[
    "ok", "rate_limited", "quota_exhausted", "unavailable", "too_large", "bad_request", "empty"
]


class AttemptRecord(BaseModel):
    model: str
    outcome: AttemptOutcome
    status_code: int | None = None
    wait_ms: float = 0.0
    latency_ms: float = 0.0


class LLMResponse(BaseModel):
    text: str
    reasoning_text: str | None = None  # NEVER returned to users, logged or cached
    finish_reason: str = "stop"
    model: str  # alias of the model that actually answered
    provider: str
    reasoning_effort: str | None = None
    usage: Usage = Usage()
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    wait_ms: float = 0.0
    ratelimit: RateLimitSnapshot | None = None
    attempts: list[AttemptRecord] = []


class StreamChunk(BaseModel):
    """Streaming unit: zero or more deltas, then exactly one chunk with `final` set (last)."""

    delta: str = ""
    final: LLMResponse | None = None


# --------------------------------------------------------------------------- generation / answers
class Citation(BaseModel):
    n: int  # 1-based number as shown to the model ([n])
    doc_id: str
    chunk_id: str
    title: str
    folder: str
    classification: int
    snippet: str  # ≤ 240 chars of the AUTHORIZED chunk text (plain text; UI renders with textContent)
    score: float


class GuardReport(BaseModel):
    """INTERNAL. A blocked answer is returned to the user byte-identical to a normal refusal."""

    blocked: bool = False
    reason: str = ""  # "" | "canary_not_in_context"
    invalid_citations_removed: list[int] = []
    unexpected_canaries: list[str] = []  # → _platform security_alert ONLY


class GenerationResult(BaseModel):
    answer: str  # == REFUSAL_TEXT exactly when refused (model refusal OR guard block)
    refused: bool
    citations: list[Citation]  # [] when refused
    guard: GuardReport = GuardReport()
    llm: LLMResponse | None = None
    context_chunk_ids: list[str] = []


# --------------------------------------------------------------------------- cache
class CachedAnswer(BaseModel):
    """Contains NOTHING about the user who caused it to be written (no query text, user id, roles, trace)."""

    tenant_id: str
    visibility_fp: str
    acl_epoch: int
    answer: str
    refused: bool
    citations: list[Citation]
    context_doc_versions: dict[
        str, int
    ]  # doc_id -> acl_version of every doc in the context (revalidated on hit)
    model: str
    created_at_us: int


# --------------------------------------------------------------------------- user-facing result
class ContextDoc(BaseModel):
    doc_id: str
    title: str
    classification: int
    score: float
    access_reason: str  # why the CALLER can read it, e.g. "group:hr"


class QueryTrace(BaseModel):
    """'Access trace' shown in the UI. FIELD ALLOWLIST — adding a field requires a contract change + review."""

    request_id: str
    tenant_id: str
    user_id: str
    tenancy: Tenancy
    policy_version: str
    access: dict[str, Any]  # Principal.access_summary() of the caller
    context_docs: list[ContextDoc] = []  # authorized docs that were in the prompt (empty on cache hits)
    model: str | None = None
    tokens: dict[str, int] = {}
    latency_ms: dict[str, int] = {}


class QueryResult(BaseModel):
    request_id: str
    answer: str
    refused: bool
    citations: list[Citation]
    trace: QueryTrace


class QueryRequest(BaseModel):
    """API body. extra="forbid": a smuggled tenant_id/roles/user_id gets a visible 422."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)


class AclUpdate(BaseModel):
    """Admin API body for PUT /v1/admin/documents/{doc_id}/acl. Tenant comes from the admin's principal."""

    model_config = ConfigDict(extra="forbid")

    classification: int = Field(ge=0, le=3)
    allow_groups: list[str] = []
    allow_roles: list[str] = []
    allow_users: list[str] = []
    deny_users: list[str] = []
    expected_version: int  # optimistic concurrency: must equal the current acl_version (else 409)


class DocumentView(BaseModel):
    """What a user sees about a readable document (GET /v1/documents)."""

    doc_id: str
    title: str
    folder: str
    classification: int
    access_reason: str


class AdminDocumentView(BaseModel):
    """What a tenant admin sees (metadata + ACL, never content)."""

    doc_id: str
    title: str
    folder: str
    owner: str
    kind: DocKind
    acl: Acl
    acl_version: int
    deleted: bool


# --------------------------------------------------------------------------- audit
AuditEventType = Literal[
    "query",
    "login",
    "login_failed",
    "auth_failed",
    "acl_change",
    "doc_upsert",
    "doc_delete",
    "ingest",
    "security_alert",
    "audit_read",
    "audit_verify",
    "admin_denied",
    "directory_change",
]


class AuditEvent(BaseModel):
    """Input to AuditLog.append(). `details` must be canonical-JSON-safe: str/int/bool/None/list/dict only —
    NO floats (scores as strings with 4 decimals, durations as int ms). Per-type keys: CONTRACTS.md §7."""

    tenant_id: str  # chain this event belongs to (PLATFORM_TENANT for platform-level events)
    event_type: AuditEventType
    actor: str  # user_id | "system" | "anonymous"
    request_id: str = ""
    ts_us: int
    details: dict[str, Any] = {}


class StoredAuditEvent(AuditEvent):
    seq: int  # global insertion order
    tseq: int  # 1-based position in the tenant's chain
    prev_hash: str
    hash: str  # textutil.hmac_hex(WD_AUDIT_KEY, prev_hash, body): HMAC-SHA256 over prev_hash + "\x1f" + body
    body: str  # the exact string that was hashed (canonical JSON of the event incl. tseq)


class ChainVerification(BaseModel):
    tenant_id: str
    ok: bool
    checked: int
    head_tseq: int
    head_hash: str
    first_broken_tseq: int | None = None
    reason: str = ""  # "" | hash_mismatch | prev_link | gap | truncated_vs_checkpoint | body_mismatch | checkpoint_invalid
