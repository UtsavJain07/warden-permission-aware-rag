"""In-memory fakes for every protocol (frozen). Used by unit tests and by seceval's fast matrix.

Key property: InMemoryVectorIndex INTERPRETS the compiled Qdrant `Filter` (it does not call the policy), so unit
tests exercise the real filter logic. `reference_compile` is the reference filter compiler (proven ≡ policy in
tests/contracts); the production compiler lives in warden.authz.compiler and is proven ≡ real Qdrant by tests/authz/test_qdrant_equivalence.py.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

import numpy as np
from qdrant_client import models as qm

from warden.core import policy as core_policy
from warden.core.errors import AuditError, AuthError, NotFound, RegistryError, SecurityInvariantViolation
from warden.core.hashing import GENESIS_HASH, canonical_json, sha256_hex
from warden.core.models import (
    ALL_MEMBERS,
    AccessDecision,
    Acl,
    AclChange,
    AuditEvent,
    AuthzFilter,
    CachedAnswer,
    ChainVerification,
    Chunk,
    DirectoryUser,
    DocumentRecord,
    GenerationResult,
    LLMRequest,
    LLMResponse,
    OutboxItem,
    Principal,
    RetrievalResult,
    RetrievedChunk,
    StoredAuditEvent,
    StreamChunk,
    Tenant,
    TokenClaims,
    Usage,
    Visibility,
    now_us,
)
from warden.core.qdrant_schema import payload_for
from warden.core.textutil import REFUSAL_TEXT, hmac_hex

FAKE_FP_KEY = "fake-fingerprint-key-for-tests-only-000000"


# --------------------------------------------------------------------------- embedder
class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder: texts sharing words get high cosine similarity."""

    _TOK = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in self._TOK.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 + (h >> 64) % 3 * 0.1
        n = float(np.linalg.norm(v))
        if n == 0:
            v[0] = 1.0
            n = 1.0
        return v / n

    async def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        self.calls += 1
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)


# --------------------------------------------------------------------------- qdrant filter interpreter
def _field_values(payload: dict[str, Any], key: str) -> list[Any] | None:
    if key not in payload:
        return None
    v = payload[key]
    return list(v) if isinstance(v, (list, tuple, set, frozenset)) else [v]


def _cond_matches(cond: Any, payload: dict[str, Any]) -> bool:
    if isinstance(cond, qm.Filter):
        return filter_matches(cond, payload)
    if isinstance(cond, qm.FieldCondition):
        vals = _field_values(payload, cond.key)
        if vals is None:
            return False  # missing field never matches (fail closed)
        if cond.match is not None:
            m = cond.match
            if isinstance(m, qm.MatchValue):
                return any(v == m.value for v in vals)
            if isinstance(m, qm.MatchAny):
                return any(v in set(m.any) for v in vals)
            if isinstance(m, qm.MatchExcept):
                return any(v not in set(m.except_) for v in vals)
            raise NotImplementedError(f"match type {type(m).__name__}")
        if cond.range is not None:
            r = cond.range
            nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            return any(
                (r.lt is None or v < r.lt)
                and (r.lte is None or v <= r.lte)
                and (r.gt is None or v > r.gt)
                and (r.gte is None or v >= r.gte)
                for v in nums
            )
        raise NotImplementedError("FieldCondition without match/range")
    raise NotImplementedError(f"condition type {type(cond).__name__}")


def filter_matches(flt: qm.Filter | None, payload: dict[str, Any]) -> bool:
    """Qdrant semantics: all `must`, none of `must_not`, and ≥1 of `should` if `should` is non-empty."""
    if flt is None:
        return True
    must = flt.must if isinstance(flt.must, list) else ([flt.must] if flt.must else [])
    should = flt.should if isinstance(flt.should, list) else ([flt.should] if flt.should else [])
    must_not = flt.must_not if isinstance(flt.must_not, list) else ([flt.must_not] if flt.must_not else [])
    if not all(_cond_matches(c, payload) for c in must):
        return False
    if any(_cond_matches(c, payload) for c in must_not):
        return False
    return not should or any(_cond_matches(c, payload) for c in should)


def reference_compile(principal: Principal, policy_version: str = core_policy.POLICY_VERSION) -> AuthzFilter:
    """Reference compiler (spike-verified ≡ policy on real Qdrant, 300 random principals, 0 mismatches)."""
    if not principal.active:
        raise SecurityInvariantViolation("inactive principal", kind="filter_missing")
    should: list[Any] = [
        qm.FieldCondition(
            key="allow_groups", match=qm.MatchAny(any=sorted(set(principal.groups) | {ALL_MEMBERS}))
        )
    ]
    if principal.roles:
        should.append(qm.FieldCondition(key="allow_roles", match=qm.MatchAny(any=sorted(principal.roles))))
    should.append(qm.FieldCondition(key="allow_users", match=qm.MatchAny(any=[principal.user_id])))
    flt = qm.Filter(
        must=[
            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=principal.tenant_id)),
            qm.FieldCondition(key="classification", range=qm.Range(lte=principal.clearance)),
            qm.Filter(should=should),
        ],
        must_not=[qm.FieldCondition(key="deny_users", match=qm.MatchAny(any=[principal.user_id]))],
    )
    return AuthzFilter(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        principal_key=principal.attrs_key(),
        policy_version=policy_version,
        qdrant_filter=flt,
    )


class FakePolicyEngine:
    version = core_policy.POLICY_VERSION

    def evaluate(self, principal: Principal, acl: Acl) -> AccessDecision:
        return core_policy.evaluate(principal, acl)

    def compile(self, principal: Principal) -> AuthzFilter:
        return reference_compile(principal, self.version)


# --------------------------------------------------------------------------- index
class InMemoryVectorIndex:
    def __init__(
        self,
        tenants: Sequence[Tenant] = (),
        pooled_collection: str = "warden_pooled",
        silo_prefix: str = "warden_silo",
    ):
        self.pooled = pooled_collection
        self.silo_prefix = silo_prefix
        self.tenancy: dict[str, str] = {t.tenant_id: t.tenancy for t in tenants}
        self.points: dict[
            str, dict[str, tuple[np.ndarray, dict[str, Any]]]
        ] = {}  # collection -> id -> (vec, payload)
        self.searches: list[AuthzFilter] = []

    def collection_for(self, tenant_id: str) -> str:
        if tenant_id not in self.tenancy:
            raise NotFound("unknown tenant")
        return f"{self.silo_prefix}_{tenant_id}" if self.tenancy[tenant_id] == "siloed" else self.pooled

    async def ensure_collections(self, tenants: Sequence[Tenant]) -> None:
        for t in tenants:
            self.tenancy[t.tenant_id] = t.tenancy
            self.points.setdefault(self.collection_for(t.tenant_id), {})

    async def upsert_chunks(self, tenant_id: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        col = self.points.setdefault(self.collection_for(tenant_id), {})
        for ch, v in zip(chunks, vectors, strict=True):
            if ch.tenant_id != tenant_id:
                raise ValueError("chunk tenant mismatch")
            col[ch.chunk_id] = (np.asarray(v, dtype=np.float32), payload_for(ch))
        return len(chunks)

    async def search(self, vector: np.ndarray, authz: AuthzFilter, k: int) -> list[RetrievedChunk]:
        if not isinstance(authz, AuthzFilter):
            raise SecurityInvariantViolation("search without AuthzFilter", kind="filter_missing")
        self.searches.append(authz)
        col = self.points.get(self.collection_for(authz.tenant_id), {})
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        scored = [(float(np.dot(q, v)), p) for v, p in col.values() if filter_matches(authz.qdrant_filter, p)]
        scored.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        from warden.core.qdrant_schema import chunk_from_payload

        return [
            RetrievedChunk(chunk=chunk_from_payload(p), score=s, rank=i + 1)
            for i, (s, p) in enumerate(scored[:k])
        ]

    async def set_acl_payload(self, tenant_id: str, doc_id: str, acl: Acl, acl_version: int) -> int:
        n = 0
        for _v, p in self.points.get(self.collection_for(tenant_id), {}).values():
            if p["tenant_id"] == tenant_id and p["doc_id"] == doc_id:
                p.update(acl.to_payload())
                p["acl_version"] = acl_version
                n += 1
        return n

    async def delete_doc(self, tenant_id: str, doc_id: str) -> int:
        col = self.points.get(self.collection_for(tenant_id), {})
        ids = [i for i, (_v, p) in col.items() if p["tenant_id"] == tenant_id and p["doc_id"] == doc_id]
        for i in ids:
            del col[i]
        return len(ids)

    async def doc_acl_versions(self, tenant_id: str) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for _v, p in self.points.get(self.collection_for(tenant_id), {}).values():
            if p["tenant_id"] == tenant_id:
                out.setdefault(p["doc_id"], set()).add(int(p["acl_version"]))
        return out

    async def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return sum(len(c) for c in self.points.values())
        return sum(
            1
            for _v, p in self.points.get(self.collection_for(tenant_id), {}).values()
            if p["tenant_id"] == tenant_id
        )

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


# --------------------------------------------------------------------------- directory / auth
class InMemoryDirectory:
    def __init__(self) -> None:
        self.tenants: dict[str, Tenant] = {}
        self.users: dict[tuple[str, str], DirectoryUser] = {}
        self._version = 0

    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        return self.tenants.get(tenant_id)

    async def list_tenants(self) -> list[Tenant]:
        return sorted(self.tenants.values(), key=lambda t: t.tenant_id)

    async def get_user(self, tenant_id: str, user_id: str) -> DirectoryUser | None:
        u = self.users.get((tenant_id, user_id))
        return u if u is not None and u.tenant_id == tenant_id else None

    async def list_users(self, tenant_id: str | None = None) -> list[DirectoryUser]:
        us = [u for u in self.users.values() if tenant_id is None or u.tenant_id == tenant_id]
        return sorted(us, key=lambda u: u.user_id)

    async def upsert_user(self, user: DirectoryUser) -> int:
        self.users[(user.tenant_id, user.user_id)] = user
        self._version += 1
        return self._version

    async def set_active(self, tenant_id: str, user_id: str, active: bool) -> int:
        u = self.users.get((tenant_id, user_id))
        if u is None:
            raise NotFound("unknown user")
        self.users[(tenant_id, user_id)] = u.model_copy(update={"active": active})
        self._version += 1
        return self._version

    async def version(self) -> int:
        return self._version

    async def seed(self, tenants: Sequence[Tenant], users: Sequence[DirectoryUser]) -> int:
        for t in tenants:
            self.tenants[t.tenant_id] = t
        for u in users:
            self.users[(u.tenant_id, u.user_id)] = u
        self._version += 1
        return self._version


def principal_from_user(u: DirectoryUser) -> Principal:
    return Principal(
        user_id=u.user_id,
        tenant_id=u.tenant_id,
        display_name=u.display_name,
        roles=u.roles,
        groups=u.groups,
        clearance=u.clearance,
        active=u.active,
    )


class FakeAuthenticator:
    """Accepts 'Bearer fake:<tenant_id>:<user_id>' and resolves the principal from the directory."""

    def __init__(self, directory: InMemoryDirectory):
        self.directory = directory

    async def authenticate(self, authorization_header: str | None) -> Principal:
        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise AuthError("missing token", reason="missing_token")
        tok = authorization_header.removeprefix("Bearer ").strip()
        parts = tok.split(":")
        if len(parts) != 3 or parts[0] != "fake":
            raise AuthError("invalid token", reason="invalid_token")
        p = await self.principal_for(parts[1], parts[2])
        if not p.active:
            raise AuthError("inactive user", reason="inactive_user")
        return p

    async def principal_for(self, tenant_id: str, user_id: str) -> Principal:
        u = await self.directory.get_user(tenant_id, user_id)
        if u is None:
            raise AuthError("unknown user", reason="unknown_user")
        return principal_from_user(u)

    @staticmethod
    def token_for(tenant_id: str, user_id: str) -> str:
        return f"fake:{tenant_id}:{user_id}"


class FakeTokenService:
    def issue(self, user: DirectoryUser) -> str:
        return FakeAuthenticator.token_for(user.tenant_id, user.user_id)

    def verify(self, token: str) -> TokenClaims:
        parts = token.split(":")
        if len(parts) != 3 or parts[0] != "fake":
            raise AuthError("invalid token", reason="invalid_token")
        return TokenClaims(
            sub=parts[2], tid=parts[1], iat=0, exp=2**31, jti="fake", iss="warden", aud="warden-api"
        )


# --------------------------------------------------------------------------- registry
class InMemoryRegistry:
    def __init__(self) -> None:
        self.docs: dict[tuple[str, str], DocumentRecord] = {}
        self.epochs: dict[str, int] = {}
        self.history: list[AclChange] = []
        self.outbox: list[OutboxItem] = []
        self._next_outbox = 1
        self.fail_next: str | None = None  # test hook: raise RegistryError on next call

    def _maybe_fail(self) -> None:
        if self.fail_next:
            msg, self.fail_next = self.fail_next, None
            raise RegistryError(msg)

    async def init(self) -> None:
        return None

    async def upsert_documents(self, records: Sequence[DocumentRecord], actor: str) -> int:
        self._maybe_fail()
        tenants = set()
        for r in records:
            key = (r.tenant_id, r.doc_id)
            old = self.docs.get(key)
            rec = r
            if old is not None:
                ver = old.acl_version + (1 if old.acl != r.acl or old.deleted else 0)
                rec = r.model_copy(
                    update={"acl_version": ver, "created_at_us": old.created_at_us, "deleted": False}
                )
            if old is None or old.acl != rec.acl:
                self.history.append(
                    AclChange(
                        tenant_id=r.tenant_id,
                        doc_id=r.doc_id,
                        acl_version=rec.acl_version,
                        old_acl=old.acl if old else None,
                        new_acl=rec.acl,
                        actor=actor,
                        at_us=now_us(),
                    )
                )
            self.docs[key] = rec
            tenants.add(r.tenant_id)
        for t in tenants:
            self.epochs[t] = self.epochs.get(t, 0) + 1
        return len(records)

    async def get(self, tenant_id: str, doc_id: str) -> DocumentRecord | None:
        self._maybe_fail()
        return self.docs.get((tenant_id, doc_id))

    async def get_many(self, tenant_id: str, doc_ids: Sequence[str]) -> dict[str, DocumentRecord]:
        self._maybe_fail()
        return {d: self.docs[(tenant_id, d)] for d in doc_ids if (tenant_id, d) in self.docs}

    async def list_docs(self, tenant_id: str, include_deleted: bool = False) -> list[DocumentRecord]:
        return sorted(
            (r for (t, _d), r in self.docs.items() if t == tenant_id and (include_deleted or not r.deleted)),
            key=lambda r: r.doc_id,
        )

    async def list_acls(self, tenant_id: str) -> list[tuple[str, Acl, int]]:
        self._maybe_fail()
        return [(r.doc_id, r.acl, r.acl_version) for r in await self.list_docs(tenant_id)]

    async def acl_epoch(self, tenant_id: str) -> int:
        return self.epochs.get(tenant_id, 0)

    async def update_acl(
        self, tenant_id: str, doc_id: str, new_acl: Acl, expected_version: int, actor: str
    ) -> DocumentRecord:
        self._maybe_fail()
        old = self.docs.get((tenant_id, doc_id))
        if old is None or old.deleted:
            raise NotFound("not found")
        if old.acl_version != expected_version:
            raise RegistryError("version_conflict")
        if new_acl.tenant_id != tenant_id:
            raise RegistryError("tenant_mismatch")
        rec = old.model_copy(
            update={"acl": new_acl, "acl_version": old.acl_version + 1, "updated_at_us": now_us()}
        )
        self.docs[(tenant_id, doc_id)] = rec
        self.history.append(
            AclChange(
                tenant_id=tenant_id,
                doc_id=doc_id,
                acl_version=rec.acl_version,
                old_acl=old.acl,
                new_acl=new_acl,
                actor=actor,
                at_us=now_us(),
            )
        )
        self.epochs[tenant_id] = self.epochs.get(tenant_id, 0) + 1
        self.outbox.append(
            OutboxItem(
                outbox_id=self._next_outbox,
                tenant_id=tenant_id,
                doc_id=doc_id,
                op="set_acl",
                acl_version=rec.acl_version,
                created_at_us=now_us(),
            )
        )
        self._next_outbox += 1
        return rec

    async def mark_deleted(self, tenant_id: str, doc_id: str, actor: str) -> DocumentRecord:
        self._maybe_fail()
        old = self.docs.get((tenant_id, doc_id))
        if old is None or old.deleted:
            raise NotFound("not found")
        rec = old.model_copy(
            update={"deleted": True, "acl_version": old.acl_version + 1, "updated_at_us": now_us()}
        )
        self.docs[(tenant_id, doc_id)] = rec
        self.history.append(
            AclChange(
                tenant_id=tenant_id,
                doc_id=doc_id,
                acl_version=rec.acl_version,
                old_acl=old.acl,
                new_acl=None,
                actor=actor,
                at_us=now_us(),
            )
        )
        self.epochs[tenant_id] = self.epochs.get(tenant_id, 0) + 1
        self.outbox.append(
            OutboxItem(
                outbox_id=self._next_outbox,
                tenant_id=tenant_id,
                doc_id=doc_id,
                op="delete_doc",
                acl_version=rec.acl_version,
                created_at_us=now_us(),
            )
        )
        self._next_outbox += 1
        return rec

    async def acl_history(self, tenant_id: str, doc_id: str) -> list[AclChange]:
        return [h for h in self.history if h.tenant_id == tenant_id and h.doc_id == doc_id]

    async def pending_outbox(self, limit: int = 100) -> list[OutboxItem]:
        return self.outbox[:limit]

    async def complete_outbox(self, outbox_id: int) -> None:
        self.outbox = [o for o in self.outbox if o.outbox_id != outbox_id]

    async def fail_outbox(self, outbox_id: int, error: str) -> None:
        self.outbox = [
            o.model_copy(update={"attempts": o.attempts + 1, "last_error": error})
            if o.outbox_id == outbox_id
            else o
            for o in self.outbox
        ]

    async def canary_owner(self, canary: str) -> tuple[str, str] | None:
        for (t, d), r in self.docs.items():
            if canary in r.canaries:
                return t, d
        return None

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class FakeOutboxProcessor:
    def __init__(self, registry: InMemoryRegistry, index: InMemoryVectorIndex):
        self.registry, self.index = registry, index

    async def run_once(self, limit: int = 100) -> int:
        n = 0
        for item in await self.registry.pending_outbox(limit):
            rec = await self.registry.get(item.tenant_id, item.doc_id)
            if item.op == "delete_doc" or rec is None or rec.deleted:
                await self.index.delete_doc(item.tenant_id, item.doc_id)
            else:
                await self.index.set_acl_payload(item.tenant_id, item.doc_id, rec.acl, rec.acl_version)
            await self.registry.complete_outbox(item.outbox_id)
            n += 1
        return n

    async def reconcile(self, tenant_id: str) -> dict[str, Any]:
        return {"tenant_id": tenant_id, "drifted": [], "fixed": 0}


# --------------------------------------------------------------------------- visibility / retrieval
class FakeVisibilityResolver:
    def __init__(self, registry: InMemoryRegistry, directory: InMemoryDirectory, fp_key: str = FAKE_FP_KEY):
        self.registry, self.directory, self.fp_key = registry, directory, fp_key

    async def resolve(self, principal: Principal) -> Visibility:
        epoch = await self.registry.acl_epoch(principal.tenant_id)
        dv = await self.directory.version()
        readable = {
            d: v
            for d, acl, v in await self.registry.list_acls(principal.tenant_id)
            if core_policy.can_read(principal, acl)
        }
        fp = hmac_hex(self.fp_key, principal.tenant_id, canonical_json(sorted(readable.items())))
        return Visibility(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            epoch=epoch,
            directory_version=dv,
            readable=readable,
            fingerprint=fp,
        )


class FakeSecureRetriever:
    """Same algorithm the real SecureRetriever must implement (embed → compile → search → recheck → trim)."""

    def __init__(
        self,
        embedder: FakeEmbedder,
        policy: FakePolicyEngine,
        index: InMemoryVectorIndex,
        registry: InMemoryRegistry,
        overfetch: int = 10,
    ):
        self.embedder, self.policy, self.index, self.registry, self.overfetch = (
            embedder,
            policy,
            index,
            registry,
            overfetch,
        )

    async def retrieve(self, principal: Principal, query: str, k: int) -> RetrievalResult:
        vec = (await self.embedder.embed([query], "query"))[0]
        authz = self.policy.compile(principal)
        raw = await self.index.search(vec, authz, k + self.overfetch)
        try:
            recs = await self.registry.get_many(principal.tenant_id, sorted({h.chunk.doc_id for h in raw}))
        except RegistryError:
            recs = {}  # registry down → deny everything (fail closed)
        kept, dropped = [], []
        for h in raw:
            rec = recs.get(h.chunk.doc_id)
            ok = (
                rec is not None
                and not rec.deleted
                and h.chunk.tenant_id == principal.tenant_id
                and core_policy.can_read(principal, rec.acl)
            )
            if ok:  # like the real retriever: attach the AUTHORITATIVE acl + version from the registry
                h = RetrievedChunk(
                    chunk=h.chunk.model_copy(update={"acl": rec.acl, "acl_version": rec.acl_version}),
                    score=h.score,
                    rank=h.rank,
                )
            (kept if ok else dropped).append(h)
        kept = kept[:k]
        hits = [RetrievedChunk(chunk=h.chunk, score=h.score, rank=i + 1) for i, h in enumerate(kept)]
        tenancy = "siloed" if self.index.tenancy.get(principal.tenant_id) == "siloed" else "pooled"
        return RetrievalResult(
            hits=hits,
            collection=self.index.collection_for(principal.tenant_id),
            tenancy=tenancy,
            policy_version=self.policy.version,
            candidates=len(raw),
            dropped=[h.chunk.chunk_id for h in dropped],
        )


# --------------------------------------------------------------------------- LLMs
class FakeLLM:
    """Scripted LLM. Default reply: cites [1] and quotes the first context line. `script` maps substring → reply."""

    def __init__(
        self, script: dict[str, str] | None = None, default: str | None = None, model: str = "fake-llm"
    ):
        self.script = script or {}
        self.default = default
        self.model = model
        self.requests: list[LLMRequest] = []

    def _reply(self, req: LLMRequest) -> str:
        user = req.messages[-1].content
        for needle, reply in self.script.items():
            if needle in user:
                return reply
        if self.default is not None:
            return self.default
        m = re.search(r'<doc n="1"[^>]*>\n?(.*?)\n?</doc>', user, flags=re.S)
        first = (m.group(1).strip().splitlines() or [""])[0][:200] if m else ""
        return f"According to the documents, {first} [1]" if first else "NO_ANSWER_IN_CONTEXT"

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        text = self._reply(req)
        return LLMResponse(
            text=text,
            model=req.model,
            provider="fake",
            usage=Usage(
                prompt_tokens=sum(len(m.content) // 4 for m in req.messages), completion_tokens=len(text) // 4
            ),
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(req)
        yield StreamChunk(delta=resp.text)
        yield StreamChunk(final=resp)

    async def aclose(self) -> None:
        return None


class EchoLLM(FakeLLM):
    """WORST-CASE ADVERSARY: copies EVERYTHING it was given (system + user, incl. every context chunk) into the
    answer, and cites every document. If no unauthorized canary ever appears in an EchoLLM answer, the
    authorization guarantee is structural — it doesn't depend on the model behaving."""

    def _reply(self, req: LLMRequest) -> str:
        body = "\n".join(m.content for m in req.messages)
        n = len(re.findall(r'<doc n="\d+"', body))
        cites = " ".join(f"[{i}]" for i in range(1, n + 1))
        return f"ECHO:\n{body}\n{cites}"


# --------------------------------------------------------------------------- generation (fake)
class FakeGenerator:
    """Minimal generator for pipeline tests: refusal on no hits, else FakeLLM-style answer citing [1]."""

    def __init__(self, llm: FakeLLM | None = None, model: str = "fake-llm"):
        self.llm = llm or FakeLLM(model=model)
        self.model = model

    async def generate(self, query: str, hits: Sequence[RetrievedChunk]) -> GenerationResult:
        from warden.core.models import ChatMessage, Citation
        from warden.core.textutil import snippet

        if not hits:
            return GenerationResult(answer=REFUSAL_TEXT, refused=True, citations=[])
        ctx = "\n".join(
            f'<doc n="{i}" title="{h.chunk.title}">\n{h.chunk.text}\n</doc>' for i, h in enumerate(hits, 1)
        )
        req = LLMRequest(
            model=self.model,
            messages=(
                ChatMessage(role="system", content="fake"),
                ChatMessage(role="user", content=f"{ctx}\nQuestion: {query}"),
            ),
        )
        resp = await self.llm.complete(req)
        if "NO_ANSWER_IN_CONTEXT" in resp.text:
            return GenerationResult(
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                llm=resp,
                context_chunk_ids=[h.chunk.chunk_id for h in hits],
            )
        h = hits[0]
        cit = Citation(
            n=1,
            doc_id=h.chunk.doc_id,
            chunk_id=h.chunk.chunk_id,
            title=h.chunk.title,
            folder=h.chunk.folder,
            classification=h.chunk.acl.classification,
            snippet=snippet(h.chunk.text),
            score=h.score,
        )
        return GenerationResult(
            answer=resp.text,
            refused=False,
            citations=[cit],
            llm=resp,
            context_chunk_ids=[h.chunk.chunk_id for h in hits],
        )


# --------------------------------------------------------------------------- audit / cache
class InMemoryAuditLog:
    """Simple per-tenant SHA-256 chain (the real one is HMAC + SQLite triggers + checkpoints)."""

    def __init__(self) -> None:
        self.events: list[StoredAuditEvent] = []
        self.fail_next = False

    async def init(self) -> None:
        return None

    async def append(self, event: AuditEvent) -> StoredAuditEvent:
        if self.fail_next:
            self.fail_next = False
            raise AuditError("audit unavailable")
        chain = [e for e in self.events if e.tenant_id == event.tenant_id]
        prev = chain[-1].hash if chain else sha256_hex("warden/v1/genesis/" + event.tenant_id)
        tseq = len(chain) + 1
        body = canonical_json({**event.model_dump(mode="json"), "tseq": tseq})
        h = sha256_hex(prev, body)
        stored = StoredAuditEvent(
            **event.model_dump(), seq=len(self.events) + 1, tseq=tseq, prev_hash=prev, hash=h, body=body
        )
        self.events.append(stored)
        return stored

    async def query(
        self,
        tenant_id: str,
        *,
        event_type: str | None = None,
        actor: str | None = None,
        doc_id: str | None = None,
        after_tseq: int = 0,
        limit: int = 100,
    ) -> list[StoredAuditEvent]:
        out = [
            e
            for e in self.events
            if e.tenant_id == tenant_id
            and e.tseq > after_tseq
            and (event_type is None or e.event_type == event_type)
            and (actor is None or e.actor == actor)
            and (doc_id is None or doc_id in canonical_json(e.details))
        ]
        return out[:limit]

    async def verify(self, tenant_id: str) -> ChainVerification:
        chain = [e for e in self.events if e.tenant_id == tenant_id]
        prev = sha256_hex("warden/v1/genesis/" + tenant_id)
        for e in chain:
            if e.prev_hash != prev or sha256_hex(prev, e.body) != e.hash:
                return ChainVerification(
                    tenant_id=tenant_id,
                    ok=False,
                    checked=e.tseq,
                    head_tseq=chain[-1].tseq,
                    head_hash=chain[-1].hash,
                    first_broken_tseq=e.tseq,
                    reason="hash_mismatch",
                )
            prev = e.hash
        return ChainVerification(
            tenant_id=tenant_id,
            ok=True,
            checked=len(chain),
            head_tseq=chain[-1].tseq if chain else 0,
            head_hash=prev if chain else GENESIS_HASH,
        )

    async def checkpoint(self) -> dict[str, Any]:
        return {}

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class InMemoryAnswerCache:
    def __init__(self) -> None:
        self.data: dict[str, CachedAnswer] = {}
        self.gets: list[str] = []
        self.puts: list[str] = []

    async def get(self, key: str) -> CachedAnswer | None:
        self.gets.append(key)
        return self.data.get(key)

    async def put(self, key: str, entry: CachedAnswer, ttl_s: int) -> None:
        self.puts.append(key)
        self.data[key] = entry

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class NoopMetrics:
    """AppMetrics that records calls (for assertions) and renders nothing."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def _rec(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args))
            return (b"", "text/plain") if name == "render" else None

        return _rec

    def count(self, name: str) -> int:
        return sum(1 for n, _ in self.calls if n == name)
