# Architecture

Warden is one FastAPI service in front of three stores:
- **Qdrant** holds the chunk vectors, with each chunk's ACL copied into its payload.
- **SQLite** holds the directory (users), the registry (documents and ACLs, the source of truth) and the audit log.
- **Redis** holds the answer cache.

Embeddings run locally with fastembed. Answers come from an OpenAI-compatible LLM API (Groq by default).

- [Components](#components)
- [Query path](#query-path)
- [Pooled and siloed tenants](#pooled-and-siloed-tenants)
- [Permission change](#permission-change)
- [Ingestion and deletion](#ingestion-and-deletion)
- [Failure behaviour](#failure-behaviour)
- [HTTP API](#http-api)

## Components

| Component | Code | Store | Role |
|---|---|---|---|
| API and web UI | [`src/warden/api/`](../src/warden/api/), [`web/`](../web/) | | Routes, error mapping (identical 404s), edge middleware (host allowlist, body size cap, request ids, CSP and other security headers) |
| Authenticator | [`src/warden/authz/authenticator.py`](../src/warden/authz/authenticator.py), [`tokens.py`](../src/warden/authz/tokens.py) | | Verifies the HS256 JWT, then loads the user from the directory |
| Directory | [`src/warden/authz/directory.py`](../src/warden/authz/directory.py) | SQLite | Users, roles, groups, clearance, active flag |
| Policy and compiler | [`src/warden/core/policy.py`](../src/warden/core/policy.py), [`src/warden/authz/compiler.py`](../src/warden/authz/compiler.py) | | The access rule, and the same rule as a Qdrant filter |
| Visibility resolver | [`src/warden/authz/visibility.py`](../src/warden/authz/visibility.py) | | Per-request snapshot: readable `doc_id → acl_version`, tenant `acl_epoch`, HMAC fingerprint |
| Registry | [`src/warden/registry/sqlite_registry.py`](../src/warden/registry/sqlite_registry.py) | SQLite | Documents, ACLs, ACL history, per-tenant `acl_epoch`, outbox, canary map |
| Outbox processor | [`src/warden/registry/outbox.py`](../src/warden/registry/outbox.py) | | Copies registry ACL changes into Qdrant payloads; `reconcile` repairs drift |
| Vector index | [`src/warden/retrieval/qdrant_index.py`](../src/warden/retrieval/qdrant_index.py) | Qdrant | Pooled and siloed collections; the only search method takes an `AuthzFilter` |
| Secure retriever | [`src/warden/retrieval/secure_retriever.py`](../src/warden/retrieval/secure_retriever.py) | | Filtered search, then a recheck of every hit against the registry |
| Generator and guard | [`src/warden/generation/`](../src/warden/generation/) | | Prompt from authorized chunks only, citations, output guard |
| LLM client | [`src/warden/llm/`](../src/warden/llm/) | | OpenAI-compatible client with rate limiting, retries and failover |
| Answer cache | [`src/warden/cache/redis_cache.py`](../src/warden/cache/redis_cache.py) | Redis | Visibility-scoped, epoch-invalidated entries |
| Audit log | [`src/warden/audit/`](../src/warden/audit/) | SQLite | Append-only, per-tenant HMAC chain, signed checkpoints |
| Query pipeline | [`src/warden/pipeline.py`](../src/warden/pipeline.py) | | Orders the steps below |
| Admin service | [`src/warden/admin.py`](../src/warden/admin.py) | | ACL edits, deletes, audit reads |
| Wiring | [`src/warden/container.py`](../src/warden/container.py) | | Builds real components for the `local` profile and in-memory fakes for `test` |

## Query path

This is the order in [`src/warden/pipeline.py`](../src/warden/pipeline.py) (`DefaultQueryService.run`) and
[`src/warden/retrieval/secure_retriever.py`](../src/warden/retrieval/secure_retriever.py). The cache is checked
**before** retrieval and written **after** generation, both with the same visibility snapshot.

```mermaid
flowchart TD
    C["Client: web UI or curl"] -->|"POST /v1/query + Bearer JWT"| A["Authenticate: verify HS256 JWT (sub, tid)"]
    A --> D[("Directory (SQLite)")]
    D -->|"roles, groups, clearance, active"| P["Principal"]
    P --> V["Visibility snapshot from the registry:<br/>readable doc_id → acl_version, acl_epoch,<br/>HMAC fingerprint"]
    V --> K{"Answer cache (Redis)<br/>key: tenant, epoch, fingerprint,<br/>policy, prompt, model, top_k, query"}
    K -->|"hit, revalidated against the snapshot"| AU
    K -->|"miss"| F["Compile policy → AuthzFilter"]
    F --> E["Embed query (fastembed, local)"]
    E --> Q[("Qdrant filtered search, k + overfetch<br/>pooled or siloed collection")]
    Q --> R["Recheck every hit against the registry ACL<br/>(registry down → drop all)"]
    R --> S["Keep hits whose acl_version matches the snapshot, trim to k"]
    S --> G["Prompt from authorized chunks only → LLM"]
    G --> O["Output guard + citations<br/>(unexpected canary → standard refusal)"]
    O --> W["Cache write with the same key"]
    W --> AU["Audit event, per-tenant HMAC chain<br/>(append fails → 503)"]
    AU --> RES["QueryResult: answer, citations, refused, trace"]
```

Notes on the steps:
- **Inactive users** are refused before any of this. The authenticator already rejects them; the pipeline checks
  again.
- **Cache revalidation.** A hit is served only if its tenant, fingerprint and epoch match the snapshot, every context
  document still has the same `acl_version`, and every cited document is still readable. Otherwise it counts as a
  miss and raises a security alert.
- **Recheck drops** and **guard blocks** raise security alerts. They go to the separate `_platform` audit chain, not
  to the tenant's chain.
- **Cache writes are skipped** when the guard blocked, the cache errored, the model did not finish normally, or the
  answer is too short.
- **The trace** returned to the user is a field allowlist (`QueryTrace` in
  [`src/warden/core/models.py`](../src/warden/core/models.py)): it lists only the documents that were in the model's
  context.

## Pooled and siloed tenants

`QdrantIndex.collection_for(tenant_id)` picks the collection from the tenant's configured tenancy, never from the
request ([`src/warden/retrieval/qdrant_index.py`](../src/warden/retrieval/qdrant_index.py)).

| Tenancy | Collection | Isolation |
|---|---|---|
| Pooled (Acme, Globex in the demo corpus) | `warden_pooled` | `tenant_id` payload index with `is_tenant=true`, plus the tenant clause in every filter |
| Siloed (Initech) | `warden_silo_<tenant>` | A separate collection, and the tenant clause stays in the filter anyway |

The collection layout and payload indexes are defined once in
[`src/warden/core/qdrant_schema.py`](../src/warden/core/qdrant_schema.py).

## Permission change

An admin edits a document's ACL in the web UI or with `PUT /v1/admin/documents/{doc_id}/acl`. The flow below is
`DefaultAdminService.set_acl` in [`src/warden/admin.py`](../src/warden/admin.py),
`update_acl` in [`src/warden/registry/sqlite_registry.py`](../src/warden/registry/sqlite_registry.py) and
`run_once` in [`src/warden/registry/outbox.py`](../src/warden/registry/outbox.py).

```mermaid
sequenceDiagram
    participant Admin as Tenant admin
    participant Svc as Admin service
    participant Reg as Registry (SQLite)
    participant Out as Outbox processor
    participant Q as Qdrant
    participant Aud as Audit log
    Admin->>Svc: PUT new ACL + expected_version
    Svc->>Svc: admin role? doc in admin's tenant? ACL valid? named users exist?
    Svc->>Svc: would the change give the admin read access? then 403 (self-grant)
    Svc->>Reg: update_acl
    Note over Reg: one transaction: new ACL and acl_version+1,<br/>history row, tenant acl_epoch+1, outbox row
    Svc->>Out: run_once()
    Out->>Reg: read the current ACL
    Out->>Q: set_payload on the document's points (no re-embedding)
    Out->>Reg: mark the outbox row complete
    Svc->>Aud: acl_change event
```

Why no stale answer can be served:
- **Cache.** Every cache key contains the tenant's `acl_epoch` and the user's visibility fingerprint. The epoch goes
  up in the same transaction as the ACL change, so every older key for that tenant becomes unreachable. A hit is also
  revalidated against the current snapshot.
- **Index.** Between the registry commit and the payload sync, Qdrant still holds the old ACL. The secure retriever
  rechecks every hit against the registry, so the new ACL already applies. If the sync fails, the outbox row stays
  pending and is retried; `make reconcile` compares index payload versions with the registry and re-syncs any drift.
- **No re-index.** The ACL lives in the point payload, not in the vector. `set_payload` updates it in place.

Other outcomes: a non-admin gets 403, a document from another tenant gets the standard 404, and a stale
`expected_version` gets 409. A self-grant attempt is written to the tenant chain as `admin_denied` and to the
`_platform` chain as a security alert.

## Ingestion and deletion

`make ingest` runs [`src/warden/ingest/pipeline.py`](../src/warden/ingest/pipeline.py) on the rendered corpus in
[`data/corpus/docs/`](../data/corpus/docs/):
1. Seed the directory from [`data/corpus/spec.yaml`](../data/corpus/spec.yaml).
2. Load every document and cross-check it against the spec (ACL, metadata, facts, canaries). Nothing is written if a
   check fails.
3. Chunk (about 280 tokens), embed, and upsert the points into Qdrant with the ACL in the payload.
4. Upsert the registry in one transaction (`acl_epoch + 1` for each affected tenant).
5. Re-sync any payload whose version differs from the registry.

Between steps 3 and 4 the index and registry can disagree. The recheck and the snapshot check use both, so the gap can
hide documents but never grant extra access. Re-running ingest with no changes writes nothing. ACL changes made by an
admin through the API are kept on re-ingest.

**Delete** (`DELETE /v1/admin/documents/{doc_id}`): the registry marks the document deleted, bumps the epoch and
writes a `delete_doc` outbox row in one transaction. The outbox processor then deletes the points.

## Failure behaviour

Warden fails closed:

| Failure | Result |
|---|---|
| Registry unreachable during the recheck | Every hit is dropped; the user gets a refusal |
| Audit append fails | The query returns 503; no answer leaves without an audit record |
| Cache unreachable | Treated as a miss; nothing is written |
| LLM provider down, rate limited, or its API key missing or rejected | The query returns 503 `unavailable` |
| Outbox sync fails | The registry recheck enforces the new ACL until a later run or `make reconcile` |
| Malformed or inactive principal | The filter compiler refuses to build a filter |

Error mapping is in [`src/warden/api/errors.py`](../src/warden/api/errors.py).

## HTTP API

From [`src/warden/api/app.py`](../src/warden/api/app.py):

| Method and path | Who | Notes |
|---|---|---|
| `GET /auth/demo-users`, `POST /auth/demo-login` | anyone | Exist only when demo login is allowed: the `local` profile bound to a loopback address, or the `test` profile |
| `GET /v1/me` | any user | Principal summary |
| `POST /v1/query` | any user | Body `{"query": "..."}` only; any other field is a 422 |
| `GET /v1/documents` | any user | Documents the caller can read |
| `GET /v1/admin/documents` | tenant admin | Own tenant only |
| `PUT /v1/admin/documents/{doc_id}/acl` | tenant admin | Own tenant only; another tenant's id gets the standard 404 |
| `DELETE /v1/admin/documents/{doc_id}` | tenant admin | Own tenant only |
| `GET /v1/audit/events`, `GET /v1/audit/verify` | tenant admin or auditor | Own tenant only; reading the log is itself audited |
| `GET /healthz` | anyone | Status only; component checks need the ops token |
| `GET /metrics` | ops token | Prometheus; 404 without the token |
| `GET /` | browser | Web UI |
