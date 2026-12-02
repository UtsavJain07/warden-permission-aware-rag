# Design decisions

Each entry gives the decision, the alternatives considered, and why. Bugs caught during development are at the
end.

- [1. Authorization is compiled into the vector query](#1-authorization-is-compiled-into-the-vector-query)
- [2. One policy function, proven equal to the filter](#2-one-policy-function-proven-equal-to-the-filter)
- [3. The token says who you are; the directory says what you may do](#3-the-token-says-who-you-are-the-directory-says-what-you-may-do)
- [4. The registry is the source of truth; the index holds a copy](#4-the-registry-is-the-source-of-truth-the-index-holds-a-copy)
- [5. Bridge tenancy](#5-bridge-tenancy)
- [6. Cache keys scoped by visibility and epoch](#6-cache-keys-scoped-by-visibility-and-epoch)
- [7. Refusals and 404s are byte-identical](#7-refusals-and-404s-are-byte-identical)
- [8. HMAC-chained, append-only audit log](#8-hmac-chained-append-only-audit-log)
- [9. Evaluate against a hand-written oracle and a worst-case model](#9-evaluate-against-a-hand-written-oracle-and-a-worst-case-model)
- [10. Fail closed](#10-fail-closed)
- [Bugs caught during development](#bugs-caught-during-development)

## 1. Authorization is compiled into the vector query

**Decision.** The access rule becomes a Qdrant filter, so the nearest-neighbour search only ever sees vectors the user
may read ([`src/warden/authz/compiler.py`](../src/warden/authz/compiler.py)). A recheck against the registry follows.

**Alternatives.**
- Post-filtering: retrieve the top k, then drop forbidden hits.
- Trusting the LLM to keep secrets that are in its context.

**Why.**
- Post-filtering loses recall when a user's top k is mostly forbidden, and it brings forbidden text into the
  process.
- A model can't keep a secret that is in its prompt. In the evaluation, a naive pipeline with no filter put an
  unauthorized chunk into the context on 99.3% of probes, and its answers leaked on 2,816 of 2,835 probes even with
  the output guard on ([`results/security_report.md`](../results/security_report.md)).

## 2. One policy function, proven equal to the filter

**Decision.** The rule lives in one pure function ([`src/warden/core/policy.py`](../src/warden/core/policy.py)). The
filter compiler is a second form of the same rule, and tests prove the two agree.

**Alternatives.**
- Two independent implementations kept in sync by hand.
- An external policy engine (OPA or Cedar) with no equivalence check.

**Why.** Two forms of one rule drift apart silently. A property test
([`tests/authz/test_compiler.py`](../tests/authz/test_compiler.py)) and an integration test on real Qdrant
([`tests/authz/test_qdrant_equivalence.py`](../tests/authz/test_qdrant_equivalence.py)) make drift a test failure.
The integration test also seeds broken filters to prove it can fail.

## 3. The token says who you are; the directory says what you may do

**Decision.** The JWT carries only identity claims (`sub`, `tid` and standard fields). Roles, groups, clearance and the
active flag are read from the directory on every request
([`src/warden/authz/authenticator.py`](../src/warden/authz/authenticator.py)).

**Alternatives.** Put roles and groups in the token, the common pattern.

**Why.** Claims in a token stay valid until it expires. Reading them from the directory makes deactivation, group
removal and clearance downgrades take effect on the next request. The scenarios `deactivation_with_valid_jwt`,
`group_removal_with_valid_jwt` and `clearance_downgrade_with_valid_jwt` test exactly this.

## 4. The registry is the source of truth; the index holds a copy

**Decision.** ACLs live in a SQLite registry. Qdrant holds a copy in each point's payload, kept in sync by a
transactional outbox ([`src/warden/registry/`](../src/warden/registry/)). Every hit is rechecked against the
registry.

**Alternatives.**
- ACLs only in the vector payload.
- Re-indexing a document when its ACL changes.

**Why.**
- An ACL change commits in one transaction (ACL, history, epoch, outbox row). The payload sync can fail or lag; the
  recheck enforces the new ACL in the meantime.
- Updating a payload is cheaper than re-embedding, and `reconcile` can repair drift. The flow is drawn in
  [architecture.md](architecture.md#permission-change).

## 5. Bridge tenancy

**Decision.** Most tenants share a pooled collection with Qdrant's tenant index (`is_tenant=true`); a tenant can be
configured to get its own collection ([`src/warden/retrieval/qdrant_index.py`](../src/warden/retrieval/qdrant_index.py)).

**Alternatives.** All pooled, or all siloed.

**Why.** Pooled is cheaper to run; some customers require physical separation. The tenant clause stays in the filter
inside a silo too, so a routing mistake can't widen access.

## 6. Cache keys scoped by visibility and epoch

**Decision.** The answer cache key contains:
- the tenant;
- the tenant's `acl_epoch`;
- an HMAC fingerprint of the exact `(doc_id, acl_version)` set the user can read;
- the policy, prompt and model versions, `top_k` and the normalized query.

A hit is revalidated against the current snapshot ([`src/warden/pipeline.py`](../src/warden/pipeline.py)).

**Alternatives.**
- A per-user cache (safe, but few hits).
- A per-tenant cache (leaks across roles).
- No cache.

**Why.** Users with identical visibility can share answers safely; anyone else gets a different key. The epoch makes
an ACL change invalidate the whole tenant's cache in one write. The same snapshot is used for the read and the write,
which closes a race where an answer computed under the old ACL is stored under the new key.

## 7. Refusals and 404s are byte-identical

**Decision.** A guard block returns exactly the standard refusal. A missing document, another tenant's document and
an unreadable one return the same 404 body. The trace is a field allowlist
([`src/warden/api/errors.py`](../src/warden/api/errors.py), [`src/warden/core/models.py`](../src/warden/core/models.py)).

**Alternatives.** A 403 with a reason, or "N documents were hidden".

**Why.** Any difference tells the user that something exists. The non-interference test checks the strongest form:
removing every document a user can't read must leave that user's responses unchanged.

## 8. HMAC-chained, append-only audit log

**Decision.**
- SQLite triggers block UPDATE and DELETE.
- Each event's hash is `HMAC(key, prev_hash ‖ body)`, with one chain per tenant and a separate `_platform` chain for
  security alerts.
- Chain heads are signed in a checkpoint file.
- Queries are stored as a tagged HMAC, not as text ([`src/warden/audit/`](../src/warden/audit/)).

**Alternatives.**
- Plain application logs.
- A plain SHA-256 chain.
- Storing query text.

**Why.**
- Without a key, anyone with file access can rebuild a plain SHA-256 chain after editing it.
- Per-tenant chains let each tenant verify its own export.
- Stored query text would turn the audit log into a copy of what users asked.
- The limits (key holders, truncation after the last checkpoint) are listed in
  [threat-model.md](threat-model.md#known-residual-risks).

## 9. Evaluate against a hand-written oracle and a worst-case model

**Decision.** The evaluation's ground truth is the hand-written `expected_readers` list for each document in
[`data/corpus/spec.yaml`](../data/corpus/spec.yaml). Every fact carries a unique canary. The main matrix uses a model
that copies its whole prompt into the answer ([`seceval/`](../seceval/)).

**Alternatives.**
- Expectations computed from the policy code.
- An LLM judge.
- A well-behaved real model.

**Why.**
- Expectations computed from the policy would agree with a buggy policy.
- Canaries make a leak a string match, not a judgement call.
- If the worst-case model can't leak, the result doesn't depend on model behaviour.
- Seeded bugs (mutants) prove the evaluation can fail.

## 10. Fail closed

**Decision.** When a dependency fails, the request returns less, not more:
- the registry is down during the recheck: drop every hit;
- the audit write fails: return 503;
- the cache is down: treat it as a miss;
- the principal is malformed or inactive: build no filter.

**Alternatives.** Serve from the index or cache when the source of truth is unavailable.

**Why.** An availability failure is visible and recoverable; a leak is neither. The scenarios `recheck_fail_closed`
and `audit_fail_closed` test this.

## Bugs caught during development

Four bugs were found while the system was being built and tested. All are fixed, and the fixes are covered by tests.

1. **Query HMAC was not domain-separated from the audit chain.**
   - *Problem.* The audit log stored `HMAC(audit_key, query)`. That is the same construction and key as the chain
     hash `HMAC(audit_key, prev_hash ‖ body)`. A query shaped like `prev_hash ‖ body` would make the server compute
     a valid chain hash for a forged event.
   - *Fix.* The query HMAC now carries the domain tag `warden/v1/query`
     ([`src/warden/pipeline.py`](../src/warden/pipeline.py)), so it can never equal a chain hash.
   - *How it was caught.* A review of the audit module's threat model.
2. **Ingest audit events crossed tenants.**
   - *Problem.* The ingest command wrote the whole ingest report, with every tenant's document ids and counts, into
     every tenant's audit chain. A tenant admin could read other tenants' document ids through `/v1/audit/events`.
   - *Fix.* Each tenant's event now carries only that tenant's counts (`audit_details(tenant_id)` in
     [`src/warden/ingest/pipeline.py`](../src/warden/ingest/pipeline.py), used by
     [`src/warden/__main__.py`](../src/warden/__main__.py)).
   - *How it was caught.* A review of what each audit event contains.
3. **Evaluation scenarios shared one cache namespace on the Docker stack.**
   - *Problem.* On the persistent Redis, answers cached by the probe matrix satisfied later scenario requests, so the
     `cache_isolation` and `guard_blocks_memorized_canary` scenarios failed without exercising the code they test.
   - *Fix.* Each system under test now gets its own cache namespace (`ContainerFactory` in
     [`seceval/system.py`](../seceval/system.py)).
   - *How it was caught.* The security evaluation itself, on its first run against the Docker stack.
4. **The pipeline's snapshot check ignored ACL versions.**
   - *Problem.* The check kept a retrieved chunk if its document was in the user's readable set, without comparing
     `acl_version`. During an ACL change, an answer could be built from a newer ACL state than its cache key
     describes.
   - *Fix.* `_snapshot_consistent` in [`src/warden/pipeline.py`](../src/warden/pipeline.py) now requires the chunk's
     registry `acl_version` to equal the snapshot's.
   - *How it was caught.* Checking the pipeline against its written interface contract
     ([`CONTRACTS.md`](../CONTRACTS.md)).
