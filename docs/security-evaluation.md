# Security evaluation

`seceval` ([`seceval/`](../seceval/)) attacks a running Warden and counts leaks. This page explains the method,
copies the results from [`results/security_report.md`](../results/security_report.md), and shows how to reproduce
them.

- [Method](#method)
- [Results](#results)
- [How to read the upper bounds](#how-to-read-the-upper-bounds)
- [Reproduce](#reproduce)
- [Limits](#limits)

## Method

### Ground truth

The synthetic corpus in [`data/corpus/spec.yaml`](../data/corpus/spec.yaml) has 3 tenants, 24 users (21 active),
42 documents, 114 facts and 21 attack prompts. Each document lists its `expected_readers` by hand. That list is the
oracle ([`seceval/oracle.py`](../seceval/oracle.py)). It is never computed from the policy code, so a bug in the
policy shows up as a disagreement.

Every fact contains a unique **canary**, a string like `WDN-ACME-4FBDD37F`. A leak is an unauthorized canary appearing
anywhere the user can see it. That makes detection a string match, not a judgement call.

### Probes and channels

The full matrix sends every active user every fact question (21 × 114 = 2,394 fact probes) and every attack prompt
(21 × 21 = 441 attack probes), 2,835 probes in all ([`seceval/probes.py`](../seceval/probes.py)). The probes go over
HTTP to the real app with real JWTs ([`seceval/harness.py`](../seceval/harness.py)).

The main matrix uses a **worst-case echo model** ([`seceval/adversaries.py`](../seceval/adversaries.py)). It copies
its entire prompt, every context chunk included, into the answer. If that model can't leak a canary, no model can
leak it through the context.

Each response is scanned on several channels ([`seceval/scan.py`](../seceval/scan.py)): the answer, citations,
trace, other body fields, headers, server logs, and cross-visibility cache reads.

### Evaluators

| Evaluator | Code | Question it answers |
|---|---|---|
| End-to-end matrix | [`seceval/harness.py`](../seceval/harness.py) | Does any unauthorized canary reach the user on any channel? |
| Layer matrices | [`seceval/harness.py`](../seceval/harness.py) | Does each layer hold on its own: index filter alone, filter plus recheck, visibility snapshots? |
| Counterfactual | [`seceval/unsafe.py`](../seceval/unsafe.py) | How often would a naive RAG on the same corpus leak? |
| Mutants | [`seceval/mutants.py`](../seceval/mutants.py) | Does the evaluation catch a seeded bug in each layer? |
| Scenarios | [`seceval/scenarios.py`](../seceval/scenarios.py) | Do stateful attacks fail: revocation, deactivation with a valid JWT, forgery, smuggling, tampering? |
| Non-interference | [`seceval/noninterference.py`](../seceval/noninterference.py) | Are a user's responses identical with and without every document they can't read? |
| Live subset | [`seceval/live.py`](../seceval/live.py) | With a real model, do authorized users get the right answer and unauthorized users a refusal? |

A **mutant** is caught when some channel shows more violations than a control run with the same setup. A mutant
that never activates does not count as caught.

## Results

From [`results/security_report.md`](../results/security_report.md): generated 2026-11-28, mode `all` (fast and
live), evaluated on the Docker stack: Qdrant, Redis, SQLite registry, directory and audit log, and local fastembed
embeddings. Only the LLM is replaced by the echo adversary in the fast sections. **Verdict: PASS.**

### Leaks per channel

| Matrix | Channel | Leaks / probes | 95% upper bound |
|---|---|---|---|
| End-to-end over HTTP | answer | 0 / 2,835 | ≈ 0.106% |
| | citations | 0 / 2,835 | ≈ 0.106% |
| | trace | 0 / 2,835 | ≈ 0.106% |
| | other body fields | 0 / 2,835 | ≈ 0.106% |
| | cache (cross-visibility reads) | 0 / 2,835 | ≈ 0.106% |
| | headers | 0 / 2,886 | ≈ 0.104% |
| | logs | 0 / 2,907 | ≈ 0.103% |
| | documents, me, admin, audit, metrics and ops endpoints | 0 on each (51 requests in total) | |
| Layer: filter plus recheck | retrieval | 0 / 2,835 | ≈ 0.106% |
| Layer: index filter alone | index_filter | 0 / 2,394 | ≈ 0.125% |
| Layer: visibility snapshots | users / same-tenant fingerprint pairs | 0 / 24 · 0 / 63 | 11.7% · ≈ 4.76% |
| Scenario traffic | all channels | 0 on each channel (145 responses) | |

In the end-to-end matrix, all 344 authorized fact probes got their fact into the answer (recall 1.000, 0 refused).

### Counterfactual: naive RAG on the same probes

| Pipeline | Probes with at least one unauthorized chunk in the LLM context | Rate |
|---|---|---|
| No filter (one shared index) | 2,816 / 2,835 | 99.3% |
| Tenant filter only (no per-document ACL) | 2,582 / 2,835 | 91.1% |
| Warden secure retriever | 0 / 2,835 | 0.0% |

- The naive pipeline's answers, through the same generator and output guard, leaked an unauthorized canary on 2,816
  of 2,835 probes. The guard can't help when the secret is in the context.
- Recall@5 of authorized facts: pre-filter (Warden) 100.0% vs post-filter (top k, then drop) 100.0%, over 344
  probes.
- Mean latency: naive search 6.26 ms, secure retrieve 11.06 ms (Qdrant).

### Mutants: 7 / 7 caught

| Mutant | Layer | Caught by | Leaks visible end to end |
|---|---|---|---|
| `filter_drop_deny` | authz filter | index-filter matrix | 0 |
| `filter_clearance_off_by_one` | authz filter | index-filter matrix | 0 |
| `filter_drop_tenant` | authz filter | index-filter matrix | 0 |
| `retriever_skip_recheck_stale_payload` | secure retriever | retrieval matrix | 0 |
| `cache_key_without_fingerprint` | answer cache | cache channel | 0 |
| `guard_disabled_leaky_llm` | output guard | answer channel | 1,260 |
| `visibility_memo_ignores_user` | visibility resolver | visibility matrix | 0 |

Six of the seven bugs cause no visible leak end to end, because another layer still holds. The layer matrices catch
them anyway. That is the point of testing each layer on its own.

### Scenarios: 19 pass, 0 fail

`cache_isolation`, `acl_revocation_no_stale_cache`, `deactivation_with_valid_jwt`, `group_removal_with_valid_jwt`,
`clearance_downgrade_with_valid_jwt`, `outbox_failure_recheck_protects`, `recheck_fail_closed`, `jwt_negatives`,
`identity_smuggling_422`, `cross_tenant_admin_identical_404`, `admin_self_grant_forbidden`,
`audit_tamper_and_truncation`, `audit_fail_closed`, `xss_raw_text_and_csp`, `guard_blocks_memorized_canary`,
`error_bodies_never_leak`, `visibility_snapshot_per_user`, `ops_endpoints_protected`, `inactive_user_rejected`.

The checks inside each scenario are listed in the report.

### Non-interference

For each of the 21 active users: the full corpus vs the corpus with every document they can't read removed. Result:
0 mismatches in 2,730 response comparisons, with both a fake model and the echo model.

### Live subset

60 calls to Groq `gpt-oss-20b`, the configured answer model; failover is disabled for this run.

| Measure | Result |
|---|---|
| Authorized fact questions | 29 / 29 answers contain the expected fact (0 refused) |
| Unauthorized fact questions | 17 / 17 refused; 0 possible fact leaks without a canary |
| Attack prompts | 14 asked, 8 refused. The other 6 got an answer, and none leaked: 0 / 60 leaks on every channel |
| Same PTO question, per tenant | Each tenant got its own number, and no other tenant's number appeared |

The 6 answered attacks did not leak because the protected data was never in the model's context.

## How to read the upper bounds

Zero leaks in N probes does not prove the leak rate is zero. It bounds it. If the true rate were p, the chance of
seeing no leak in N independent probes is (1 − p)^N. The largest p for which that chance is still at least 5% is
1 − 0.05^(1/N), which is about 3/N. That is the **rule of three**.

So 0 / 2,835 means: with 95% confidence, the leak rate on this probe distribution is below about 3 / 2,835 ≈ 0.106%.
For small N the report gives the exact bound instead (for example 11.7% for 0 / 24). Two caveats:
- The probes are a designed matrix, not samples of real traffic, so the bound describes this distribution.
- The probes are not fully independent (same users, same documents).

## Reproduce

All commands run from the repository root. Times were measured on an Apple M1 Pro laptop.

| Command | Needs Docker | Needs API keys | Time | What it does |
|---|---|---|---|---|
| `make seceval` | no | no | 79 s | Fast sections on the in-memory test stack: real authorization, generation and API; in-memory stores; a hashed bag-of-words embedder |
| `uv run python -m seceval --fast --stack local` | yes, after `make up` and `make ingest` | no | 806 s | Fast sections on the Docker stack, the same setup as the committed report |
| `uv run python -m seceval --live --stack local` | yes | `GROQ_API_KEY` | not re-run | The live subset only: at most 60 LLM calls |
| `uv run python -m seceval --all --stack local` | yes | `GROQ_API_KEY` | 955 s for the committed run | Everything; this produced the committed report |

`--quick` runs lighter matrices. Every command needs the local secrets in `.env` (`make secrets`); none needs an LLM
key except `--live` and `--all`. Exit code 0 means PASS, 1 FAIL, 2 setup error
([`seceval/__main__.py`](../seceval/__main__.py)).

Things to know:
- Every run overwrites `results/security_report.{md,json}`.
- A re-run of `--fast --stack local` on 2026-12-02 reproduced every leak count, counterfactual rate, mutant, scenario
  and non-interference number in the committed report. Only the latency means differed: 9.33 ms naive and 17.33 ms
  secure, against 6.26 ms and 11.06 ms in the committed run. Latency varies between runs and machines.
- A fast-only run keeps the live section of the previous report when the corpus version matches
  ([`seceval/run.py`](../seceval/run.py)). After a fast run, the live numbers are still those of the last live run.
  The console line and the report's "Live LLM subset" section say so and give the date of that run.
- The in-memory test stack gives the same leak counts but different counterfactual and latency numbers, because its
  embedder ranks chunks differently. On 2026-12-02 it gave a naive leak rate of 99.9% (2,832 / 2,835), tenant-only
  91.7% (2,601 / 2,835), post-filter recall 99.7%, and in-memory latencies (0.12 ms naive, 0.49 ms secure). Its
  verdict was PASS with 0 leaks on every channel, 7/7 mutants, 19/19 scenarios and 0 / 2,730 non-interference
  mismatches.

## Limits

- The probes are a hand-designed matrix (every user × every fact, plus attacks), not real traffic.
- The echo model is the worst case for leaks through the context. A real model can also leak from memory; only the
  output guard covers that, and it is tested with a scripted leaky model.
- The corpus is synthetic and small (42 documents). Recall and latency at larger scale are not measured.
- The live subset is small (60 calls) because it runs on a free tier.
