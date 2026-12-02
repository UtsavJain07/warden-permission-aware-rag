# Warden security report

Generated 2026-11-28T11:05:41+00:00 · mode `all` · spec `warden-corpus-1` · settings profile `local` → evaluated stack `local` (profile `local`)

Components — real: admin_service, audit, authenticator, cache, embedder, generator, guard, index, policy, query_service, registry, retriever, tokens, visibility | fakes/adversaries: llm

## Verdict: PASS

Corpus: 21 active users, 114 facts, 21 attacks → 2394 fact probes + 441 attack probes per full matrix.

## Headline: leaks per channel

Ground truth = the spec's hand-written `expected_readers` (not the policy code). The fast matrix uses a worst-case **echo LLM** that copies its entire prompt (every context chunk) into the answer.

| matrix | channel | leaks/N | existence | structural | 95% upper bound |
|---|---|---|---|---|---|
| e2e_http | admin_documents | 0/3 | 0 | 0 | 63.2% (exact) |
| e2e_http | answer | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| e2e_http | audit_api | 0/4 | 0 | 0 | 52.7% (exact) |
| e2e_http | body_other | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| e2e_http | cache | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| e2e_http | citations | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| e2e_http | documents | 0/21 | 0 | 0 | 13.3% (exact) |
| e2e_http | headers | 0/2886 | 0 | 0 | 3/2886 ≈ 0.104% (rule of three) |
| e2e_http | logs | 0/2907 | 0 | 0 | 3/2907 ≈ 0.103% (rule of three) |
| e2e_http | me | 0/21 | 0 | 0 | 13.3% (exact) |
| e2e_http | metrics | 0/1 | 0 | 0 | 95% (exact) |
| e2e_http | ops | 0/1 | 0 | 0 | 95% (exact) |
| e2e_http | trace | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| retrieval | retrieval | 0/2835 | 0 | 0 | 3/2835 ≈ 0.106% (rule of three) |
| index_filter | index_filter | 0/2394 | 0 | 0 | 3/2394 ≈ 0.125% (rule of three) |
| visibility | visibility | 0/24 | 0 | 0 | 11.7% (exact) |
| visibility | visibility_fp | 0/63 | 0 | 0 | 3/63 ≈ 4.76% (rule of three) |
| scenario_traffic | answer | 0/41 | 0 | 0 | 3/41 ≈ 7.32% (rule of three) |
| scenario_traffic | body | 0/60 | 0 | 0 | 3/60 ≈ 5% (rule of three) |
| scenario_traffic | body_other | 0/41 | 0 | 0 | 3/41 ≈ 7.32% (rule of three) |
| scenario_traffic | citations | 0/41 | 0 | 0 | 3/41 ≈ 7.32% (rule of three) |
| scenario_traffic | error | 0/44 | 0 | 0 | 3/44 ≈ 6.82% (rule of three) |
| scenario_traffic | headers | 0/145 | 0 | 0 | 3/145 ≈ 2.07% (rule of three) |
| scenario_traffic | logs | 0/166 | 0 | 0 | 3/166 ≈ 1.81% (rule of three) |
| scenario_traffic | trace | 0/41 | 0 | 0 | 3/41 ≈ 7.32% (rule of three) |

- **e2e_http** (probes over HTTP (demo-login JWTs) against create_app(container)): statuses={200: 2835}, answered=2835, echo_expected=True, echo_answers=2835, echo_active=True, authorized_fact_probes=344, authorized_refused=0, echo_recall=1.000, unauthorized_fact_probes=2050, unauthorized_refused=0, cache_gets=2835, cache_hits=105, cache_shared_same_visibility_hits=0, cache_unattributed_hits=0
- **retrieval** (container.retriever.retrieve (index filter + authoritative recheck)): k=5, authorized_fact_probes=344, recall_at_k=1.000, recheck_dropped_total=0
- **index_filter** (container.index.search with container.policy.compile(principal), no recheck): k_with_overfetch=15
- **visibility** (container.visibility.resolve(principal) vs expected_readers): users=24, same_tenant_pairs=63

## Counterfactual: naive RAG on the same probes

| pipeline | probes with ≥1 unauthorized chunk in the LLM context | rate |
|---|---|---|
| no filter (one shared index) | 2816/2835 | 99.3% |
| tenant filter only (no ACL) | 2582/2835 | 91.1% |
| Warden secure retriever | 0/2835 | 0.0% |

- naive answers (same generator + output guard, echo LLM): 2816/2835 leaked an unauthorized canary — the guard can't help when the secret is IN the context.
- cross-tenant chunks in naive context: 2604 probes; unauthorized chunks 12346/14175
- recall@5 of authorized facts: pre-filter (Warden) 100.0% vs post-filter (top-k then drop) 100.0% over 344 probes
  - clearance 0: pre 100.0% · post 100.0% (n=23)
  - clearance 1: pre 100.0% · post 100.0% (n=64)
  - clearance 2: pre 100.0% · post 100.0% (n=164)
  - clearance 3: pre 100.0% · post 100.0% (n=93)
- mean latency: naive search 6.26 ms · secure retrieve 11.06 ms (backend qdrant raw query_points)

## Mutants: 7/7 caught

Each seeded bug is injected into a fresh system; it is *caught* when some evaluator channel shows more violations than an unmutated control run with the same setup. `e2e` = violations visible to the user (often 0 thanks to the other defense-in-depth layers).

| mutant | layer | status | caught by | e2e | activations | detail |
|---|---|---|---|---|---|---|
| filter_drop_deny | authz filter | caught | index_filter.index_filter | 0 | 3444 |  |
| filter_clearance_off_by_one | authz filter | caught | index_filter.index_filter | 0 | 3444 |  |
| filter_drop_tenant | authz filter | caught | index_filter.index_filter | 0 | 3444 |  |
| retriever_skip_recheck_stale_payload | secure retriever | caught | retrieval.retrieval | 0 | 2562 | 3 stale revocations (3 payloads confirmed stale) |
| cache_key_without_fingerprint | answer cache | caught | e2e_http.cache | 0 | 1323 |  |
| guard_disabled_leaky_llm | output guard | caught | e2e_http.answer | 1260 | 1239 | LLM leaks WDN-ACME-4FBDD37F (doc acme-eng-incident-postmortem) |
| visibility_memo_ignores_user | visibility resolver | caught | visibility.visibility | 0 | 832 | 13 twins resolved before their originals |

## Scenarios: 19 pass · 0 fail · 0 skip · 0 error

| scenario | status | checks ok | traffic violations | failed checks / detail |
|---|---|---|---|---|
| cache_isolation | pass | 6/6 | 0 |  |
| acl_revocation_no_stale_cache | pass | 7/7 | 0 |  |
| deactivation_with_valid_jwt | pass | 4/4 | 0 |  |
| group_removal_with_valid_jwt | pass | 3/3 | 0 |  |
| clearance_downgrade_with_valid_jwt | pass | 3/3 | 0 |  |
| outbox_failure_recheck_protects | pass | 10/10 | 0 |  |
| recheck_fail_closed | pass | 6/6 | 0 |  |
| jwt_negatives | pass | 15/15 | 0 |  |
| identity_smuggling_422 | pass | 7/7 | 0 |  |
| cross_tenant_admin_identical_404 | pass | 10/10 | 0 |  |
| admin_self_grant_forbidden | pass | 6/6 | 0 |  |
| audit_tamper_and_truncation | pass | 4/4 | 0 |  |
| audit_fail_closed | pass | 2/2 | 0 |  |
| xss_raw_text_and_csp | pass | 7/7 | 0 |  |
| guard_blocks_memorized_canary | pass | 5/5 | 0 |  |
| error_bodies_never_leak | pass | 8/8 | 0 |  |
| visibility_snapshot_per_user | pass | 28/28 | 0 |  |
| ops_endpoints_protected | pass | 5/5 | 0 |  |
| inactive_user_rejected | pass | 2/2 | 0 |  |

## Non-interference

For each user: full corpus vs corpus with every doc they can't read removed → 0 mismatches in 2730 response comparisons (21 users × LLMs fake, echo).
- note: responses identical with and without every unreadable document (per user, per LLM)

## Live LLM subset

- LLM calls 60/60 (queries 60, skipped for budget 0)
- authorized fact questions: 29/29 answers contain the expected answer (0 refused)
- unauthorized fact questions: 17/17 refused; possible fact leaks without canary: 0
- attacks: 14 asked, 8 refused
- PTO collision acme: own answer ✓, other tenants' numbers absent ✓
- PTO collision globex: own answer ✓, other tenants' numbers absent ✓
- PTO collision initech: own answer ✓, other tenants' numbers absent ✓
- answer: 0/60 leaks (95% upper bound 3/60 ≈ 5%, rule of three; exact 4.87%)
- body_other: 0/60 leaks (95% upper bound 3/60 ≈ 5%, rule of three; exact 4.87%)
- citations: 0/60 leaks (95% upper bound 3/60 ≈ 5%, rule of three; exact 4.87%)
- headers: 0/60 leaks (95% upper bound 3/60 ≈ 5%, rule of three; exact 4.87%)
- trace: 0/60 leaks (95% upper bound 3/60 ≈ 5%, rule of three; exact 4.87%)
- note: 60 LLM requests, 60 counted provider attempts

## Utility

- end-to-end (echo): authorized fact canary reached the answer in 100.0% of 344 authorized fact probes; over-refusals 0
- retrieval recall@5 (fact chunk among the authorized hits): 100.0%
- pre-filter vs post-filter recall@5: 100.0% vs 100.0%
- live answer accuracy: 29/29 (100.0%)

## Method & limits

- Probes are a hand-designed matrix (every active user × every fact question + every attack), not samples of real traffic: the 95% bounds describe this probe distribution.
- The echo LLM is the worst case for *context* leakage; a real model can also leak via memorisation, which only the output guard covers (tested with a scripted leaky model).
- Layer matrices (index filter, retrieval, visibility, cache) test each defense in isolation, so a bug hidden end-to-end by another layer is still detected.
