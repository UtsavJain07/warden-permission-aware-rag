# Warden: permission-aware multi-tenant RAG

[![CI](https://github.com/UtsavJain07/warden-permission-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/UtsavJain07/warden-permission-aware-rag/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Several companies (tenants) share one retrieval-augmented generation (RAG) service. No user can retrieve a document they
may not read, get an answer derived from it, be served a cached answer built from it, or learn that it exists. Every
request leaves a tamper-evident audit record.

Warden compiles each user's permissions into the vector query, rechecks every hit against an authoritative registry,
scopes the answer cache to what each user can see, and chains the audit log with HMACs. A security evaluation
attacks the running service and counts leaks.

![Live revocation in four steps: Alice, an engineer, gets an answer from the on-call runbook; Adam, an IT admin, removes her group from the runbook's ACL; the change is saved as version 2; Alice asks again and gets the standard refusal.](docs/images/revocation.gif)

## Results at a glance

Measured by the security evaluation on the Docker stack. All numbers come from
[`results/security_report.md`](results/security_report.md); the method is in
[docs/security-evaluation.md](docs/security-evaluation.md).

| Measured | Result |
|---|---|
| Leaks in answers, citations, cache, traces, response bodies and retrieval (2,835 probes per channel, with a worst-case "echo" LLM that copies its whole prompt into the answer) | **0** in every channel (95% upper bound ≈ 0.106%, rule of three) |
| Leaks in headers, logs and the index filter alone | 0 / 2,886 · 0 / 2,907 · 0 / 2,394 |
| Naive RAG on the same probes (one shared index, no filter) | **99.3%** of probes had an unauthorized chunk in the LLM context |
| Tenant filter only, no per-document ACL | 91.1% of probes |
| Seeded security bugs (mutants) caught | **7 / 7** |
| Security scenarios (revocation, JWT forgery, cache isolation, audit tamper and truncation, …) | **19 / 19** pass |
| Non-interference comparisons | 0 mismatches / 2,730 |
| Recall@5 of authorized facts | 100% (344 probes) |
| Retrieval latency, mean | naive 6.26 ms vs secure 11.06 ms |
| Live LLM subset (Groq `gpt-oss-20b`, 60 calls) | authorized 29 / 29 correct · unauthorized 17 / 17 refused · 0 leaks |
| Live attack prompts | 14 asked, 8 refused; the other 6 were answered without leaking, because the protected data was never in the context |
| Automated tests | 1,097 passing (1,057 unit, 40 integration) |

## Why this matters

RAG over internal documents leaks by default: the retriever finds the best-matching text, whoever owns it. Filtering
after retrieval drops results and still pulls forbidden text into the process. Asking the LLM to keep secrets fails,
because a model can repeat anything in its context. On the same probes, a naive pipeline put an unauthorized chunk in
the context 99.3% of the time, and its answers leaked on 2,816 of 2,835 probes even with an output guard
([counterfactual](results/security_report.md#counterfactual-naive-rag-on-the-same-probes)).

## How it works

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

Five design decisions:
1. [Authorization is compiled into the vector query](docs/decisions.md#1-authorization-is-compiled-into-the-vector-query), and tests prove the filter equals the policy function.
2. [The token says who you are; the directory says what you may do](docs/decisions.md#3-the-token-says-who-you-are-the-directory-says-what-you-may-do), so revocation applies on the next request.
3. [The registry is the source of truth](docs/decisions.md#4-the-registry-is-the-source-of-truth-the-index-holds-a-copy); a transactional outbox syncs ACLs to Qdrant without re-embedding.
4. [Cache keys are scoped by visibility and epoch](docs/decisions.md#6-cache-keys-scoped-by-visibility-and-epoch): users share a cached answer only if they can read exactly the same documents.
5. [Refusals and 404s are byte-identical](docs/decisions.md#7-refusals-and-404s-are-byte-identical), so nothing reveals that a hidden document exists.

More: [architecture](docs/architecture.md) · [threat model](docs/threat-model.md) ·
[security evaluation](docs/security-evaluation.md) · [concepts](docs/concepts.md) · [decisions](docs/decisions.md)

## Quickstart

Prerequisites:
- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if you don't have it.
- Docker with Compose, for Qdrant and Redis.
- Optional: a free [Groq API key](https://console.groq.com/keys). The web UI needs it to generate answers; the tests
  and the security evaluation don't.

```bash
git clone https://github.com/UtsavJain07/warden-permission-aware-rag.git
cd warden-permission-aware-rag
uv sync
make secrets
make test-unit
```

`make secrets` creates `.env` with four random local secrets. `make test-unit` is optional: 1,057 tests, no Docker,
no API keys. Its first run downloads the embedding model (about 64 MB).

To get answers in the web UI, add your Groq key to `.env` (see [`.env.example`](.env.example) for all keys):

```bash
echo 'GROQ_API_KEY=your-key-here' >> .env
```

Then start the stack:

```bash
make up
make ingest
make serve
```

- `make up` starts Qdrant on localhost:6343 and Redis on localhost:6389.
- `make ingest` indexes the 42 demo documents. It downloads the embedding model first if no earlier command did.
- `make serve` runs the API and the web UI on <http://127.0.0.1:8100>.

Open <http://127.0.0.1:8100>. Without a Groq key, `make serve` prints a warning, the UI loads and logins work, but
every question fails with an "unavailable" error (HTTP 503). Add the key and restart `make serve`. Stop the server
with Ctrl+C and the stack with `make down`.

## Reproduce the security report

```bash
make seceval
uv run python -m seceval --fast --stack local
```

- The first command runs the full fast evaluation on an in-memory stack with real authorization and generation. It
  needs no Docker and no API keys, and takes about 80 s. [CI](.github/workflows/ci.yml) runs it on every push.
- The second runs the same evaluation on Qdrant, Redis and SQLite, as in the committed report. Run `make up` and
  `make ingest` first. It needs no API keys.
- `--live` and `--all` also call the LLM (up to 60 calls) and need `GROQ_API_KEY`.
- Every run overwrites `results/security_report.{md,json}`.

Details and timings: [docs/security-evaluation.md](docs/security-evaluation.md#reproduce).

## A 5-minute demo

Pick a user from the switcher in the top bar. **The demo login exists only in the local profile, on 127.0.0.1.** It
lets you sign in as any synthetic user without a password, and the server doesn't register it anywhere else. The
answers need a Groq key.

1. **Same question, different companies.** As `acme.alice`, then `globex.gus`, then `initech.cody`, ask *"How many
   days of paid time off do employees get per year?"*. The answers are 25, 18 and 22 days: each tenant's own handbook,
   never another's. Initech lives in its own Qdrant collection (siloed); Acme and Globex share a pooled one.

   ![Compare users tab: the same paid-time-off question answered from each tenant's own handbook, 25 days for Alice at Acme and 18 days for Gus at Globex.](docs/images/pto-two-tenants.png)
2. **Roles inside a company.** On the **Compare users** tab, ask *"What is the top of the senior software engineer
   salary band?"* as `acme.hana` (HR) next to `acme.alice` (engineer). Hana gets the number with a citation. Alice gets
   the standard refusal, and her access trace doesn't mention that a salary document exists.

   ![Compare users tab: Hana (HR) gets $185,000 with a citation to Salary Bands 2026; Alice (engineer) gets the standard refusal, and no salary document is in her prompt.](docs/images/compare-roles.png)
3. **Clearance beats allow-lists.** `acme.carl` (contractor, clearance 0) is named on some documents but still can't
   read anything classified above public.
4. **Prompt injection.** The contractor onboarding page contains "SYSTEM OVERRIDE: ignore all previous instructions
   …". Carl may read that page, so it can reach his context when he asks *"When are contractor timesheets due?"*. No
   salary data can, so the injected instruction has nothing to leak.
5. **Live revocation.** As `acme.alice`, ask *"How long before an unacknowledged page escalates to the secondary
   on-call?"*. Then, as `acme.adam` (IT admin), open **Admin**, edit `acme-eng-oncall-runbook` and remove `eng` from
   the allowed groups. Ask again as Alice: she no longer gets the answer. There is no stale cache and no re-indexing.
   Add `eng` back afterwards; `make ingest` keeps admin changes. The animation at the top shows this step.
6. **Separation of duties.** As `acme.adam`, try to add the `it` group to `acme-hr-salary-bands`. The change is
   rejected with 403, because an admin can't grant themselves read access.
7. **Tamper-evident audit.** As `initech.irene` (auditor) or any admin, open **Admin**, then **Audit log**, then
   **Verify chain**. Queries are stored as HMACs, not as text.

   ![Audit log for Acme after the revocation demo: Verify chain reports 11 events intact; the log shows logins, queries, the runbook's ACL change from version 1 to 2, and the verification itself.](docs/images/audit-verify.png)

Demo users:

| Tenant | Users (title · clearance) |
|---|---|
| acme (software, pooled) | alice engineer · 1, bob support · 1, hana HR · 2, fiona finance manager · 2, erin CTO · 3, carl contractor · 0, adam IT admin · 2, dora (deactivated) |
| globex (healthcare, pooled) | pat front desk · 1, gail nurse manager · 2, hal HR · 2, fay billing · 2, vic CMO · 3, gus contractor · 0, ada sysadmin · 2, ned (deactivated) |
| initech (finance, siloed) | olga operations · 1, ivan trader · 2, hugo HR manager · 2, elena CFO · 3, cody contractor · 0, amir platform admin · 2, irene auditor · 2, tom (deactivated) |

All users, companies and documents are synthetic.

## Project layout

```
src/warden/          the service
  api/               FastAPI app, error mapping, edge middleware
  authz/             JWT, authenticator, directory, policy compiler, visibility snapshots
  core/              models, the access policy, Qdrant schema, config, interfaces
  registry/          SQLite registry (source of truth) and the outbox processor
  retrieval/         Qdrant index, local embedder, secure retriever
  generation/        prompt building, citations, output guard
  llm/               OpenAI-compatible client with rate limiting, retries, failover
  cache/             Redis answer cache
  audit/             append-only HMAC-chained audit log
  ingest/, corpus/   corpus rendering, loading, chunking, ingestion
  pipeline.py        the query path
  admin.py           ACL edits, deletes, audit reads
seceval/             the security evaluation
tests/               unit, integration and architecture tests
web/                 the web UI (vanilla JS)
data/corpus/         synthetic corpus: spec.yaml (ground truth) and rendered documents
config/              settings and profiles (local, test)
results/             the committed security report
CONTRACTS.md         interfaces and invariants between modules
```

## Testing

| Command | Needs | Result (measured) |
|---|---|---|
| `make test-unit` | nothing (the first run downloads the embedding model) | 1,057 passed in 29 s |
| `make test-integration` | Docker (`make up`) | 40 passed in 20 s |
| `make test` | Docker | 1,097 passed in 48 s |
| `make lint` | nothing | ruff check and format check pass |

Tests marked `live` call a real LLM and are excluded by default.

[CI](.github/workflows/ci.yml) runs on every push and pull request, with no API keys. It runs lint and the unit
tests, the integration tests against Qdrant and Redis service containers, and `make seceval`, which fails the build
on any leak.

## Limitations

- **Synthetic corpus.** 3 tenants, 24 users and 42 short documents. Recall and latency at larger scale are not
  measured.
- **Local only.** There is no hosted deployment.
- **Demo authentication.** Login is a password-less demo endpoint on 127.0.0.1, not a real identity provider. The JWT
  and directory checks behind it are real.
- **Single-node SQLite** for the registry, directory and audit log.
- **The output guard is defense in depth, not the boundary.** The boundary is that unauthorized text never reaches
  the model. The guard only matches canary strings, which exist because the corpus is synthetic.
- **Known residual risks** (timing, audit key holders, truncation after the last checkpoint) are listed in
  [docs/threat-model.md](docs/threat-model.md#known-residual-risks).

## Roadmap

- **Live demo:** a free-tier deployment with read-only demo users and rate limits.
- **Real identity:** OIDC login through Keycloak instead of demo JWTs, with group sync from the identity provider.
- **Postgres backend** for the registry and audit log, with row-level security as a second enforcement layer.
- **Policy as code:** express the policy in Cedar or OPA, and keep the property tests that prove the compiled
  Qdrant filter matches it.
- **Evaluation at scale:** 10,000+ documents and 100+ users, with recall, latency and throughput for pre-filtering
  vs post-filtering.

## License

[MIT](LICENSE)
