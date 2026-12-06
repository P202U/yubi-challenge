# VoiceNet — Yubi Engineering Challenge

**Candidate:** Piyush Upadhyay · **College:** VIT Bhopal University · **Roll:** 23BAI10103
**Repo:** [\[GITHUB_REPO_URL\]](https://github.com/P202U/yubi-challenge) · **Commit:** [COMMIT_HASH]

## 1. Problem Definition

Voice agents handle regulated disclosures, consent, financial advice, and medical guidance, but a transcript is not an audit trail. Teams need reproducible records of what was said, the policy outcome, violations, alerts, and failures. Decisions must fail closed: uncertainty or unavailability must never turn a violation into an allow.

## 2. Solution Approach with Use Case

VoiceNet is a deterministic policy, privacy, and audit layer exposed as a FastAPI service. A voice platform POSTs turns to `/events`; VoiceNet validates each, evaluates versioned policies and an offline semantic evaluator, enforces invariants, and commits the event, decision, violations, alerts, and policy provenance in one transaction. Compliance teams read `/reports/compliance`; operators use `/metrics` and `/health`. The evaluator is fully offline with no paid dependency.

## 3. User Interface Design wherever applicable

`POST /events` returns `201` with action, risk score, policy version, violation/alert ids, and semantic summary, or a precise error. `GET /health` reports database status plus semantic readiness and timeout. `GET /reports/compliance` returns policy provenance, totals, violations, and failures; `GET /metrics` exposes Prometheus data.

## 4. System Architecture and Technical Approach

Middleware caps bodies at 1 MiB; Pydantic validates 20,000-character transcripts and timezone-aware timestamps. The versioned `PolicyRegistry` produces deterministic decisions with a canonical SHA-256 config hash. The semantic evaluator separates heuristics from verified facts and only escalates. SQLAlchemy 2 with psycopg 3 commits event, evaluation, violations, alerts, and policy version atomically; failure records use an independent transaction. `InvariantEngine` checks pre- and post-commit. Docker pins `python:3.12.16-slim-trixie` and `uv:0.13.6`, installs from `pyproject.toml`/`uv.lock`, and defaults to SQLite so `docker run -p 8000:8000 voicenet` works immediately. PostgreSQL is the production store.

## 5. Invariants, Concurrency and Edge Conditions

The engine enforces INV-01 through INV-10: unique audits, validated payloads, policy provenance, hard-violation precedence, durable failures, concurrent consistency, alert origins, replay determinism, rollback completeness, and semantic fail-closed behavior. Duplicate `event_id` returns `409` before evaluation, even for conflicting content; concurrent duplicates produce exactly one event and evaluation. A failed transaction leaves no partial state and writes a durable failure; post-commit verification reads one snapshot. Adversarial tests cover prompt overrides, injected decisions, Unicode and zero-width text, negated triggers, oversized payloads, bad timestamps, and malformed JSON. PostgreSQL tests cover threaded duplicates, concurrent ingestion, rollback, database errors, and restarts.

## 6. Empirical Benchmarks and Performance Metrics

Measured 2026-12-06 on AMD Ryzen 5 5625U (6 cores/12 threads), 15,319 MB RAM, Arch Linux 7.2.15, Python 3.12.15, PostgreSQL 18.7, four uvicorn processes, 16 client threads. The seed-42 benchmark made exactly 100,000 HTTP submissions in 294.7 s: **339.32 events/s overall**, 93,000 committed, 6,000 deduplicated `409`, zero unexpected responses.

| Scenario | Events | Events/s | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 60,000 | 333.80 | 50.39 | 67.51 | 79.03 |
| Burst | 20,000 | 329.04 | 95.19 | 120.67 | 145.55 |
| Concurrent | 10,000 | 352.74 | 48.12 | 63.34 | 72.52 |
| Duplicate-heavy | 8,000 | 717.61 | 15.88 | 55.89 | 65.07 |
| Semantic timeout | 1,000 | 244.93 | 51.16 | 122.83 | 158.79 |
| Simulated DB failure | 1,000 | 313.90 | 39.04 | 105.47 | 147.68 |

Peak combined RSS was 640.51 MB (server 399.04, client 245.46); CPU was 1,421.84 s, 482.46% of one core (40.21% of 12 CPUs). PostgreSQL ended with 93,200 events, 20,976 violations/alerts, and 2,000 failures. Raw output is in `tests/performance/results_100k.json`; no numbers are estimated.

## 7. Trade-off Analysis and Scalability Limits

Synchronous SQLAlchemy keeps transactions auditable but commits one event per transaction, bounding throughput by round trips and durability. The offline evaluator is free but less nuanced than a hosted LLM. Auto-created schema is not migration management, and multi-worker `/metrics` is per process. SQLite cannot validate PostgreSQL locking; the PostgreSQL suite does. At 10x throughput (about 3,400 events/s), commits and connections dominate: mitigations include PgBouncer, partitioned audit tables, batched ingestion, read replicas, and a horizontally scaled stateless tier. This laptop measurement is not a capacity claim.

## 8. AI Assistance Audit Log

OpenCode with DeepSeek V4.1 Flash Free generated initial slices: models, policy registry, semantic pipeline, repository, routes, and baseline tests. Freebuff with DeepSeek V4.1 Flash produced PostgreSQL tests, the 100k benchmark, Docker, docs, and final verification. All code was reviewed, executed, and corrected; no benchmark numbers, hashes, or candidate details were fabricated.

A real defect surfaced during benchmarking: the sampler assigned `threading.Event()` to `self._stop`, shadowing `Thread._stop`, so `join()` raised `TypeError: 'Event' object is not callable`. Renaming it to `_stop_event` fixed it. Replaying an existing `event_id` with conflicting content also returned `500 INV-08` instead of `409`; an early id check fixed it. Both are covered by tests.
