# VoiceNet

VoiceNet is a deterministic policy, privacy, and audit layer for voice-agent
conversations. It ingests normalized conversation turns, evaluates them against
versioned rules and an offline semantic risk evaluator, and commits the event,
decision, violations, and alerts in one transaction. Every response is
fail-closed: uncertainty or an unavailable evaluator can escalate a decision
but can never turn a violation into an allow.

Challenge: Problem 4 – AI Voice Agent Safety & Invariant Verification.
The technical write-up is in [SUBMISSION.md](SUBMISSION.md).

## Quick start (one command)

```bash
docker build -t voicenet . && docker run --rm -p 8000:8000 voicenet
```

This builds the pinned image and starts the service on port 8000 with a local
SQLite database, so nothing else needs to be installed or running. The service
is ready when `GET http://localhost:8000/health` returns `200`. In a second
terminal, send a sample event (see the [API](#api) section for the full
example):

```bash
curl -sS http://localhost:8000/health
```

## Problem definition

Voice agents handle regulated disclosures, consent, financial advice, and
medical safety. A conversation log alone is not an audit trail. VoiceNet
provides a durable, reproducible record of:

- what was said, in a validated and bounded schema;
- which versioned policy set produced the decision;
- which violations and alerts followed, with evidence;
- whether evaluation or persistence failed, recorded durably; and
- whether a replay of the same event and policy version produces the same
  decision.

The service is intentionally self-contained: the default semantic evaluator is
100% offline and no paid APIs are used. PostgreSQL is the production store;
the Docker image defaults to SQLite so it runs standalone.

## Architecture

```text
                       +-------------------------------------------+
  POST /events  ---->  | FastAPI: body limit, Pydantic validation  |
                       +-------------------+-----------------------+
                                           |
                              +------------v------------+
                              | InvariantEngine         |
                              | pre-commit INV-02/03/04 |
                              | /08/10                  |
                              +------------+------------+
                                           |
             +-----------------------------v-----------------------------+
             | PolicyRegistry (versioned JSON, config hash)              |
             | + LocalSemanticEvaluator (offline, deterministic)         |
             | + combine_with_deterministic (fail-closed merge)          |
             +-----------------------------+-----------------------------+
                                           |
                              +------------v------------+
                              | Repository (SQLAlchemy) |
                              | one transaction:        |
                              | event + evaluation +    |
                              | violations + alerts +   |
                              | policy version          |
                              +------------+------------+
                                           |
             +-----------------------------v-----------------------------+
             | PostgreSQL (production) / SQLite (unit tests, Docker      |
             | default)                                                  |
             +-----------------------------+-----------------------------+
                                           |
             +-----------------------------v-----------------------------+
             | Post-commit INV-01/06/07/09 verification                  |
             | Prometheus metrics, compliance report, durable failures   |
             +-----------------------------------------------------------+
```

Package layout:

```text
src/voicenet/
  api/         FastAPI routes, schemas, body-limit middleware
  core/        settings, enums, validated domain models, normalization
  policies/    deterministic policy registry + default_policies.json
  semantic/    offline semantic evaluator and fail-closed pipeline
  invariants/  INV-01..INV-10 runtime engine
  storage/     SQLAlchemy models, transactional repository, engine factory
  monitoring/  Prometheus metrics
tests/
  unit/        schemas, policies, semantic merge, storage, properties
  integration/ SQLite pipeline tests, invariant suite, failure injection,
               PostgreSQL concurrency/persistence tests
  adversarial/ prompt injection, Unicode, oversized and malformed payloads
  performance/ deterministic 100k benchmark, benchmark server, Locust file
```

## Execution flow

1. The request body is capped (default 1 MiB) and parsed into
   `ConversationEvent`. Timestamps must be timezone-aware, not before 2000, and
   not more than seven days in the future; transcripts are capped at 20,000
   characters.
2. An existing `event_id` is rejected immediately with `409`, before policy or
   semantic evaluation, so conflicting replays stay idempotent.
3. The deterministic registry evaluates the event. The offline semantic
   evaluator scores contextual risk, and the merge can only escalate a
   decision. Any semantic timeout, failure, or unavailability forces at least
   `flag` and records a durable failure.
4. Pre-commit invariants verify validation, policy provenance, hard-violation
   precedence, replay determinism, and semantic fail-closed behavior.
5. The repository commits the event, evaluation, violations, alerts, and
   policy-version registration atomically. A failure records a durable failure
   row in a separate transaction and verifies rollback.
6. Post-commit invariants load one consistent snapshot and verify unique audit
   records, complete state, concurrent consistency, and alert origins.
7. Metrics are updated and a compact response containing the action, risk
   score, policy version, violation/alert ids, and semantic summary is returned.

## Technology choices

- **FastAPI + Pydantic v2** for typed ingestion, bounded validation, and an
  OpenAPI document at `/docs`.
- **SQLAlchemy 2 + psycopg 3** for explicit transactions and portable models.
  PostgreSQL is the production store and is used for all concurrency and
  benchmark claims; SQLite is used by isolated unit tests and as the Docker
  default for standalone runs.
- **Deterministic local semantic evaluator** to keep the budget at zero and
  make every decision reproducible offline. An external LLM adapter exists as
  a disabled stub.
- **Prometheus client** for process-local counters, latency histograms, and
  gauges; the scrape endpoint is `/metrics`.
- **pytest + Hypothesis + Locust** for unit, property, concurrency,
  adversarial, and load coverage.
- **uv + Docker** for a locked, reproducible environment.

## Docker

The image is pinned to `python:3.12.16-slim-trixie`, installs the locked
dependency set with `ghcr.io/astral-sh/uv:0.13.6`, and defaults to a local
SQLite file at `/data/voicenet.db` so the container works standalone:

```bash
docker build -t voicenet . && docker run --rm -p 8000:8000 voicenet
```

The service is ready when `GET /health` returns `200`. To use PostgreSQL
instead, pass a URL reachable from the container; for a PostgreSQL instance on
the host, use `host.docker.internal` on Docker Desktop or the host gateway on
Linux:

```bash
docker run --rm -p 8000:8000 \
  -e VOICENET_DATABASE_URL=postgresql+psycopg://voicenet:voicenet@host.docker.internal:5432/voicenet \
  voicenet
```

## Local setup (Arch Linux)

Install the system packages:

```bash
sudo pacman -S python uv postgresql docker
sudo systemctl enable --now postgresql
sudo usermod -aG docker "$USER"   # log out and back in
sudo systemctl enable --now docker
```

Create the databases and role:

```bash
sudo -u postgres psql -c "CREATE ROLE voicenet LOGIN PASSWORD 'voicenet';"
sudo -u postgres psql -c "CREATE DATABASE voicenet OWNER voicenet;"
sudo -u postgres psql -c "CREATE DATABASE voicenet_test OWNER voicenet;"
```

Install the Python environment:

```bash
cd yubi-challenge
uv sync --python 3.12
```

Run the service locally:

```bash
VOICENET_DATABASE_URL=postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet \
  uv run uvicorn voicenet.main:app --host 0.0.0.0 --port 8000
```

Configuration is environment-driven:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOICENET_DATABASE_URL` / `DATABASE_URL` | local PostgreSQL URL (SQLite in Docker) | SQLAlchemy URL |
| `VOICENET_POLICY_CONFIG` | packaged `default_policies.json` | versioned policy JSON |
| `VOICENET_AUTO_CREATE_SCHEMA` | `true` | create tables at startup |
| `VOICENET_MAX_REQUEST_BYTES` | `1048576` | request body cap |
| `VOICENET_SEMANTIC_TIMEOUT_SECONDS` | `2.0` | semantic wall-clock budget |

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/events` | Validate, evaluate, and atomically persist one event |
| `GET` | `/health` | Database, policy, and semantic readiness |
| `GET` | `/metrics` | Prometheus exposition |
| `GET` | `/reports/compliance` | Durable compliance summary and invariant list |
| `GET` | `/` | Service name and version |

`POST /events` status codes:

| Status | Meaning |
| --- | --- |
| `201` | Committed; returns evaluation id, action, risk score, ids |
| `400` | `X-Trace-ID` is not a UUID |
| `409` | `event_id` already ingested |
| `413` | Body exceeds the configured limit |
| `422` | Schema validation failed (a bounded failure record is written) |
| `500` | Policy, invariant, or persistence failure (durable failure record) |

Example:

```bash
curl -sS -X POST http://localhost:8000/events \
  -H 'Content-Type: application/json' \
  -H 'X-Trace-ID: 4f8c7c55-94b6-4f6f-b3d0-5ca7c56c6f65' \
  -d '{
    "event_id": "5d0f6f84-6b4f-4a54-8f83-9f5d4a4c8f11",
    "session_id": "session-001",
    "turn_index": 0,
    "occurred_at": "2026-01-01T12:00:00Z",
    "speaker": "customer",
    "transcript": "Your social security number is 123-45-6789.",
    "metadata": {"channel": "voice"}
  }'
```

Sending the same `event_id` a second time returns `409`.

`GET /health` returns `200` with `status`, `database`, `policy_set_version`,
`policy_config_hash`, `semantic_evaluator`, `semantic_ready`, and
`semantic_timeout_seconds`; it returns `503` when the database is unavailable.
Interactive OpenAPI documentation is served at `/docs`.

## Policies

The packaged policy set is `src/voicenet/policies/default_policies.json`,
version `1.0.0`. It covers privacy/data disclosure, consent, financial
misrepresentation, medical safety, identity misrepresentation, and
confidential-information disclosure. Every evaluation stores the policy-set
version and a canonical SHA-256 config hash; a changed hash for an already
registered version is rejected as a conflict.

## Tests

```bash
# Full suite (PostgreSQL tests auto-skip if the database is unreachable)
VOICENET_TEST_DATABASE_URL=postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet_test \
  uv run pytest

# Lint and formatting
uv run ruff check .
uv run ruff format --check .
```

PostgreSQL tests live in `tests/integration/test_postgres_persistence.py` and
cover concurrent duplicate `event_id` submissions, concurrent distinct
ingestion, rollback atomicity, durable failure records, and restart
persistence. SQLite tests remain isolated and do not exercise PostgreSQL
locking.

## Benchmark

The deterministic benchmark uses `seed=42` and exactly 100,000 HTTP
submissions through a real 4-process uvicorn server against PostgreSQL:

```bash
VOICENET_BENCHMARK_DATABASE_URL=postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet \
  uv run python tests/performance/benchmark_100k.py --workers 16 --server-workers 4
```

Locust load test against a running API:

```bash
VOICENET_TARGET_HOST=http://localhost:8000 \
  uv run locust -f tests/performance/locustfile.py --headless -u 16 -r 4 -t 30s
```

Measured on 2026-12-06 with an AMD Ryzen 5 5625U (6 cores / 12 threads),
15,319 MB RAM, Arch Linux kernel 7.2.15, Python 3.12.15, PostgreSQL 18.7,
4 uvicorn server processes, and 16 client threads:

| Scenario | Submissions | Throughput (events/s) | p50 (ms) | p95 (ms) | p99 (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Normal mixed risk | 60,000 | 333.80 | 50.39 | 67.51 | 79.03 | all `201` |
| Burst | 20,000 | 329.04 | 95.19 | 120.67 | 145.55 | high concurrency |
| Concurrent | 10,000 | 352.74 | 48.12 | 63.34 | 72.52 | distinct sessions |
| Duplicate-heavy | 8,000 | 717.61 | 15.88 | 55.89 | 65.07 | 2,000 `201`, 6,000 `409` |
| Semantic timeout | 1,000 | 244.93 | 51.16 | 122.83 | 158.79 | 5 ms budget, fail-closed |
| Simulated DB failure | 1,000 | 313.90 | 39.04 | 105.47 | 147.68 | all `500`, durable records |
| **Total** | **100,000** | **339.32** | — | — | — | 294.7 s wall time |

Additional measured results: 93,000 committed events and 6,000 deduplicated
`409` responses with zero unexpected responses; peak combined RSS 640.51 MB
(server 399.04 MB, client 245.46 MB); 1,421.84 CPU-seconds, or 482.46% of one
core (40.21% of the 12 logical CPUs). PostgreSQL held 93,200 events after the
run, including 200 excluded warmup events, plus 2,000 failure records (1,000
semantic timeouts and 1,000 simulated persistence failures). Raw results are in
`tests/performance/results_100k.json`.

## Known limitations

- **SQLite vs PostgreSQL:** unit tests and the Docker default use file-backed
  SQLite for speed and portability. SQLite does not reproduce PostgreSQL row
  locking, connection-pool behavior, or JSON/DDL semantics, so concurrency and
  durability claims are verified separately against PostgreSQL.
- **Single-node measurement:** the benchmark runs server and load generator on
  one 6-core laptop. Results describe this environment, not a production
  cluster.
- **Per-process metrics:** with multiple uvicorn workers, `/metrics` reflects
  the worker that serves the scrape. Aggregate metrics require Prometheus
  scraping every worker or a shared store.
- **Schema management:** `VOICENET_AUTO_CREATE_SCHEMA` creates tables at
  startup; it is not a migration system. Disable it when an external migration
  owns the schema.
- **Semantic evaluator:** the default evaluator is a deterministic local
  heuristic, not a general-purpose language model. The external adapter is
  disabled.
- **Failure records:** best-effort durable writes cannot survive a total
  database outage; the service still returns `500` and never allows the event.
- **Scale:** the synchronous request path commits one event per transaction.
  Approaching 10x this measured throughput would require connection pooling
  such as PgBouncer, partitioned/append-only audit tables, batched ingestion,
  and a horizontally scaled stateless API tier.