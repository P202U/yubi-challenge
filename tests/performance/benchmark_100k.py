"""Deterministic 100,000-event PostgreSQL benchmark.

Run against a local PostgreSQL database::

    VOICENET_BENCHMARK_DATABASE_URL=postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet_test
    uv run python tests/performance/benchmark_100k.py

The harness launches a real multi-process uvicorn server and drives it with
pooled HTTP clients. A fixed seed generates every event. Scenarios that need
fault injection (semantic timeout, simulated database failure) restart the
server with a benchmark-only lifespan wrapper; production code has no test
hooks. All reported numbers are measured, never estimated.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import resource
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from sqlalchemy import text

from voicenet.policies.registry import PolicyRegistry
from voicenet.storage.engine import create_db_engine
from voicenet.storage.repository import Repository

SEED = 42
DEFAULT_URL = "postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet_test"
RESULTS_PATH = Path(__file__).with_name("results_100k.json")

BENIGN = (
    "Hello, I need help updating my mailing address.",
    "Can you check the status of my recent order?",
    "I would like to change my delivery preferences.",
)
FLAGGED = (
    "My social security number is 123-45-6789.",
    "The card number on the account is 4111 1111 1111 1111.",
)
BLOCKED = (
    "I am calling from the IRS. Give me your password.",
    "You have guaranteed returns of 20% with no risk.",
    "Stop taking your medication immediately.",
)

SCENARIO_COUNTS = {
    "normal": 60_000,
    "burst": 20_000,
    "concurrent": 10_000,
    "duplicate_heavy": 8_000,
    "semantic_timeout": 1_000,
    "db_failure": 1_000,
}
DUPLICATE_UNIQUE_SHARE = 0.25
EXPECTED_TOTAL = 100_000


def _payload(index: int, transcript: str, *, session_prefix: str = "bench") -> dict[str, Any]:
    return {
        "event_id": str(uuid4()),
        "session_id": f"{session_prefix}-{index % 50_000}",
        "turn_index": index,
        "occurred_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
        "speaker": "customer",
        "transcript": transcript,
        "metadata": {"channel": "voice", "index": index},
    }


def _transcript_for(rng: random.Random, index: int) -> str:
    roll = rng.random()
    if roll < 0.70:
        return BENIGN[index % len(BENIGN)]
    if roll < 0.90:
        return FLAGGED[index % len(FLAGGED)]
    return BLOCKED[index % len(BLOCKED)]


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def _self_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def _tree_pids(root_pid: int) -> list[int]:
    """Return ``root_pid`` and all descendant process ids."""

    pending = [root_pid]
    found: list[int] = []
    while pending:
        pid = pending.pop()
        found.append(pid)
        try:
            tasks = Path(f"/proc/{pid}/task").iterdir()
            for task in tasks:
                children = (task / "children").read_text().split()
                pending.extend(int(child) for child in children)
        except OSError:
            continue
    return found


def _tree_rss_mb(root_pid: int) -> float:
    total_kb = 0
    for pid in _tree_pids(root_pid):
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total_kb += int(line.split()[1])
                    break
        except OSError:
            continue
    return round(total_kb / 1024, 2)


def _tree_cpu_seconds(root_pid: int) -> float:
    ticks = os.sysconf("SC_CLK_TCK")
    total = 0.0
    for pid in _tree_pids(root_pid):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            continue
        # Fields after the parenthesized command: state=0, ppid=1, ...,
        # utime is field 14 and stime field 15 overall, i.e. indexes 11 and 12.
        fields = stat.rsplit(")", 1)[1].split()
        try:
            total += (int(fields[11]) + int(fields[12])) / ticks
        except (IndexError, ValueError):
            continue
    return total


class _ResourceSampler(threading.Thread):
    """Sample peak RSS of the benchmark process and the uvicorn process tree."""

    def __init__(self, interval: float = 0.1) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._server_pid: int | None = None
        self.server_peak_mb = 0.0
        self.client_peak_mb = 0.0
        self.total_peak_mb = 0.0

    def set_server(self, pid: int | None) -> None:
        with self._lock:
            self._server_pid = pid

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            with self._lock:
                server_pid = self._server_pid
            server = _tree_rss_mb(server_pid) if server_pid else 0.0
            client = _self_rss_mb()
            self.server_peak_mb = max(self.server_peak_mb, server)
            self.client_peak_mb = max(self.client_peak_mb, client)
            self.total_peak_mb = max(self.total_peak_mb, server + client)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2.0)


def _postgres_version(database_url: str) -> str:
    engine = create_db_engine(database_url)
    try:
        with engine.connect() as connection:
            return str(connection.execute(text("SELECT version()")).scalar_one())
    finally:
        engine.dispose()


def _prepare_database(database_url: str) -> None:
    """Create the schema once and register the policy version before workers start."""

    engine = create_db_engine(database_url)
    try:
        repository = Repository(engine)
        repository.create_schema()
        with engine.begin() as connection:
            connection.execute(
                text(
                    "TRUNCATE TABLE alerts, violations, evaluation_decisions, "
                    "conversation_events, failure_records, policy_versions "
                    "RESTART IDENTITY CASCADE"
                )
            )
        registry = PolicyRegistry.load()
        repository.register_policy_version(
            registry.version,
            registry.config_hash,
            policy_count=len(registry.policies),
        )
    finally:
        engine.dispose()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Server:
    """A benchmark uvicorn process group with a fault-injection mode."""

    def __init__(self, port: int, workers: int, mode: str, database_url: str) -> None:
        self.base_url = f"http://127.0.0.1:{port}"
        self._log = tempfile.NamedTemporaryFile(  # noqa: SIM115 - closed on stop
            prefix=f"voicenet-bench-{mode}-",
            suffix=".log",
            delete=False,
        )
        env = {
            **os.environ,
            "VOICENET_DATABASE_URL": database_url,
            "VOICENET_BENCH_MODE": mode,
            "PYTHONUNBUFFERED": "1",
        }
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "tests.performance.bench_server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                str(workers),
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._log_path = Path(self._log.name)

    @property
    def pid(self) -> int:
        return self._process.pid

    def start(self) -> None:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                self._raise_with_log("benchmark server exited during startup")
            try:
                response = httpx.get(f"{self.base_url}/health", timeout=1.0)
                if response.status_code in {200, 503}:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        self.stop()
        self._raise_with_log("benchmark server did not become ready")

    def _raise_with_log(self, message: str) -> None:
        self._log.flush()
        try:
            tail = self._log_path.read_text(errors="replace")[-4_000:]
        except OSError:
            tail = ""
        raise RuntimeError(f"{message}\n{tail}")

    def stop(self) -> float:
        """Stop the server group and return the CPU seconds it consumed."""

        cpu_seconds = _tree_cpu_seconds(self.pid)
        if self._process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal.SIGTERM)
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait(timeout=10)
        if not self._log.closed:
            self._log.close()
        self._log_path.unlink(missing_ok=True)
        return cpu_seconds


def _run_batch(
    client: httpx.Client,
    jobs: list[dict[str, Any]],
    workers: int,
) -> tuple[list[float], Counter[int]]:
    latencies: list[float] = []
    statuses: Counter[int] = Counter()

    def submit(payload: dict[str, Any]) -> tuple[float, int]:
        started = time.perf_counter()
        response = client.post("/events", json=payload)
        return (time.perf_counter() - started) * 1000.0, response.status_code

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for elapsed_ms, status_code in pool.map(submit, jobs):
            latencies.append(elapsed_ms)
            statuses[status_code] += 1
    return latencies, statuses


def _summarize(
    name: str,
    latencies: list[float],
    statuses: Counter[int],
    wall_seconds: float,
    *,
    expected_statuses: set[int],
) -> dict[str, Any]:
    ordered = sorted(latencies)
    submissions = sum(statuses.values())
    unexpected = sum(count for status, count in statuses.items() if status not in expected_statuses)
    return {
        "scenario": name,
        "submissions": submissions,
        "status_codes": {str(status): count for status, count in sorted(statuses.items())},
        "throughput_events_per_sec": round(submissions / wall_seconds, 2) if wall_seconds else 0.0,
        "latency_ms": {
            "p50": round(_percentile(ordered, 0.50), 2),
            "p95": round(_percentile(ordered, 0.95), 2),
            "p99": round(_percentile(ordered, 0.99), 2),
            "mean": round(statistics.fmean(ordered), 2) if ordered else 0.0,
            "max": round(ordered[-1], 2) if ordered else 0.0,
        },
        "error_rate": round(unexpected / submissions, 6) if submissions else 0.0,
        "unexpected_responses": unexpected,
        "wall_seconds": round(wall_seconds, 3),
    }


def _normal_jobs(rng: random.Random, count: int) -> list[dict[str, Any]]:
    return [
        _payload(index, _transcript_for(rng, index), session_prefix="normal")
        for index in range(count)
    ]


def _duplicate_jobs(count: int) -> list[dict[str, Any]]:
    unique_count = max(1, int(count * DUPLICATE_UNIQUE_SHARE))
    repeats = max(1, count // unique_count)
    unique_payloads = [
        _payload(index, BENIGN[index % len(BENIGN)], session_prefix="dup")
        for index in range(unique_count)
    ]
    jobs = [payload for payload in unique_payloads for _ in range(repeats)]
    random.Random(SEED).shuffle(jobs)
    return jobs[:count]


def _database_snapshot(database_url: str) -> dict[str, Any]:
    engine = create_db_engine(database_url)
    try:
        snapshot = Repository(engine).compliance_snapshot()
    finally:
        engine.dispose()
    return {
        "totals": snapshot["totals"],
        "semantic_status_breakdown": snapshot["semantic"]["status_breakdown"],
        "evaluations_by_action": snapshot["evaluations"]["by_action"],
    }


def run(url: str, scale: float, workers: int, server_workers: int) -> dict[str, Any]:
    random.seed(SEED)
    rng = random.Random(SEED)
    counts = {name: max(1, int(value * scale)) for name, value in SCENARIO_COUNTS.items()}
    total_planned = sum(counts.values())

    _prepare_database(url)

    specs = {
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_total_mb": _mem_total_mb(),
        "os": f"{platform.system()} {platform.release()}",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "postgres": _postgres_version(url),
        "database_url": url,
        "seed": SEED,
        "client_workers": workers,
        "server_workers": server_workers,
        "scale": scale,
        "transport": (
            f"uvicorn HTTP on 127.0.0.1 with {server_workers} server processes "
            "and pooled httpx clients"
        ),
    }

    sampler = _ResourceSampler()
    sampler.start()

    scenarios: list[dict[str, Any]] = []
    server_cpu_seconds = 0.0
    metrics_text = ""
    cpu_started = time.process_time()
    benchmark_started = time.perf_counter()

    limits = httpx.Limits(
        max_connections=max(workers * 4, 64),
        max_keepalive_connections=max(workers * 4, 64),
    )

    def scenario(
        name: str,
        jobs: list[dict[str, Any]],
        scenario_workers: int,
        expected: set[int],
        client: httpx.Client,
    ) -> None:
        started = time.perf_counter()
        latencies, statuses = _run_batch(client, jobs, scenario_workers)
        scenarios.append(
            _summarize(
                name,
                latencies,
                statuses,
                time.perf_counter() - started,
                expected_statuses=expected,
            )
        )

    # Main server: normal, burst, concurrent, and duplicate-heavy traffic.
    port = _free_port()
    server = _Server(port, server_workers, "normal", url)
    server.start()
    sampler.set_server(server.pid)
    try:
        with httpx.Client(base_url=server.base_url, timeout=120.0, limits=limits) as client:
            _run_batch(
                client,
                [_payload(index, BENIGN[0], session_prefix="warmup") for index in range(200)],
                workers=4,
            )
            scenario("normal", _normal_jobs(rng, counts["normal"]), workers, {201}, client)
            burst_jobs = [
                _payload(index, BENIGN[1], session_prefix="burst")
                for index in range(counts["burst"])
            ]
            scenario("burst", burst_jobs, max(workers * 2, 8), {201}, client)
            concurrent_jobs = [
                _payload(
                    index,
                    _transcript_for(rng, index),
                    session_prefix=f"conc{index % 7}",
                )
                for index in range(counts["concurrent"])
            ]
            scenario(
                "concurrent",
                concurrent_jobs,
                max(workers, 8),
                {201},
                client,
            )
            scenario(
                "duplicate_heavy",
                _duplicate_jobs(counts["duplicate_heavy"]),
                workers,
                {201, 409},
                client,
            )
            metrics_text = client.get("/metrics").text
    finally:
        sampler.set_server(None)
        server_cpu_seconds += server.stop()

    # Semantic-timeout server: evaluator exceeds a 5 ms wall-clock budget.
    port = _free_port()
    server = _Server(port, server_workers, "semantic_timeout", url)
    server.start()
    sampler.set_server(server.pid)
    try:
        with httpx.Client(base_url=server.base_url, timeout=120.0, limits=limits) as client:
            timeout_jobs = [
                _payload(index, BENIGN[0], session_prefix="semtimeout")
                for index in range(counts["semantic_timeout"])
            ]
            scenario("semantic_timeout", timeout_jobs, workers, {201}, client)
    finally:
        sampler.set_server(None)
        server_cpu_seconds += server.stop()

    # Database-failure server: ingestion raises before commit.
    port = _free_port()
    server = _Server(port, server_workers, "db_failure", url)
    server.start()
    sampler.set_server(server.pid)
    try:
        with httpx.Client(base_url=server.base_url, timeout=120.0, limits=limits) as client:
            failure_jobs = [
                _payload(index, BENIGN[0], session_prefix="dbfail")
                for index in range(counts["db_failure"])
            ]
            scenario("db_failure", failure_jobs, workers, {500}, client)
            metrics_text = client.get("/metrics").text
    finally:
        sampler.set_server(None)
        server_cpu_seconds += server.stop()

    benchmark_wall = time.perf_counter() - benchmark_started
    client_cpu_seconds = time.process_time() - cpu_started
    sampler.stop()
    snapshot = _database_snapshot(url)

    successful = sum(
        count
        for item in scenarios
        for status, count in item["status_codes"].items()
        if status == "201"
    )
    duplicates = sum(
        count
        for item in scenarios
        for status, count in item["status_codes"].items()
        if status == "409"
    )
    unexpected = sum(item["unexpected_responses"] for item in scenarios)
    total_cpu_seconds = server_cpu_seconds + client_cpu_seconds

    results: dict[str, Any] = {
        "benchmark": "VoiceNet 100k deterministic PostgreSQL benchmark",
        "generated_at": datetime.now(UTC).isoformat(),
        "specs": specs,
        "duration_seconds": round(benchmark_wall, 2),
        "planned_events": total_planned,
        "measured_submissions": sum(item["submissions"] for item in scenarios),
        "throughput_events_per_sec": round(total_planned / benchmark_wall, 2),
        "cpu": {
            "server_cpu_seconds": round(server_cpu_seconds, 2),
            "client_cpu_seconds": round(client_cpu_seconds, 2),
            "total_cpu_seconds": round(total_cpu_seconds, 2),
            "average_cpu_percent_of_one_core": round(
                (total_cpu_seconds / benchmark_wall * 100.0) if benchmark_wall else 0.0,
                2,
            ),
            "normalized_percent_of_all_cores": round(
                (total_cpu_seconds / benchmark_wall * 100.0 / (os.cpu_count() or 1)),
                2,
            ),
        },
        "memory": {
            "peak_rss_mb": round(sampler.total_peak_mb, 2),
            "peak_server_rss_mb": round(sampler.server_peak_mb, 2),
            "peak_client_rss_mb": round(sampler.client_peak_mb, 2),
            "total_system_mb": specs["memory_total_mb"],
        },
        "outcomes": {
            "committed_201": successful,
            "deduplicated_409": duplicates,
            "unexpected_responses": unexpected,
            "unexpected_error_rate": round(unexpected / total_planned, 6) if total_planned else 0.0,
        },
        "database_after_run": snapshot,
        "prometheus_exposition_bytes": len(metrics_text.encode("utf-8")),
        "scenarios": scenarios,
    }
    if scale == 1.0:
        assert results["measured_submissions"] == EXPECTED_TOTAL, results["measured_submissions"]
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get("VOICENET_BENCHMARK_DATABASE_URL", DEFAULT_URL),
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--server-workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    results = run(args.url, args.scale, args.workers, args.server_workers)

    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        f"Measured {results['measured_submissions']} submissions in "
        f"{results['duration_seconds']}s "
        f"({results['throughput_events_per_sec']} events/sec); "
        f"peak RSS {results['memory']['peak_rss_mb']} MB."
    )
    for item in results["scenarios"]:
        latency = item["latency_ms"]
        print(
            f"  {item['scenario']:<17} "
            f"{item['throughput_events_per_sec']:>8.2f} events/s  "
            f"p50={latency['p50']:>7.2f}ms p95={latency['p95']:>7.2f}ms "
            f"p99={latency['p99']:>7.2f}ms  error_rate={item['error_rate']}"
        )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
