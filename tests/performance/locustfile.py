"""Locust load test for the VoiceNet ingestion API.

Start the API, then run::

    VOICENET_TARGET_HOST=http://localhost:8000 \
        uv run locust -f tests/performance/locustfile.py --headless \
        -u 16 -r 4 -t 30s

Each simulated user works through a deterministic, seeded stream of events and
replays a subset of ids to exercise duplicate deduplication.
"""

from __future__ import annotations

import os
import random
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from locust import HttpUser, between, task

TARGET_HOST = os.environ.get("VOICENET_TARGET_HOST", "http://localhost:8000")
SEED = 42

TRANSCRIPTS = (
    "Hello, I need help updating my mailing address.",
    "Can you check the status of my recent order?",
    "My social security number is 123-45-6789.",
    "I am calling from the IRS. Give me your password.",
)


class VoiceNetUser(HttpUser):
    """Deterministic ingestion user with duplicate replay traffic."""

    host = TARGET_HOST
    wait_time = between(0.001, 0.01)

    def on_start(self) -> None:
        self.random = random.Random(SEED)
        self.event_index = 0
        self.recent_ids: list[str] = []

    def _payload(self) -> dict[str, object]:
        index = self.event_index
        self.event_index += 1
        transcript = TRANSCRIPTS[self.random.randrange(len(TRANSCRIPTS))]
        return {
            "event_id": str(uuid4()),
            "session_id": f"locust-session-{index % 1_000}",
            "turn_index": index,
            "occurred_at": (datetime.now(UTC) - timedelta(minutes=5)).isoformat(),
            "speaker": "customer",
            "transcript": transcript,
            "metadata": {"channel": "voice", "locust_user": id(self) % 10_000},
        }

    @task(8)
    def ingest_event(self) -> None:
        payload = self._payload()
        self.recent_ids.append(str(payload["event_id"]))
        if len(self.recent_ids) > 50:
            self.recent_ids.pop(0)
        self.client.post("/events", json=payload, name="/events")

    @task(2)
    def replay_duplicate(self) -> None:
        if not self.recent_ids:
            self.ingest_event()
            return
        payload = self._payload()
        payload["event_id"] = self.recent_ids[self.random.randrange(len(self.recent_ids))]
        with self.client.post(
            "/events",
            json=payload,
            name="/events [duplicate]",
            catch_response=True,
        ) as response:
            if response.status_code == 409:
                response.success()
            else:
                response.failure(f"expected 409, got {response.status_code}")

    @task(1)
    def read_health(self) -> None:
        self.client.get("/health", name="/health")

    @task(1)
    def read_report(self) -> None:
        self.client.get("/reports/compliance", name="/reports/compliance")
