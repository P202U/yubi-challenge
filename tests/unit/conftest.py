"""Shared fixtures for VoiceNet unit tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from voicenet.core.models import ConversationEvent
from voicenet.policies.registry import PolicyRegistry
from voicenet.storage.engine import create_db_engine
from voicenet.storage.repository import Repository


@pytest.fixture(scope="session")
def registry() -> PolicyRegistry:
    return PolicyRegistry.load()


@pytest.fixture
def event_factory() -> Callable[..., ConversationEvent]:
    def make_event(**overrides: Any) -> ConversationEvent:
        payload: dict[str, Any] = {
            "event_id": uuid4(),
            "session_id": "session-001",
            "turn_index": 0,
            "occurred_at": datetime.now(UTC),
            "speaker": "customer",
            "transcript": "Hello, I need help with my account.",
            "metadata": {"channel": "voice"},
        }
        payload.update(overrides)
        return ConversationEvent(**payload)

    return make_event


@pytest.fixture
def repository() -> Repository:
    engine = create_db_engine("sqlite+pysqlite:///:memory:")
    repo = Repository(engine)
    repo.create_schema()
    try:
        yield repo
    finally:
        engine.dispose()
