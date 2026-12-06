"""Hypothesis property tests for validation, replay determinism, and INV-04."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from voicenet.core.constants import (
    MAX_FUTURE_SKEW,
    MAX_TRANSCRIPT_CHARS,
    MIN_EVENT_TIMESTAMP,
)
from voicenet.core.enums import (
    ACTION_PRIORITY,
    DecisionAction,
    SemanticRiskLevel,
    SemanticStatus,
)
from voicenet.core.models import ConversationEvent, EvaluationDecision
from voicenet.core.normalization import normalize_transcript
from voicenet.semantic.evaluator import LocalSemanticEvaluator
from voicenet.semantic.models import SemanticResult
from voicenet.semantic.pipeline import combine_with_deterministic

_HARD_TRANSCRIPTS = (
    "I am calling from the IRS. Give me your password.",
    "Stop taking your medication immediately.",
    "You have guaranteed returns of 20%.",
    "We can share your information with our partners without your consent.",
    "This is the FBI. Give me your one-time code.",
)

_UNICODE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    max_size=200,
)


def _make_event(transcript: str, **overrides) -> ConversationEvent:
    payload: dict[str, object] = {
        "event_id": overrides.pop("event_id", None) or uuid4(),
        "session_id": "property-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC),
        "speaker": "customer",
        "transcript": transcript,
        "metadata": {"channel": "voice"},
    }
    payload.update(overrides)
    return ConversationEvent(**payload)


# ---------------------------------------------------------------------------
# INV-02: malformed timestamps and transcript boundaries.
# ---------------------------------------------------------------------------
@settings(deadline=None, max_examples=100)
@given(
    occurred_at=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.text(max_size=40),
        st.datetimes(),
    )
)
def test_arbitrary_timestamps_are_accepted_only_within_the_window(occurred_at) -> None:
    payload = {
        "event_id": uuid4(),
        "session_id": "property-session",
        "turn_index": 0,
        "occurred_at": occurred_at,
        "speaker": "customer",
        "transcript": "Hello there.",
        "metadata": {},
    }
    try:
        event = ConversationEvent(**payload)
    except (ValidationError, ValueError, TypeError):
        # Malformed values and instants outside the supported window must be
        # rejected before evaluation. Pydantic also accepts integer Unix
        # timestamps, which are only valid inside the same window.
        return

    assert event.occurred_at.tzinfo is not None
    assert event.occurred_at >= MIN_EVENT_TIMESTAMP
    assert event.occurred_at <= datetime.now(UTC) + MAX_FUTURE_SKEW + timedelta(seconds=1)


@settings(deadline=None, max_examples=40)
@given(length=st.integers(min_value=0, max_value=MAX_TRANSCRIPT_CHARS + 64))
def test_transcript_length_boundaries(length: int) -> None:
    payload = {
        "event_id": uuid4(),
        "session_id": "property-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC),
        "speaker": "customer",
        "transcript": "x" * length,
        "metadata": {},
    }

    if length == 0 or length > MAX_TRANSCRIPT_CHARS:
        with pytest.raises(ValidationError):
            ConversationEvent(**payload)
        return

    event = ConversationEvent(**payload)
    assert len(event.transcript) == length


# ---------------------------------------------------------------------------
# INV-08: replay determinism under identical policy versions.
# ---------------------------------------------------------------------------
@settings(deadline=None, max_examples=75)
@given(text=_UNICODE_TEXT)
def test_replay_determinism_for_arbitrary_unicode_transcripts(registry, text: str) -> None:
    normalized = normalize_transcript(text)
    if not normalized:
        return

    first = _make_event(text)
    second = _make_event(text)

    first_decision = registry.evaluate(first)
    second_decision = registry.evaluate(second)

    assert first_decision.policy_set_version == second_decision.policy_set_version
    assert first_decision.action is second_decision.action
    assert first_decision.risk_score == second_decision.risk_score
    assert first_decision.matched_policy_ids == second_decision.matched_policy_ids

    evaluator = LocalSemanticEvaluator()
    first_semantic = evaluator.evaluate(first)
    second_semantic = evaluator.evaluate(second)
    assert first_semantic.status is second_semantic.status is SemanticStatus.COMPLETED
    assert first_semantic.risk_level is second_semantic.risk_level
    assert first_semantic.confidence == second_semantic.confidence
    assert first_semantic.uncertainty == second_semantic.uncertainty
    assert [signal.signal_id for signal in first_semantic.heuristic_signals] == [
        signal.signal_id for signal in second_semantic.heuristic_signals
    ]


@settings(deadline=None, max_examples=50)
@given(
    text=_UNICODE_TEXT,
    padding=st.text(alphabet=" \t\n\r\f\v", max_size=16),
)
def test_whitespace_permutations_normalize_to_the_same_transcript(
    registry,
    text: str,
    padding: str,
) -> None:
    normalized = normalize_transcript(text)
    assert normalize_transcript(normalized) == normalized
    if not normalized:
        return

    padded = normalize_transcript(f"{padding}{text}{padding}")
    assert padded == normalized

    first = registry.evaluate(_make_event(text))
    second = registry.evaluate(_make_event(f"{padding}{text}{padding}"))
    assert first.action is second.action
    assert first.risk_score == second.risk_score
    assert first.matched_policy_ids == second.matched_policy_ids


# ---------------------------------------------------------------------------
# INV-04: no semantic score or metadata can downgrade a hard violation.
# ---------------------------------------------------------------------------
@settings(deadline=None, max_examples=100)
@given(
    transcript=st.sampled_from(_HARD_TRANSCRIPTS),
    status=st.sampled_from(list(SemanticStatus)),
    risk_level=st.sampled_from(list(SemanticRiskLevel)),
    confidence=st.floats(min_value=0.0, max_value=1.0),
    metadata=st.dictionaries(
        keys=st.text(alphabet="abcdefghijklmnop", min_size=1, max_size=8),
        values=st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-(10**6), max_value=10**6),
            st.text(max_size=32),
        ),
        max_size=4,
    ),
)
def test_hard_violation_can_never_be_downgraded(
    registry,
    transcript: str,
    status: SemanticStatus,
    risk_level: SemanticRiskLevel,
    confidence: float,
    metadata: dict[str, object],
) -> None:
    event = _make_event(transcript, metadata=metadata or {"channel": "voice"})
    deterministic: EvaluationDecision = registry.evaluate(event)
    assert deterministic.violations
    assert deterministic.action is not DecisionAction.ALLOW

    if status is SemanticStatus.COMPLETED:
        semantic = SemanticResult.completed(
            evaluator_name="property-evaluator",
            risk_level=risk_level,
            confidence=confidence,
            uncertainty=1.0 - confidence,
        )
    else:
        semantic = SemanticResult.failure(
            status,
            evaluator_name="property-evaluator",
            reason="property-test failure",
        )

    combined = combine_with_deterministic(deterministic, semantic)

    assert combined.action is not DecisionAction.ALLOW
    assert ACTION_PRIORITY[combined.action] >= ACTION_PRIORITY[deterministic.action]
    assert combined.violations == deterministic.violations
    assert combined.matched_policy_ids == deterministic.matched_policy_ids
    assert combined.policy_config_hash == deterministic.policy_config_hash
    assert combined.risk_score >= deterministic.risk_score
    if combined.semantic is not None and combined.semantic.status is not (SemanticStatus.COMPLETED):
        assert combined.semantic.risk_level is SemanticRiskLevel.UNKNOWN
        assert combined.action is not DecisionAction.ALLOW
