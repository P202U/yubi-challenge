"""Domain-specific exceptions that map to stable API behavior."""

from __future__ import annotations


class VoiceNetError(Exception):
    """Base class for expected VoiceNet failures."""


class DuplicateEventError(VoiceNetError):
    """The event_id already exists; ingestion is idempotently rejected."""


class PolicyVersionConflictError(VoiceNetError):
    """A policy-set version was reused with a different configuration hash."""


class PersistenceError(VoiceNetError):
    """A database transaction could not be completed."""


class FailurePersistenceError(VoiceNetError):
    """A durable failure record could not be written."""


class SemanticEvaluationError(VoiceNetError):
    """A semantic evaluation did not complete and was recorded as a failure."""

    def __init__(self, status: str, reason: str) -> None:
        self.status = status
        self.reason = reason
        super().__init__(f"semantic evaluation {status}: {reason}")
