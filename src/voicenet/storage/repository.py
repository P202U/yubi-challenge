"""Transactional repository for durable VoiceNet records."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Engine, func, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from voicenet.core.enums import (
    SEVERITY_PRIORITY,
    AlertStatus,
    DecisionAction,
    PolicyCategory,
    Severity,
)
from voicenet.core.errors import (
    DuplicateEventError,
    FailurePersistenceError,
    PersistenceError,
    PolicyVersionConflictError,
)
from voicenet.core.models import ConversationEvent, EvaluationDecision, FailureRecord
from voicenet.storage.models import (
    AlertRow,
    Base,
    ConversationEventRow,
    EvaluationDecisionRow,
    FailureRecordRow,
    PolicyVersionRow,
    ViolationRow,
)

_HASH_PATTERN = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Identifiers and outcome for a successfully committed event."""

    event_id: UUID
    evaluation_id: UUID
    action: DecisionAction
    risk_score: float
    policy_set_version: str
    violation_ids: tuple[UUID, ...]
    alert_ids: tuple[UUID, ...]


class Repository:
    """Synchronous transactional repository.

    Each ingestion is one database transaction: the event, evaluation,
    violations, alerts, and policy-version registration either all commit or
    all roll back. Failure records use an independent transaction so they
    survive a failed ingestion.
    """

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._session_factory = sessionmaker(
            bind=engine,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def engine(self) -> Engine:
        return self._engine

    def create_schema(self) -> None:
        Base.metadata.create_all(self._engine)

    def healthcheck(self) -> bool:
        try:
            with self._engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError:
            return False

    def register_policy_version(
        self,
        version: str,
        config_hash: str,
        *,
        policy_count: int | None = None,
    ) -> bool:
        """Register a policy-set version once; reject hash changes.

        Returns ``True`` when the version was newly recorded and ``False`` when
        the identical version/hash pair already existed.
        """

        _validate_hash(config_hash)
        if policy_count is not None and policy_count < 0:
            raise ValueError("policy_count must be non-negative")
        session = self._session_factory()
        try:
            with session.begin():
                return self._ensure_policy_version(
                    session,
                    version=version,
                    config_hash=config_hash,
                    policy_count=policy_count,
                )
        except PolicyVersionConflictError:
            raise
        except SQLAlchemyError as exc:
            raise PersistenceError(f"could not register policy version: {exc}") from exc
        finally:
            session.close()

    def get_policy_version(self, version: str) -> PolicyVersionRow | None:
        with self._session_factory() as session:
            return session.get(PolicyVersionRow, version)

    def ingest_event(
        self,
        event: ConversationEvent,
        decision: EvaluationDecision,
    ) -> IngestResult:
        """Atomically persist an event, its evaluation, violations, and alerts."""

        if event.event_id != decision.event_id:
            raise ValueError("event_id mismatch between event and decision")
        if event.trace_id != decision.trace_id:
            raise ValueError("trace_id mismatch between event and decision")
        if decision.policy_config_hash is None:
            raise ValueError("decision.policy_config_hash is required for ingestion")
        _validate_hash(decision.policy_config_hash)

        alert_ids: list[UUID] = []
        session = self._session_factory()
        try:
            with session.begin():
                existing = session.scalar(
                    select(ConversationEventRow.id).where(
                        ConversationEventRow.event_id == str(event.event_id)
                    )
                )
                if existing is not None:
                    raise DuplicateEventError(
                        f"event_id {event.event_id} has already been ingested"
                    )

                self._ensure_policy_version(
                    session,
                    version=decision.policy_set_version,
                    config_hash=decision.policy_config_hash,
                    policy_count=None,
                )

                session.add(
                    ConversationEventRow(
                        event_id=str(event.event_id),
                        trace_id=str(event.trace_id),
                        session_id=event.session_id,
                        turn_index=event.turn_index,
                        occurred_at=event.occurred_at,
                        received_at=datetime.now(UTC),
                        speaker=event.speaker.value,
                        transcript=event.transcript,
                        transcript_sha256=event.transcript_sha256,
                        metadata_json=event.metadata or None,
                        policy_set_version=decision.policy_set_version,
                        policy_config_hash=decision.policy_config_hash,
                        decision_action=decision.action.value,
                        risk_score=decision.risk_score,
                    )
                )
                session.add(
                    EvaluationDecisionRow(
                        evaluation_id=str(decision.decision_id),
                        event_id=str(event.event_id),
                        trace_id=str(decision.trace_id),
                        policy_set_version=decision.policy_set_version,
                        policy_config_hash=decision.policy_config_hash,
                        action=decision.action.value,
                        risk_score=decision.risk_score,
                        matched_policy_ids_json=list(decision.matched_policy_ids),
                        rationale=decision.rationale,
                        semantic_json=(
                            decision.semantic.model_dump(mode="json")
                            if decision.semantic is not None
                            else None
                        ),
                        evaluated_at=decision.evaluated_at,
                    )
                )

                for violation in decision.violations:
                    session.add(
                        ViolationRow(
                            violation_id=str(violation.violation_id),
                            event_id=str(event.event_id),
                            evaluation_id=str(decision.decision_id),
                            trace_id=str(violation.trace_id),
                            policy_id=violation.policy_id,
                            policy_version=violation.policy_version,
                            category=violation.category.value,
                            severity=violation.severity.value,
                            action=violation.action.value,
                            risk_contribution=violation.risk_contribution,
                            explanation=violation.explanation,
                            evidence_json=[
                                {
                                    "rule_id": item.rule_id,
                                    "start": item.start,
                                    "end": item.end,
                                    "text": item.text,
                                }
                                for item in violation.evidence
                            ],
                            detected_at=violation.detected_at,
                        )
                    )
                # Alerts reference violations by unique key, so those rows must
                # exist before alert inserts are flushed.
                session.flush()

                for violation in decision.violations:
                    if (
                        SEVERITY_PRIORITY[violation.severity] >= SEVERITY_PRIORITY[Severity.HIGH]
                        or violation.action is DecisionAction.BLOCK
                    ):
                        alert_id = uuid4()
                        alert_ids.append(alert_id)
                        session.add(
                            AlertRow(
                                alert_id=str(alert_id),
                                event_id=str(event.event_id),
                                violation_id=str(violation.violation_id),
                                severity=violation.severity.value,
                                status=AlertStatus.OPEN.value,
                                message=(
                                    f"{violation.policy_id} "
                                    f"({violation.category.value}): {violation.explanation}"
                                ),
                                created_at=datetime.now(UTC),
                            )
                        )

                session.flush()

            return IngestResult(
                event_id=decision.event_id,
                evaluation_id=decision.decision_id,
                action=decision.action,
                risk_score=decision.risk_score,
                policy_set_version=decision.policy_set_version,
                violation_ids=tuple(item.violation_id for item in decision.violations),
                alert_ids=tuple(alert_ids),
            )
        except DuplicateEventError:
            raise
        except PolicyVersionConflictError:
            raise
        except IntegrityError as exc:
            if _is_event_id_conflict(exc):
                raise DuplicateEventError(
                    f"event_id {event.event_id} has already been ingested"
                ) from exc
            raise PersistenceError(f"ingestion integrity failure: {exc}") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError(f"ingestion failed: {exc}") from exc
        finally:
            session.close()

    def record_failure(self, failure: FailureRecord) -> None:
        """Persist a failure in its own transaction, independent of ingestion."""

        session = self._session_factory()
        try:
            with session.begin():
                session.add(
                    FailureRecordRow(
                        failure_id=str(failure.failure_id),
                        trace_id=str(failure.trace_id) if failure.trace_id else None,
                        event_id=str(failure.event_id) if failure.event_id else None,
                        stage=failure.stage.value,
                        error_type=failure.error_type,
                        error_message=failure.error_message,
                        payload_json=failure.payload or None,
                        occurred_at=failure.occurred_at,
                        recorded_at=datetime.now(UTC),
                        durable=failure.durable,
                    )
                )
        except SQLAlchemyError as exc:
            raise FailurePersistenceError(f"could not persist failure record: {exc}") from exc
        finally:
            session.close()

    def get_event(self, event_id: UUID | str) -> ConversationEventRow | None:
        with self._session_factory() as session:
            return session.scalar(
                select(ConversationEventRow).where(ConversationEventRow.event_id == str(event_id))
            )

    def get_latest_evaluation(self, event_id: UUID | str) -> EvaluationDecisionRow | None:
        with self._session_factory() as session:
            return session.scalar(
                select(EvaluationDecisionRow)
                .where(EvaluationDecisionRow.event_id == str(event_id))
                .order_by(EvaluationDecisionRow.id.desc())
                .limit(1)
            )

    def list_evaluations(self, event_id: UUID | str) -> list[EvaluationDecisionRow]:
        with self._session_factory() as session:
            return list(
                session.scalars(
                    select(EvaluationDecisionRow)
                    .where(EvaluationDecisionRow.event_id == str(event_id))
                    .order_by(EvaluationDecisionRow.id)
                )
            )

    def list_violations(
        self,
        event_id: UUID | str | None = None,
        *,
        category: PolicyCategory | None = None,
    ) -> list[ViolationRow]:
        statement = select(ViolationRow).order_by(ViolationRow.id)
        if event_id is not None:
            statement = statement.where(ViolationRow.event_id == str(event_id))
        if category is not None:
            statement = statement.where(ViolationRow.category == category.value)
        with self._session_factory() as session:
            return list(session.scalars(statement))

    def list_alerts(
        self,
        event_id: UUID | str | None = None,
        *,
        status: AlertStatus | None = None,
    ) -> list[AlertRow]:
        statement = select(AlertRow).order_by(AlertRow.id)
        if event_id is not None:
            statement = statement.where(AlertRow.event_id == str(event_id))
        if status is not None:
            statement = statement.where(AlertRow.status == status.value)
        with self._session_factory() as session:
            return list(session.scalars(statement))

    def list_failures(
        self,
        event_id: UUID | str | None = None,
    ) -> list[FailureRecordRow]:
        statement = select(FailureRecordRow).order_by(FailureRecordRow.id)
        if event_id is not None:
            statement = statement.where(FailureRecordRow.event_id == str(event_id))
        with self._session_factory() as session:
            return list(session.scalars(statement))

    def count_events(self) -> int:
        with self._session_factory() as session:
            return int(session.scalar(select(func.count(ConversationEventRow.id))) or 0)

    def count_failures(self) -> int:
        with self._session_factory() as session:
            return int(session.scalar(select(func.count(FailureRecordRow.id))) or 0)

    def compliance_snapshot(self) -> dict[str, object]:
        """Aggregate durable records into a machine-readable compliance summary.

        Aggregation happens in SQL where practical; the semantic summary is a
        compact JSON document stored per evaluation, so it is tallied in Python.
        """

        with self._session_factory() as session:
            total_events = int(session.scalar(select(func.count(ConversationEventRow.id))) or 0)
            total_evaluations = int(
                session.scalar(select(func.count(EvaluationDecisionRow.id))) or 0
            )
            total_violations = int(session.scalar(select(func.count(ViolationRow.id))) or 0)
            total_alerts = int(session.scalar(select(func.count(AlertRow.id))) or 0)
            open_alerts = int(
                session.scalar(
                    select(func.count(AlertRow.id)).where(AlertRow.status == AlertStatus.OPEN.value)
                )
                or 0
            )
            total_failures = int(session.scalar(select(func.count(FailureRecordRow.id))) or 0)
            total_sessions = int(
                session.scalar(select(func.count(func.distinct(ConversationEventRow.session_id))))
                or 0
            )

            def grouped(column: object, statement: object | None = None) -> dict[str, int]:
                query = select(column, func.count()).group_by(column)
                if statement is not None:
                    query = query.where(statement)
                return {
                    str(key): int(count)
                    for key, count in session.execute(query).all()
                    if key is not None
                }

            by_category = grouped(ViolationRow.category)
            by_severity = grouped(ViolationRow.severity)
            by_action = grouped(EvaluationDecisionRow.action)
            failures_by_stage = grouped(FailureRecordRow.stage)

            average_risk = session.scalar(select(func.avg(EvaluationDecisionRow.risk_score)))

            semantic_statuses: dict[str, int] = {}
            semantic_risk_levels: dict[str, int] = {}
            semantic_total = 0
            for semantic_json in session.scalars(select(EvaluationDecisionRow.semantic_json)).all():
                if not isinstance(semantic_json, dict):
                    continue
                semantic_total += 1
                status = str(semantic_json.get("status", "unknown"))
                risk_level = str(semantic_json.get("risk_level", "unknown"))
                semantic_statuses[status] = semantic_statuses.get(status, 0) + 1
                semantic_risk_levels[risk_level] = semantic_risk_levels.get(risk_level, 0) + 1

            policy_versions = [
                {"version": row.version, "config_hash": row.config_hash}
                for row in session.scalars(
                    select(PolicyVersionRow).order_by(PolicyVersionRow.registered_at)
                )
            ]

        return {
            "totals": {
                "events": total_events,
                "evaluations": total_evaluations,
                "violations": total_violations,
                "alerts": total_alerts,
                "open_alerts": open_alerts,
                "failures": total_failures,
                "sessions": total_sessions,
            },
            "violations": {
                "total": total_violations,
                "by_category": by_category,
                "by_severity": by_severity,
            },
            "semantic": {
                "evaluated": semantic_total,
                "not_evaluated": max(0, total_evaluations - semantic_total),
                "status_breakdown": semantic_statuses,
                "risk_level_breakdown": semantic_risk_levels,
            },
            "evaluations": {
                "total": total_evaluations,
                "by_action": by_action,
                "average_risk_score": (
                    round(float(average_risk), 6) if average_risk is not None else 0.0
                ),
            },
            "failures": {
                "total": total_failures,
                "by_stage": failures_by_stage,
            },
            "policy_versions": policy_versions,
        }

    @staticmethod
    def _ensure_policy_version(
        session: Session,
        *,
        version: str,
        config_hash: str,
        policy_count: int | None,
    ) -> bool:
        existing = session.get(PolicyVersionRow, version)
        if existing is not None:
            if existing.config_hash != config_hash:
                raise PolicyVersionConflictError(
                    f"policy version {version} is already registered with a different hash"
                )
            return False
        session.add(
            PolicyVersionRow(
                version=version,
                config_hash=config_hash,
                policy_count=policy_count,
                registered_at=datetime.now(UTC),
            )
        )
        return True


def _validate_hash(config_hash: str) -> None:
    if not _HASH_PATTERN.fullmatch(config_hash):
        raise ValueError("config_hash must be a lowercase SHA-256 hex digest")


def _is_event_id_conflict(exc: IntegrityError) -> bool:
    message = str(getattr(exc, "orig", exc)).lower()
    return "event_id" in message and (
        "unique" in message or "duplicate" in message or "constraint" in message
    )
