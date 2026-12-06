"""Runtime configuration sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from voicenet.core.constants import MAX_REQUEST_BYTES

DEFAULT_DATABASE_URL = "postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet"
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True, slots=True)
class Settings:
    """Process configuration with explicit, testable defaults."""

    database_url: str = DEFAULT_DATABASE_URL
    policy_config_path: Path | None = None
    auto_create_schema: bool = True
    max_request_bytes: int = MAX_REQUEST_BYTES
    semantic_timeout_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> Settings:
        database_url = os.getenv("VOICENET_DATABASE_URL") or os.getenv(
            "DATABASE_URL", DEFAULT_DATABASE_URL
        )
        raw_policy_path = os.getenv("VOICENET_POLICY_CONFIG")
        policy_path = Path(raw_policy_path).expanduser() if raw_policy_path else None
        auto_create = _parse_bool(
            os.getenv("VOICENET_AUTO_CREATE_SCHEMA"),
            default=True,
            name="VOICENET_AUTO_CREATE_SCHEMA",
        )
        max_request_bytes = int(os.getenv("VOICENET_MAX_REQUEST_BYTES", MAX_REQUEST_BYTES))
        if max_request_bytes < 1:
            raise ValueError("VOICENET_MAX_REQUEST_BYTES must be positive")
        semantic_timeout = float(os.getenv("VOICENET_SEMANTIC_TIMEOUT_SECONDS", "2.0"))
        if semantic_timeout <= 0:
            raise ValueError("VOICENET_SEMANTIC_TIMEOUT_SECONDS must be positive")
        return cls(
            database_url=database_url,
            policy_config_path=policy_path,
            auto_create_schema=auto_create,
            max_request_bytes=max_request_bytes,
            semantic_timeout_seconds=semantic_timeout,
        )


def _parse_bool(raw: str | None, *, default: bool, name: str) -> bool:
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")
