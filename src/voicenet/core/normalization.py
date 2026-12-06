"""Deterministic normalization helpers for untrusted conversation input."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Any

from voicenet.core.constants import (
    MAX_FUTURE_SKEW,
    MAX_METADATA_KEY_CHARS,
    MAX_METADATA_KEYS,
    MIN_EVENT_TIMESTAMP,
)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")
_ZERO_WIDTH = str.maketrans("", "", "\u200b\u200c\u200d\ufeff")


class NormalizationError(ValueError):
    """Raised when input cannot be normalized safely."""


def normalize_transcript(text: str) -> str:
    """Normalize a transcript to a stable, whitespace-collapsed Unicode form.

    NFKC keeps compatibility characters (for example full-width Latin letters)
    from bypassing deterministic policy patterns. Zero-width and control
    characters are removed before whitespace is collapsed.
    """

    if not isinstance(text, str):
        raise NormalizationError("transcript must be a string")
    normalized = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    normalized = _CONTROL_CHARS.sub(" ", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()


def normalize_text(value: str, *, field_name: str, max_chars: int) -> str:
    """Collapse arbitrary text for bounded storage fields."""

    if not isinstance(value, str):
        raise NormalizationError(f"{field_name} must be a string")
    normalized = normalize_transcript(value)
    if len(normalized) > max_chars:
        raise NormalizationError(f"{field_name} exceeds {max_chars} characters")
    return normalized


def normalize_timestamp(
    value: datetime,
    *,
    now: datetime | None = None,
    max_future_skew: timedelta = MAX_FUTURE_SKEW,
) -> datetime:
    """Return a timezone-aware UTC timestamp, rejecting implausible instants."""

    if not isinstance(value, datetime):
        raise NormalizationError("timestamp must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=UTC)
    normalized = value.astimezone(UTC)
    if normalized < MIN_EVENT_TIMESTAMP:
        raise NormalizationError("timestamp predates the supported event window")
    current = now or datetime.now(UTC)
    if normalized > current + max_future_skew:
        raise NormalizationError("timestamp is too far in the future")
    return normalized


def validate_json_mapping(
    value: dict[str, Any],
    *,
    field_name: str,
    max_bytes: int,
    max_keys: int = MAX_METADATA_KEYS,
) -> dict[str, Any]:
    """Validate that a mapping is bounded, JSON-serializable, and flat-keyed."""

    if not isinstance(value, dict):
        raise NormalizationError(f"{field_name} must be a JSON object")
    if len(value) > max_keys:
        raise NormalizationError(f"{field_name} exceeds {max_keys} keys")
    for key in value:
        if not isinstance(key, str):
            raise NormalizationError(f"{field_name} keys must be strings")
        if not 1 <= len(key) <= MAX_METADATA_KEY_CHARS:
            raise NormalizationError(
                f"{field_name} keys must be 1-{MAX_METADATA_KEY_CHARS} characters"
            )
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise NormalizationError(f"{field_name} must contain JSON-serializable values") from exc
    if len(encoded) > max_bytes:
        raise NormalizationError(f"{field_name} exceeds {max_bytes} bytes")
    return value
