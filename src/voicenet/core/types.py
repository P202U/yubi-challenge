"""Reusable constrained scalar types."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

POLICY_ID_PATTERN = r"^[A-Z]{2,12}-[0-9]{3}$"
POLICY_VERSION_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+$"
CONFIG_HASH_PATTERN = r"^[a-f0-9]{64}$"

PolicyId = Annotated[str, Field(min_length=6, max_length=16, pattern=POLICY_ID_PATTERN)]
PolicyVersion = Annotated[str, Field(min_length=5, max_length=32, pattern=POLICY_VERSION_PATTERN)]
ConfigHash = Annotated[str, Field(pattern=CONFIG_HASH_PATTERN)]
