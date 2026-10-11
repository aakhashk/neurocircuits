"""Identifiers and timestamps: ULID ids, UTC ISO-8601 times."""

from __future__ import annotations

from datetime import UTC, datetime

from ulid import ULID


def new_id() -> str:
    """Return a new ULID string (26 chars, lexicographically time-ordered)."""
    return str(ULID())


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string with millisecond precision."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")
