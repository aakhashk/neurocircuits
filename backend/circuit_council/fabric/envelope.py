"""The envelope every council message travels in, over SLIM or the in-process bus.

``canonical_bytes`` (sorted-key compact JSON of everything but the signature) is what the sender signs. Payloads
are made plain JSON before they go in (:func:`plain`): numpy values become numbers, and a non-finite float becomes
the string ``"inf"``, ``"-inf"`` or ``"nan"``, so the bytes a receiver re-serialises are the bytes that were signed.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from circuit_council.domain.serialize import jsonable

ENVELOPE_SCHEMA_VERSION = "circuit_council.fabric.envelope/0.1.0"
PAYLOAD_TYPE = "application/vnd.circuit_council.envelope+json"
ORG = "circuit_council"
AGENT_NS = "agents"
SYSTEM_NS = "system"
COUNCIL_NS = "council"
MODERATOR = "moderator"

MessageType = Literal[
    "control", "proposal", "checks", "evaluation", "decision", "dissent", "verification", "fix", "fix_decision"
]
MESSAGE_TYPES: tuple[str, ...] = (
    "control", "proposal", "checks", "evaluation", "decision", "dissent", "verification", "fix", "fix_decision",
)  # fmt: skip


def sender_name_for(sender: str) -> str:
    """The SLIM name of a participant: ``circuit_council/agents/<id>`` or ``circuit_council/system/moderator``.
    The SLIM transport drops any message whose SLIM source differs from this."""
    if sender == MODERATOR:
        return f"{ORG}/{SYSTEM_NS}/{MODERATOR}"
    return f"{ORG}/{AGENT_NS}/{sender}"


def channel_for(run_id: str) -> str:
    return f"{ORG}/{COUNCIL_NS}/{run_id}"


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def plain(payload: Any) -> Any:
    """``payload`` as plain, finite JSON values (see the module docstring)."""
    return _finite(jsonable(payload))


class Signature(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: str = "ed25519"
    key_id: str
    value: str = Field(description="base64 Ed25519 signature over Envelope.canonical_bytes()")
    mode: Literal["development", "production"] = "development"


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="strings")

    schema_version: str = ENVELOPE_SCHEMA_VERSION
    message_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:16]}")
    run_id: str = Field(description="correlation id: the council run")
    causation_id: str | None = Field(default=None, description="the message this one answers or follows")
    sender: str = Field(description="agent1.., intake or moderator")
    sender_name: str = Field(description="SLIM name, e.g. circuit_council/agents/agent1")
    phase: str = ""
    round: int = 0
    seq: int = Field(ge=1, description="per-sender sequence number")
    sent_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    type: MessageType
    payload: dict[str, Any] = Field(default_factory=dict)
    trace: dict[str, str] = Field(default_factory=dict, description="W3C trace context (traceparent, tracestate)")
    transport: Literal["slim", "local"] = "local"
    signature: Signature | None = None

    def canonical_bytes(self) -> bytes:
        data = self.model_dump(mode="json", exclude={"signature"})
        return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    def to_bytes(self) -> bytes:
        return self.model_dump_json().encode()

    @classmethod
    def from_bytes(cls, raw: bytes) -> Envelope:
        return cls.model_validate_json(raw)
