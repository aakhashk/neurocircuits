"""The event log vocabulary. Every state change is one ``Event``; ``kind`` names it, ``payload`` is plain JSON."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from circuit_council.domain.serialize import jsonable

EVENT_KINDS: tuple[str, ...] = (
    "RunCreated",
    "PhaseStarted",
    "BriefDrafted",
    "HumanAsked",
    "HumanAnswered",
    "BriefConfirmed",
    "VersionCreated",
    "ProposalSubmitted",
    "ProposalChecked",
    "EvaluationSubmitted",
    "RoundResolved",
    "DissentRecorded",
    "DesignDecided",
    "VerificationDone",
    "FixRoundStarted",
    "FixDecided",
    "Statement",
    "StepStarted",
    "ToolCall",
    "LLMCall",
    "SimRun",
    "RateLimited",
    "Resolved",
    "Unresolved",
    "ReportBuilt",
    "Error",
    "RunStopped",
    "FabricOpened",
    "FabricClosed",
    "AsicUpdated",
    "AsicProgress",
)


class Event(BaseModel):
    model_config = ConfigDict(ser_json_inf_nan="strings")

    seq: int = Field(ge=1)
    ts: str
    run_id: str
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("payload", mode="before")
    @classmethod
    def _plain(cls, v: Any) -> Any:
        return jsonable(v)
