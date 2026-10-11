"""The event log vocabulary (SPEC 21): every state change is one ``Event`` whose ``payload`` is an instance
of the model in :data:`PAYLOAD_MODELS` for its kind. That table is the single schema the protocol emits,
the fold reads and the frontend projects (its TypeScript types are generated from these JSON schemas).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain.build_sheet import BuildSheet
from app.domain.debug import BeliefState, Hypothesis, ProbeRequest, ProbeResult
from app.domain.design import Measurement
from app.domain.human import EscalationKind, HumanDecision
from app.domain.negotiation import ChoiceRule, DesignDecision, Dissent, Evaluation, Proposal, RoundResult
from app.domain.requirement import ConstraintPatch, RequirementCard
from app.domain.serialize import jsonable
from app.domain.state import Phase, RunMode
from app.domain.steps import EigRow, FixOut, Mismatch, ReactOut, UpdateOut
from app.domain.tools import LLMCallRecord, ToolCallRecord

EventKind = Literal[
    "RunCreated",
    "RequirementConfirmed",
    "PhaseStarted",
    "ProposalSubmitted",
    "EvaluationSubmitted",
    "RoundResolved",
    "DissentRecorded",
    "NewInformation",
    "AgentReacted",
    "DesignDecided",
    "BuildSheetIssued",
    "MeasurementRecorded",
    "Mismatch",
    "HypothesisSubmitted",
    "ProbeOptionsComputed",
    "BidSubmitted",
    "ProbeRequested",
    "BeliefUpdated",
    "AgentUpdated",
    "Diagnosed",
    "Escalated",
    "HumanDecided",
    "FixProposed",
    "FixDecided",
    "Resolved",
    "ChatMessage",
    "ToolCall",
    "LLMCall",
    "SimRun",
    "ReportBuilt",
    "Error",
    # beyond the SPEC 21 minimum: pause/resume toggle (SPEC 17.3)
    "RunPaused",
    "RunResumed",
    # beyond the SPEC 21 minimum: subscription pacing (SPEC 6.2 RateLimitEvent, 10.4)
    "RateLimited",
]

EVENT_KINDS: tuple[str, ...] = EventKind.__args__  # type: ignore[attr-defined]

NewInformationKind = Literal["monte_carlo", "constraint", "scope_capture", "part_limit", "human_override", "fix"]
RateLimitStatus = Literal["allowed", "allowed_warning", "rejected"]
PauseReason = Literal["user", "rate_limit"]


class Event(BaseModel):
    """One line of ``events.jsonl``. ``payload`` is normalized to plain JSON on construction, so a sink that
    keeps events in memory (tests) sees exactly what the JSONL log would hold. Non-finite floats are written
    as the strings ``"NaN"`` / ``"Infinity"`` / ``"-Infinity"`` and read back as floats by the payload models."""

    model_config = ConfigDict(ser_json_inf_nan="strings")

    seq: int = Field(ge=1, description="1-based position in the run's log")
    ts: str = Field(description="UTC ISO-8601")
    run_id: str
    kind: EventKind
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("payload", mode="before")
    @classmethod
    def _plain_json(cls, v: Any) -> Any:
        return jsonable(v)


# --- payloads, one model per kind (named-key shape) -------------------------------------------------


class RunCreatedPayload(BaseModel):
    run_id: str | None = None
    mode: RunMode = "replay"
    scenario_id: str | None = None
    requirement: RequirementCard | None = None


class RequirementConfirmedPayload(BaseModel):
    requirement: RequirementCard


class PhaseStartedPayload(BaseModel):
    phase: Phase


class ProposalSubmittedPayload(BaseModel):
    proposal: Proposal


class EvaluationSubmittedPayload(BaseModel):
    evaluation: Evaluation


class RoundResolvedPayload(BaseModel):
    round_result: RoundResult
    credibility: dict[str, float] = Field(default_factory=dict, description="values after this round")


class DissentRecordedPayload(BaseModel):
    dissent: Dissent


class NewInformationPayload(BaseModel):
    kind: NewInformationKind
    round: int = Field(ge=0)
    text: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    patch: ConstraintPatch | None = Field(default=None, description="kind=constraint: what changed on the card")
    requirement: RequirementCard | None = Field(
        default=None, description="kind=constraint: the card after the patch; the fold replaces RunState.requirement"
    )


class AgentReactedPayload(BaseModel):
    agent: str
    round: int = Field(ge=0)
    reaction: ReactOut


class DesignDecidedPayload(BaseModel):
    decision: DesignDecision


class BuildSheetIssuedPayload(BaseModel):
    build_sheet: BuildSheet


class MeasurementRecordedPayload(BaseModel):
    measurement: Measurement
    result: ProbeResult | None = Field(default=None, description="the bench entry this measurement came from")


class MismatchPayload(BaseModel):
    mismatches: list[Mismatch] = Field(min_length=1)


class HypothesisSubmittedPayload(BaseModel):
    hypotheses: list[Hypothesis] = Field(min_length=1, description="with ids and priors set by the protocol")


class ProbeOptionsComputedPayload(BaseModel):
    step: int = Field(ge=0)
    options: list[EigRow] = Field(description="the EIG table, best first")


class BidSubmittedPayload(BaseModel):
    step: int = Field(ge=0)
    agent: str
    preferred_probe: str
    why: str = ""


class ProbeRequestedPayload(BaseModel):
    probe_request: ProbeRequest


class BeliefUpdatedPayload(BaseModel):
    belief: BeliefState


class AgentUpdatedPayload(BaseModel):
    agent: str
    step: int = Field(ge=0)
    update: UpdateOut
    credibility: dict[str, float] = Field(default_factory=dict, description="values after this update")


class DiagnosedPayload(BaseModel):
    hypothesis_id: str
    posterior: float = Field(ge=0.0, le=1.0)


class EscalatedPayload(BaseModel):
    kind: EscalationKind
    payload: dict[str, Any] = Field(default_factory=dict, description="what the UI shows (SPEC 11.1, 12.5)")


class HumanDecidedPayload(BaseModel):
    decision: HumanDecision
    escalation_seq: int | None = Field(default=None, description="seq of the Escalated event answered")


class FixProposedPayload(BaseModel):
    agent: str
    fix: FixOut
    proposal_id: str | None = Field(
        default=None, description="id the fix negotiation's EvaluationSubmitted events (round 0) refer to"
    )
    design_id: str | None = Field(default=None, description="the design to build after this fix")


class FixDecidedPayload(BaseModel):
    rule: ChoiceRule
    agent: str | None = None
    fix: FixOut | None = None
    accepted: bool = True
    note: str = ""
    chosen_proposal_id: str | None = None
    proposal_ids: dict[str, str] = Field(default_factory=dict, description="agent -> fix proposal id")
    predicted_resolution: dict[str, bool] = Field(
        default_factory=dict, description="agent -> whether its fix passed the protocol's predicted_resolution check"
    )


class ResolvedPayload(BaseModel):
    verified: bool
    measurements: list[Measurement] = Field(default_factory=list, description="verification probes")
    note: str = ""


class ChatMessagePayload(BaseModel):
    sender: str = Field(description='"user", "system" or an agent role')
    to: str = Field(default="room", description='"room" or an agent role')
    text: str
    advisory: bool = False


class SimRunPayload(BaseModel):
    sim_id: str
    analysis: str
    cached: bool = False
    latency_ms: int = 0
    design_id: str | None = None
    artifact: str | None = Field(default=None, description="path of the raw/cached result, if kept")


class RateLimitedPayload(BaseModel):
    """The agent_sdk backend's ``RateLimitEvent`` (SPEC 6.2, 10.4). ``allowed_warning`` lowers concurrency to
    1; ``rejected`` pauses the run (a ``RunPaused`` with ``reason="rate_limit"`` follows)."""

    agent: str | None = None
    status: RateLimitStatus
    reset_at: str | None = Field(default=None, description="UTC ISO-8601 when the window resets, if known")
    rate_limit_type: str | None = Field(default=None, description='e.g. "five_hour", "seven_day"')
    utilization: float | None = Field(default=None, ge=0.0, description="fraction of the window used")


class RunPausedPayload(BaseModel):
    reason: PauseReason = "user"
    reset_at: str | None = Field(default=None, description="rate_limit: when the run can resume (UTC ISO-8601)")


class ReportBuiltPayload(BaseModel):
    html_path: str
    pdf_path: str | None = None


class ErrorPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    where: str
    message: str
    fatal: bool = Field(default=False, description="True ends the run (RunState.status = failed)")


class EmptyPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")


PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "RunCreated": RunCreatedPayload,
    "RequirementConfirmed": RequirementConfirmedPayload,
    "PhaseStarted": PhaseStartedPayload,
    "ProposalSubmitted": ProposalSubmittedPayload,
    "EvaluationSubmitted": EvaluationSubmittedPayload,
    "RoundResolved": RoundResolvedPayload,
    "DissentRecorded": DissentRecordedPayload,
    "NewInformation": NewInformationPayload,
    "AgentReacted": AgentReactedPayload,
    "DesignDecided": DesignDecidedPayload,
    "BuildSheetIssued": BuildSheetIssuedPayload,
    "MeasurementRecorded": MeasurementRecordedPayload,
    "Mismatch": MismatchPayload,
    "HypothesisSubmitted": HypothesisSubmittedPayload,
    "ProbeOptionsComputed": ProbeOptionsComputedPayload,
    "BidSubmitted": BidSubmittedPayload,
    "ProbeRequested": ProbeRequestedPayload,
    "BeliefUpdated": BeliefUpdatedPayload,
    "AgentUpdated": AgentUpdatedPayload,
    "Diagnosed": DiagnosedPayload,
    "Escalated": EscalatedPayload,
    "HumanDecided": HumanDecidedPayload,
    "FixProposed": FixProposedPayload,
    "FixDecided": FixDecidedPayload,
    "Resolved": ResolvedPayload,
    "ChatMessage": ChatMessagePayload,
    "ToolCall": ToolCallRecord,
    "LLMCall": LLMCallRecord,
    "SimRun": SimRunPayload,
    "ReportBuilt": ReportBuiltPayload,
    "Error": ErrorPayload,
    "RunPaused": RunPausedPayload,
    "RunResumed": EmptyPayload,
    "RateLimited": RateLimitedPayload,
}


def validate_payload(kind: str, payload: Any) -> BaseModel:
    """Validate ``payload`` against the model for ``kind``. Raises ``pydantic.ValidationError`` / ``KeyError``."""
    return PAYLOAD_MODELS[kind].model_validate(payload)
