"""RunState: the materialized view of a run, folded from its event log (SPEC 16, 21).

The payload each event kind carries is the Pydantic model in :data:`app.domain.events.PAYLOAD_MODELS`;
the fold (:mod:`app.domain.state_fold`) never raises on a payload it cannot read, it records a warning.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.build_sheet import BuildSheet
from app.domain.debug import BeliefState, Hypothesis, ProbeRequest, ProbeResult
from app.domain.design import Measurement
from app.domain.human import HumanDecision
from app.domain.negotiation import ChoiceRule, DesignDecision, Dissent, Evaluation, Proposal, RoundResult
from app.domain.requirement import ConstraintPatch, RequirementCard
from app.domain.steps import EigRow, FixOut, Mismatch, ReactOut, UpdateOut

Phase = Literal["brief", "design", "build", "test", "debug", "fix", "report"]
PHASES: tuple[str, ...] = Phase.__args__  # type: ignore[attr-defined]
RunMode = Literal["live", "replay"]
#: what the run is doing right now (SPEC 16 GET /runs/{id}, 17.3): ``done`` / ``failed`` are terminal.
RunStatus = Literal["running", "paused", "waiting_human", "waiting_measurement", "done", "failed"]
RUN_STATUSES: tuple[str, ...] = RunStatus.__args__  # type: ignore[attr-defined]


class LLMCallsSummary(BaseModel):
    count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls_with_unknown_cost: int = 0
    models: dict[str, int] = Field(default_factory=dict, description="model name -> call count")


class CredibilitySnapshot(BaseModel):
    """One point of the credibility trajectory (SPEC 19.4), taken whenever an event carried new values."""

    seq: int
    round: int | None = None
    step: int | None = None
    values: dict[str, float]


class Escalation(BaseModel):
    """A request for a human decision (SPEC 11.1, 12.5); ``resolved_seq`` is set by the matching HumanDecided."""

    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)
    seq: int
    ts: str
    resolved_seq: int | None = None


class HumanDecisionRecord(BaseModel):
    seq: int
    ts: str
    escalation_seq: int | None = None
    decision: HumanDecision


class NewInformationRecord(BaseModel):
    seq: int
    ts: str
    kind: str
    round: int
    text: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    patch: ConstraintPatch | None = Field(default=None, description="kind=constraint: what changed")


class RateLimitRecord(BaseModel):
    seq: int
    ts: str
    agent: str | None = None
    status: str
    reset_at: str | None = None
    rate_limit_type: str | None = None
    utilization: float | None = None


class ReactionRecord(BaseModel):
    seq: int
    agent: str
    round: int
    reaction: ReactOut


class AgentUpdateRecord(BaseModel):
    seq: int
    agent: str
    step: int
    update: UpdateOut


class DiagnosisRecord(BaseModel):
    seq: int
    ts: str
    hypothesis_id: str
    posterior: float


class FixProposalRecord(BaseModel):
    seq: int
    agent: str
    fix: FixOut
    proposal_id: str | None = None
    design_id: str | None = None


class FixDecisionRecord(BaseModel):
    seq: int
    ts: str
    agent: str | None = None
    fix: FixOut | None = None
    rule: ChoiceRule
    accepted: bool = True
    note: str = ""
    chosen_proposal_id: str | None = None
    proposal_ids: dict[str, str] = Field(default_factory=dict)
    predicted_resolution: dict[str, bool] = Field(default_factory=dict)


class ResolvedRecord(BaseModel):
    seq: int
    ts: str
    verified: bool
    measurements: list[Measurement] = Field(default_factory=list)
    note: str = ""


class ErrorRecord(BaseModel):
    seq: int
    ts: str
    where: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    seq: int
    ts: str
    sender: str = Field(description='"user", "system" or an agent role')
    to: str = Field(default="room", description='"room" or an agent role')
    text: str
    advisory: bool = Field(default=False, description="agent replies never change protocol state")


class Bid(BaseModel):
    step: int
    agent: str
    preferred_probe: str
    why: str = ""


class RunState(BaseModel):
    run_id: str
    created_at: str | None = None
    mode: RunMode = "replay"
    scenario_id: str | None = None
    phase: Phase = "brief"
    status: RunStatus = "running"
    current_round: int = Field(default=0, description="latest phase-1 round seen in the log")
    current_step: int = Field(default=0, description="latest phase-2 probe step seen in the log")
    requirement: RequirementCard | None = None
    # phase 1
    proposals: dict[str, Proposal] = Field(default_factory=dict)
    evaluations: list[Evaluation] = Field(default_factory=list)
    round_results: list[RoundResult] = Field(default_factory=list)
    dissents: list[Dissent] = Field(default_factory=list)
    new_information: list[NewInformationRecord] = Field(default_factory=list)
    reactions: list[ReactionRecord] = Field(default_factory=list)
    credibility: dict[str, float] = Field(default_factory=dict, description="latest values")
    credibility_history: list[CredibilitySnapshot] = Field(default_factory=list)
    decision: DesignDecision | None = None
    build_sheet: BuildSheet | None = None
    # phase 2
    measurements: list[Measurement] = Field(default_factory=list)
    mismatches: list[Mismatch] = Field(default_factory=list)
    hypotheses: dict[str, Hypothesis] = Field(default_factory=dict, description="status tracks withdrawals")
    beliefs: list[BeliefState] = Field(default_factory=list)
    probe_options: list[EigRow] = Field(default_factory=list, description="latest EIG table")
    probe_options_by_step: dict[int, list[EigRow]] = Field(default_factory=dict, description="every EIG table")
    probe_requests: list[ProbeRequest] = Field(default_factory=list)
    probe_results: list[ProbeResult] = Field(default_factory=list)
    pending_probe_request_id: str | None = Field(default=None, description="requested, not yet measured")
    bids: list[Bid] = Field(default_factory=list)
    agent_updates: list[AgentUpdateRecord] = Field(default_factory=list)
    diagnosis: DiagnosisRecord | None = None
    fixes: list[FixProposalRecord] = Field(default_factory=list)
    fix_decision: FixDecisionRecord | None = None
    resolved: ResolvedRecord | None = None
    # humans and bookkeeping
    escalation: Escalation | None = Field(default=None, description="the pending one, if any")
    escalations: list[Escalation] = Field(default_factory=list, description="every escalation, with timestamps")
    human_decisions: list[HumanDecisionRecord] = Field(default_factory=list)
    chat: list[ChatMessage] = Field(default_factory=list)
    llm_calls: LLMCallsSummary = Field(default_factory=LLMCallsSummary)
    llm_calls_by_agent: dict[str, LLMCallsSummary] = Field(default_factory=dict)
    tool_call_count: int = 0
    tool_calls_by_agent: dict[str, int] = Field(default_factory=dict)
    sim_count: int = 0
    artifacts: dict[str, str] = Field(
        default_factory=dict,
        description='name -> path for GET /runs/{id}/artifacts/{name}: "schematic", "report.html", "report.pdf", "sim:<id>"',
    )
    report: dict[str, Any] | None = None
    errors: list[ErrorRecord] = Field(default_factory=list)
    paused: bool = False
    pause_reason: str | None = Field(default=None, description='"user" or "rate_limit" while paused')
    pause_reset_at: str | None = Field(default=None, description="rate_limit pause: when it can resume")
    rate_limit: RateLimitRecord | None = Field(default=None, description="latest RateLimited event")
    rate_limits: list[RateLimitRecord] = Field(default_factory=list)
    last_seq: int = 0
    fold_warnings: list[str] = Field(default_factory=list, description="payloads the fold could not read")
