"""Agent step contracts (SPEC 10.1): what the protocol hands each agent and what it must return.

Output models are the structured-output schemas enforced by the LLM backends. Context models are
serialized into the step prompt (``StepContext.prompt_dict``), so they carry everything a stateless
per-step agent needs and nothing it does not (netlists are stripped: agents never see raw decks).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from app.domain.debug import BeliefState, FixSpec, Hypothesis, ProbeRequest, ProbeResult
from app.domain.design import (
    Design,
    FaultKind,
    FaultMutation,
    MeasurementName,
    Stimulus,
    check_mutation_target,
    fill_mutation_target,
)
from app.domain.negotiation import Evaluation, Proposal, RoundResult
from app.domain.requirement import RequirementCard

# --- phase 1 outputs -----------------------------------------------------------------------------


class StageSpec(BaseModel):
    stage_id: str
    template: str
    params: dict[str, float] = Field(default_factory=dict)
    components: dict[str, float] | None = Field(
        default=None,
        description="role -> value overrides (SPEC 8.2 'counter-propose component values'); None = solve from params",
    )


class ProposeOut(BaseModel):
    stages: list[StageSpec] = Field(min_length=1)
    rationale: str
    responding_to: list[str] = Field(default_factory=list)
    design_id: str | None = Field(
        default=None,
        description="id returned by compile_design for the design the agent simulated; the protocol prefers it",
    )


class EvaluateOut(BaseModel):
    """One agent's verdict on ONE proposal. Agents return these inside :class:`EvaluateAllOut`."""

    proposal_id: str = Field(description="the proposal this verdict is about (must be in the round)")
    score: float = Field(ge=0.0, le=1.0)
    hard_fail: bool
    hard_fail_reason: str | None = None
    evidence_measurement_ids: list[str] = Field(min_length=1)
    argument: str
    risk_kind: FaultKind | None = Field(default=None, description="fault kind this design is prone to, if any")


class EvaluateAllOut(BaseModel):
    """The EVALUATE step output: one LLM step per agent per round scoring EVERY proposal (SPEC 11 step 2),
    so the SPEC 10.3 budget (6 tool calls, 1 Monte Carlo per agent per round) is enforced once per round.
    Decision recorded in docs/decisions.md. The protocol drops verdicts whose ``proposal_id`` is unknown and
    treats a missing verdict for a proposal as "not scored" by that agent."""

    verdicts: list[EvaluateOut] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_proposals(self) -> EvaluateAllOut:
        ids = [v.proposal_id for v in self.verdicts]
        if len(ids) != len(set(ids)):
            raise ValueError("one verdict per proposal: duplicate proposal_id in verdicts")
        return self


PositionChange = Literal["unchanged", "softened", "reversed"]


class ReactOut(BaseModel):
    position_change: PositionChange
    statement: str
    new_proposal: ProposeOut | None = None


# --- phase 2 outputs -----------------------------------------------------------------------------


class HypothesisSpec(BaseModel):
    fault_kind: FaultKind
    location: str
    mutation: FaultMutation = Field(description="mutation.target must equal location (filled in when omitted)")
    statement: str

    @model_validator(mode="before")
    @classmethod
    def _fill_target(cls, data: Any) -> Any:
        return fill_mutation_target(data)

    @model_validator(mode="after")
    def _target_matches_location(self) -> HypothesisSpec:
        check_mutation_target(self.location, self.mutation)
        return self


class HypothesizeOut(BaseModel):
    hypotheses: list[HypothesisSpec] = Field(min_length=1, max_length=3)


class BidOut(BaseModel):
    preferred_probe: str = Field(description='a ProbeKey, e.g. "bpf1_out@2000Hz/max"')
    why: str


class UpdateOut(BaseModel):
    """Informational for the fold except ``withdraw_hypothesis_ids``; the protocol emits a separate
    ``HypothesisSubmitted`` (with id and prior) for every entry of ``new_hypotheses``."""

    statement: str
    withdraw_hypothesis_ids: list[str] = Field(default_factory=list)
    new_hypotheses: list[HypothesisSpec] = Field(default_factory=list)


class FixOut(BaseModel):
    fix: FixSpec
    rationale: str


# --- shared context pieces -----------------------------------------------------------------------


class AgentReaction(BaseModel):
    agent: str
    round: int
    reaction: ReactOut


class Mismatch(BaseModel):
    """One acceptance probe whose bench reading fell outside the predicted band (SPEC 12.1)."""

    name: MeasurementName
    node: str | None = None
    stimulus: Stimulus | None = None
    predicted_mean: float
    predicted_sigma: float = Field(ge=0)
    measured: float
    unit: str


class ProbeHistoryEntry(BaseModel):
    request: ProbeRequest
    result: ProbeResult
    belief_after: BeliefState | None = None


class EigRow(BaseModel):
    probe_key: str
    eig_bits: float


class FixAttempt(BaseModel):
    """A fix that was applied without resolving the mismatch: the "fix as new information" a re-entered
    phase 2 hands the agents (SPEC 12.6). Its probes were read on the board as it was *before* the fix, so
    they are context, not evidence about the current board."""

    agent: str | None = Field(default=None, description="role whose fix was applied")
    fix: FixOut
    diagnosis: Hypothesis | None = Field(default=None, description="the leading hypothesis the fix was meant to cure")
    probe_history: list[ProbeHistoryEntry] = Field(default_factory=list, description="probes taken before the fix")
    mismatches_after: list[Mismatch] = Field(
        default_factory=list, description="acceptance probes still out of band after the fix"
    )


def _strip_keys(value: Any, keys: frozenset[str]) -> Any:
    if isinstance(value, dict):
        return {k: _strip_keys(v, keys) for k, v in value.items() if k not in keys}
    if isinstance(value, list):
        return [_strip_keys(v, keys) for v in value]
    return value


class StepContext(BaseModel):
    """Base of every context model: ``prompt_dict`` is what the backends serialize into the step prompt."""

    PROMPT_EXCLUDED_KEYS: ClassVar[frozenset[str]] = frozenset({"netlist"})

    def prompt_dict(self) -> dict[str, Any]:
        """JSON-ready dict with raw netlists removed (SPEC 9.5: agents never need them)."""
        return _strip_keys(self.model_dump(mode="json"), self.PROMPT_EXCLUDED_KEYS)


# --- phase 1 contexts ----------------------------------------------------------------------------


class ProposeContext(StepContext):
    requirement: RequirementCard
    round: int
    seeded_designs: list[Design] = Field(default_factory=list, description="round 1: protocol-seeded menu")
    prior_proposals: list[Proposal] = Field(default_factory=list)
    evaluations: list[Evaluation] = Field(default_factory=list, description="evaluations the agent should see")
    previous_round: RoundResult | None = Field(default=None, description="what was chosen last round, to counter")
    reactions: list[AgentReaction] = Field(default_factory=list)
    hard_fail_reasons: list[str] = Field(default_factory=list, description="broadcast veto reasons")


class EvaluateContext(StepContext):
    """The protocol calls ``evaluate`` ONCE per agent per round (SPEC 11 step 2) with every proposal of the
    round; the agent returns an :class:`EvaluateAllOut` with one verdict per proposal (including its own)."""

    requirement: RequirementCard
    round: int
    proposals: list[Proposal] = Field(min_length=1, description="every proposal in this round")
    own_proposal_id: str | None = None
    hard_fail_reasons: list[str] = Field(default_factory=list, description="veto reasons broadcast last round")


class ReactContext(StepContext):
    requirement: RequirementCard
    round: int
    new_information: dict = Field(description="the NewInformation payload: kind, text, data")
    current_choice: Design | None = None
    proposals: list[Proposal] = Field(default_factory=list, description="the proposals under discussion")
    own_evaluations: list[Evaluation] = Field(
        default_factory=list, description="this agent's own scores so far: the stance it is reacting from"
    )


# --- phase 2 contexts ----------------------------------------------------------------------------


class HypothesizeContext(StepContext):
    requirement: RequirementCard
    design: Design
    mismatches: list[Mismatch] = Field(default_factory=list)
    probe_history: list[ProbeHistoryEntry] = Field(default_factory=list)
    existing_hypotheses: list[Hypothesis] = Field(
        default_factory=list, description="hypotheses already on the table (so agents add, not repeat)"
    )
    beliefs: BeliefState | None = Field(default=None, description="current posteriors; None before the first probe")
    prior_attempts: list[FixAttempt] = Field(
        default_factory=list, description="fixes already applied that did not resolve the mismatch (SPEC 12.6)"
    )


class BidContext(StepContext):
    requirement: RequirementCard
    design: Design
    eig_table: list[EigRow]
    hypotheses: list[Hypothesis]
    beliefs: BeliefState


class UpdateContext(StepContext):
    requirement: RequirementCard
    design: Design
    probe_request: ProbeRequest
    result: ProbeResult
    belief_before: BeliefState
    belief_after: BeliefState
    hypotheses: list[Hypothesis] = Field(default_factory=list, description="every hypothesis, with status")
    probe_history: list[ProbeHistoryEntry] = Field(default_factory=list)


class FixContext(StepContext):
    requirement: RequirementCard
    leading_hypothesis: Hypothesis
    design: Design
    beliefs: BeliefState
    probe_history: list[ProbeHistoryEntry] = Field(default_factory=list)
