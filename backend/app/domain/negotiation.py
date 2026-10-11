"""Phase-1 negotiation models (SPEC 7.4, 11.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.domain.design import Design, FaultKind, McSummary, Measurement
from app.domain.ids import new_id, utc_now
from app.domain.requirement import RequirementCard

ChoiceRule = Literal["dominant", "nash", "human", "none"]


class Proposal(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    round: int = Field(ge=0)
    agent: str = Field(description='role id, or "seed" for protocol-seeded designs')
    design: Design
    rationale: str = Field(description="plain English, at most about 120 words")
    responding_to: list[str] = Field(default_factory=list, description="proposal ids this one counters")


class Evaluation(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    proposal_id: str
    agent: str
    round: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0, description="0..1 on this agent's own objective")
    hard_fail: bool
    hard_fail_reason: str | None = None
    evidence: list[Measurement]
    argument: str = Field(description="plain English, at most about 80 words")
    risk_kind: FaultKind | None = Field(
        default=None, description="fault kind this agent warns the design is prone to (SPEC 19.7 dissent link)"
    )

    @field_validator("evidence")
    @classmethod
    def _evidence_non_empty(cls, v: list[Measurement]) -> list[Measurement]:
        if not v:
            raise ValueError("evidence must be non-empty: every evaluation needs at least one measurement")
        return v


class Dissent(BaseModel):
    agent: str
    chosen_id: str
    preferred_id: str
    margin: float = Field(description="agent's score for preferred minus its score for chosen")
    statement: str
    risk_kind: FaultKind | None = Field(
        default=None, description="machine-readable risk from the agent's evaluation, for the report's warning link"
    )


class RoundResult(BaseModel):
    round: int = Field(ge=0)
    proposals: list[Proposal]
    evaluations: list[Evaluation]
    pareto_ids: list[str] = Field(default_factory=list)
    chosen_id: str | None = None
    rule_applied: ChoiceRule
    dissents: list[Dissent] = Field(default_factory=list)


class DesignDecision(BaseModel):
    design: Design
    rule: ChoiceRule
    dissents: list[Dissent] = Field(default_factory=list)
    round_results: list[RoundResult] = Field(default_factory=list)
    mc_summary: McSummary | None = Field(default=None, description="Monte Carlo summary of the chosen design")
    requirement: RequirementCard | None = Field(
        default=None, description="the card as amended by constraint events: what phase 2 and acceptance must use"
    )
    stopped: bool = Field(
        default=False,
        description="the human stopped the run during phase 1: nothing was decided and nothing should be built",
    )
