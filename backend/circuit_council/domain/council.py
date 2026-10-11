"""Records of the council's work: proposals, evaluations, decisions, dissent and what everyone said."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from circuit_council.domain.circuit import Measurement
from circuit_council.domain.ids import new_id, utc_now

ChoiceRule = Literal["dominant", "nash", "human", "none"]
Phase = Literal["design", "fix"]
StatementKind = Literal["proposal", "evaluation", "veto", "dissent", "decision", "fix", "question", "answer", "system"]


class Proposal(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    phase: Phase = "design"
    round: int = Field(ge=0)
    agent: str
    version_id: str
    summary: str = ""
    expected: list[str] = Field(default_factory=list, description="what the numbers should show if it works")
    responding_to: list[str] = Field(default_factory=list, description="proposal ids this one answers")
    changes: str | None = Field(default=None, description="round 2+: what changed since the last round and why")


class Evaluation(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    phase: Phase = "design"
    round: int = Field(ge=0)
    agent: str
    proposal_id: str
    score: float = Field(ge=0.0, le=1.0, description="0..1 on this agent's own objective")
    hard_fail: bool = False
    hard_fail_reason: str | None = None
    evidence: list[Measurement]
    argument: str
    suggestion: str | None = None

    @field_validator("evidence")
    @classmethod
    def _non_empty(cls, v: list[Measurement]) -> list[Measurement]:
        if not v:
            raise ValueError("evidence must be non-empty")
        return v


class Dissent(BaseModel):
    agent: str
    chosen_id: str
    preferred_id: str
    margin: float
    statement: str


class RoundResult(BaseModel):
    phase: Phase = "design"
    round: int = Field(ge=0)
    proposal_ids: list[str]
    vetoed: dict[str, list[str]] = Field(default_factory=dict)
    pareto_ids: list[str] = Field(default_factory=list)
    chosen_id: str | None = None
    rule: ChoiceRule = "none"
    nash_products: dict[str, float] = Field(default_factory=dict)
    dissents: list[Dissent] = Field(default_factory=list)
    note: str = ""


class Decision(BaseModel):
    phase: Phase = "design"
    round: int = 0
    proposal_id: str
    version_id: str
    rule: ChoiceRule
    dissents: list[Dissent] = Field(default_factory=list)
    why: str = ""


class Statement(BaseModel):
    """One thing someone said, for the transcript and the report."""

    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    phase: str
    round: int = 0
    agent: str
    kind: StatementKind
    text: str
    refs: list[str] = Field(default_factory=list, description="proposal / version / check ids this is about")
