"""What an agent step receives (a context) and must return (an output). These are the only shapes a model sees."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from circuit_council.domain.brief import Answer, Brief, one_line
from circuit_council.domain.circuit import CheckResult

STEP_KINDS: tuple[str, ...] = ("intake", "propose", "evaluate", "fix")


# --- contexts ------------------------------------------------------------------------------------------------


class StepContext(BaseModel):
    step: str
    round: int = 0


class IntakeContext(StepContext):
    step: Literal["intake"] = "intake"
    request: str
    answers: list[Answer] = Field(default_factory=list)
    draft: Brief | None = Field(default=None, description="the earlier draft, when answers arrived")


class ArgumentView(BaseModel):
    agent: str
    score: float | None = None
    hard_fail: bool = False
    hard_fail_reason: str | None = None
    argument: str = ""
    suggestion: str | None = None


class ProposalView(BaseModel):
    """How one proposal is shown to other agents: the netlist and what was said about it."""

    id: str
    agent: str
    round: int = 0
    label: str
    approach: str
    rationale: str = ""
    netlist: str
    expected: list[str] = Field(default_factory=list)
    changes: str | None = None
    responding_to: list[str] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list, description="the brief's checks run on it (when run)")
    arguments: list[ArgumentView] = Field(default_factory=list)
    chosen: bool = False
    vetoed_by: list[str] = Field(default_factory=list)
    outcome: str | None = Field(default=None, description="fix rounds: what became of this earlier fix and why")


class ProposeContext(StepContext):
    step: Literal["propose"] = "propose"
    brief: Brief
    previous: list[ProposalView] = Field(default_factory=list, description="last round's proposals, with verdicts")
    own_previous_id: str | None = None
    last_chosen_id: str | None = None
    vetoes: list[str] = Field(default_factory=list)


class EvaluateContext(StepContext):
    step: Literal["evaluate"] = "evaluate"
    phase: Literal["design", "fix"] = "design"
    brief: Brief
    proposals: list[ProposalView] = Field(min_length=1)
    own_proposal_id: str | None = None
    failing_before: list[CheckResult] = Field(default_factory=list, description="fix phase: what must be fixed")


class FixContext(StepContext):
    step: Literal["fix"] = "fix"
    brief: Brief
    version: ProposalView
    failing: list[CheckResult]
    verification_summary: str = ""
    previous_fixes: list[ProposalView] = Field(default_factory=list, description="fixes already tried and why each was not kept; do not propose them again")


# --- outputs -------------------------------------------------------------------------------------------------


class ProposeOut(BaseModel):
    label: str = Field(max_length=60, description="short name of the approach, e.g. 'Sallen-Key 2nd order'")
    approach: str = Field(max_length=500, description="the idea in one or two sentences")
    rationale: str = Field(max_length=1500, description="why it meets the brief; cite tool numbers")
    netlist: str = Field(min_length=10, description="complete ngspice netlist using the brief's node names")
    schematic_code: str = Field(default="", description="optional schemdraw code; the report draws the schematic from the netlist itself")
    expected: list[str] = Field(default_factory=list, max_length=8, description="what the checks should read")
    responding_to: list[str] = Field(default_factory=list, description="proposal ids this answers (round 2+)")
    changes: str | None = Field(default=None, max_length=600, description="round 2+: what changed and why")

    @field_validator("label")
    @classmethod
    def _label_one_line(cls, v: str) -> str:
        return one_line(v)


class Verdict(BaseModel):
    proposal_id: str
    score: float = Field(ge=0.0, le=1.0)
    hard_fail: bool = False
    hard_fail_reason: str | None = None
    evidence_measurement_ids: list[str] = Field(min_length=1)
    argument: str = Field(max_length=700)
    suggestion: str | None = Field(default=None, max_length=400)


class EvaluateOut(BaseModel):
    verdicts: list[Verdict] = Field(min_length=1)

    @field_validator("verdicts")
    @classmethod
    def _unique(cls, v: list[Verdict]) -> list[Verdict]:
        ids = [x.proposal_id for x in v]
        if len(set(ids)) != len(ids):
            raise ValueError("one verdict per proposal")
        return v


class FixOut(BaseModel):
    label: str = Field(max_length=60)
    approach: str = Field(max_length=500, description="what is changed and why it fixes the failing checks")
    rationale: str = Field(max_length=1500)
    netlist: str = Field(min_length=10)
    schematic_code: str = Field(default="", description="optional schemdraw code; the report draws the schematic from the netlist itself")
    targets: list[str] = Field(default_factory=list, description="check ids this fix addresses")
    expected: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("label")
    @classmethod
    def _label_one_line(cls, v: str) -> str:
        return one_line(v)


OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "intake": Brief,
    "propose": ProposeOut,
    "evaluate": EvaluateOut,
    "fix": FixOut,
}
