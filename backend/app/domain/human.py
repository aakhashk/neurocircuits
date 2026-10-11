"""Human decisions (SPEC 7.6) and the replay-mode answer policy (SPEC 15)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.debug import ProbeResult
from app.domain.design import Measurement, Prediction
from app.domain.steps import FixOut

# SPEC 7.6 plus "continue": the answer to an unmodeled / unidentifiable escalation that means
# "keep going (agents add hypotheses / next best probe)" rather than stop. See docs/decisions.md.
HumanDecisionKind = Literal[
    "pick_design", "override", "add_constraint", "probe_unreachable", "accept_fix", "continue", "stop"
]

# What the protocol can ask a HumanGate about (SPEC 11.1, 12.5, 12.6).
EscalationKind = Literal["pick_design", "unmodeled", "unidentifiable", "probe_unreachable", "accept_fix", "budget"]
ESCALATION_KINDS: tuple[str, ...] = EscalationKind.__args__  # type: ignore[attr-defined]


class HumanDecision(BaseModel):
    kind: HumanDecisionKind
    payload: dict = Field(default_factory=dict)
    note: str = ""


class ReplayPolicy(BaseModel):
    """How replay mode answers each escalation kind (SPEC 15). Typed so a typo in a scenario fails early."""

    pick_design: Literal["first_pareto", "last_pareto"] = "first_pareto"
    #: "physical_check" (default, docs/decisions.md): the replay bench technician does the separating check the
    #: card names and reports what a truthful technician would find on the fault-injected board (the gate needs
    #: the injected fault as ``truth``; without it, or with no check to do, it stops)
    unidentifiable: Literal["stop", "continue", "physical_check"] = "physical_check"
    unmodeled: Literal["stop", "continue"] = "stop"
    probe_unreachable: Literal["stop", "continue"] = "stop"
    accept_fix: Literal["accept", "reject"] = "accept"
    #: SPEC 12.5 probe budget used up: "continue" buys one more probe per answer
    budget: Literal["stop", "continue"] = "stop"


DEFAULT_REPLAY_POLICY: dict[str, str] = ReplayPolicy().model_dump()


# --- what each escalation shows the human (SPEC 11.1, 12.5, 12.6) -------------------------------------
#
# ``Escalated.payload`` stays a plain dict on the wire (the gate and the fold never reject an escalation);
# these models are the agreed shape per kind. The protocol builds them, the UI's DecisionCard and the report
# read them, and :func:`parse_escalation` validates one.


class PickDesignEscalation(BaseModel):
    """No dominant design (SPEC 11 step 5c, 11.1): the Pareto set for the user to pick from."""

    round: int = Field(default=0, ge=0)
    pareto_ids: list[str] = Field(min_length=1, description="proposal ids, best Nash product first")
    scores: dict[str, dict[str, float]] = Field(
        default_factory=dict, description="agent -> proposal id -> score (the UI's 2-D projection)"
    )
    stances: dict[str, dict[str, str]] = Field(
        default_factory=dict, description="agent -> proposal id -> one-line argument"
    )
    text: str = ""


class PhysicalCheck(BaseModel):
    """One tied hypothesis and the bench check that confirms or refutes it (lift and measure a part, measure a
    rail or reference pin, swap an op-amp section). The answer goes back as ``confirmed_hypothesis_id`` /
    ``refuted_hypothesis_ids`` in the ``continue`` decision."""

    hypothesis_id: str
    fault_kind: str
    location: str
    action: str = Field(default="", description="what to do at the bench, with the expected value")


class UnidentifiableEscalation(BaseModel):
    """Remaining probes cannot separate the leading hypotheses (SPEC 12.5)."""

    step: int = Field(default=0, ge=0)
    hypothesis_ids: list[str] = Field(default_factory=list, description="the tied hypotheses")
    posteriors: dict[str, float] = Field(default_factory=dict, description="hypothesis id -> p")
    max_eig_bits: float | None = Field(default=None, description="best remaining probe's expected gain")
    physical_action: str = Field(default="", description="what would separate them, e.g. lift a component")
    checks: list[PhysicalCheck] = Field(
        default_factory=list, description="one check per tied hypothesis (h0 has none); physical_action joins them"
    )
    text: str = ""


class BudgetEscalation(UnidentifiableEscalation):
    """The probe budget is used up without a diagnosis (SPEC 12.5): current posteriors, the leaders and the
    physical check that would separate them. ``continue`` buys one more probe."""

    probes_used: int = Field(default=0, ge=0)
    max_probes: int = Field(default=0, ge=0)


class UnmodeledEscalation(BaseModel):
    """Measurements match none of the hypotheses: ``h0`` leads (SPEC 12.5)."""

    step: int = Field(default=0, ge=0)
    posteriors: dict[str, float] = Field(default_factory=dict, description="hypothesis id -> p")
    probe_key: str | None = None
    result: ProbeResult | None = Field(default=None, description="the reading that no hypothesis explains")
    predictions: dict[str, Prediction] = Field(default_factory=dict, description="hypothesis id -> prediction")
    text: str = ""


class ProbeUnreachableEscalation(BaseModel):
    """The chosen probe cannot be taken on this board (``app.domain.errors.ProbeUnreachable``)."""

    step: int = Field(default=0, ge=0)
    request_id: str | None = None
    probe_key: str = ""
    node: str = ""
    reason: str = ""
    alternatives: list[str] = Field(default_factory=list, description="next best probe keys by EIG")
    text: str = ""


class AcceptFixEscalation(BaseModel):
    """The council's chosen fix, for the user to apply or reject (SPEC 12.6)."""

    agent: str | None = Field(default=None, description="role that proposed the chosen fix")
    fix: FixOut | None = None
    hypothesis_id: str | None = None
    predicted_resolution: list[Measurement] = Field(
        default_factory=list, description="what the fixed design predicts at the probes taken so far"
    )
    text: str = ""


ESCALATION_PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "pick_design": PickDesignEscalation,
    "unidentifiable": UnidentifiableEscalation,
    "unmodeled": UnmodeledEscalation,
    "probe_unreachable": ProbeUnreachableEscalation,
    "accept_fix": AcceptFixEscalation,
    "budget": BudgetEscalation,
}
assert set(ESCALATION_PAYLOAD_MODELS) == set(ESCALATION_KINDS)


def parse_escalation(kind: str, payload: dict[str, Any]) -> BaseModel:
    """The typed payload for ``kind``. Raises ``KeyError`` for an unknown kind, ``ValidationError`` otherwise."""
    return ESCALATION_PAYLOAD_MODELS[kind].model_validate(payload)
