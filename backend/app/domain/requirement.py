"""Requirement card (SPEC 7.1): the contract every agent evaluates against."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.domain.ids import new_id, utc_now


class InputSignal(BaseModel):
    kind: Literal["photodiode_current"] = "photodiode_current"
    amp_min_a: float = Field(gt=0, description="smallest photodiode current amplitude, amperes")
    amp_max_a: float = Field(gt=0, description="largest photodiode current amplitude, amperes")

    @model_validator(mode="after")
    def _ordered(self) -> InputSignal:
        if self.amp_min_a > self.amp_max_a:
            raise ValueError("amp_min_a must not exceed amp_max_a")
        return self


class AvailableParts(BaseModel):
    resistors: list[float] = Field(min_length=1, description="ohms")
    capacitors: list[float] = Field(min_length=1, description="farads")
    series: str = "E12"


class RequirementCard(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    title: str
    target_f0_hz: float = Field(gt=0)
    reject_f_hz: list[float] = Field(min_length=1)
    min_rejection_db: float
    supply_v: float = Field(gt=0)
    opamp: str
    opamp_gbw_hz: float = Field(gt=0)
    input_signal: InputSignal
    max_output_v: float
    detect_threshold_v: float
    tolerance_r: float = 0.05
    tolerance_c: float = 0.10
    min_yield: float = 0.90
    available_values: AvailableParts
    notes: str = ""
    hard_constraints: list[str] = Field(
        default_factory=list, description="plain-English mirrors of the hard fields; generated when empty"
    )
    soft_preferences: list[str] = Field(
        default_factory=list, description="plain-English mirrors of the soft fields; generated when empty"
    )

    @model_validator(mode="after")
    def _fill_mirrors(self) -> RequirementCard:
        """SPEC 7.1 wants both lists filled; a card typed in the UI may omit them, so they are derived."""
        if not self.hard_constraints:
            self.hard_constraints = self.derived_hard_constraints()
        if not self.soft_preferences:
            self.soft_preferences = self.derived_soft_preferences()
        return self

    def derived_hard_constraints(self) -> list[str]:
        rejects = ", ".join(f"{f:g} Hz" for f in self.reject_f_hz)
        return [
            f"Rejection of at least {self.min_rejection_db:g} dB at {rejects} relative to {self.target_f0_hz:g} Hz",
            f"No clipping below {self.max_output_v:g} V with the largest input ({self.input_signal.amp_max_a:g} A)",
            f"Detector output above {self.detect_threshold_v:g} V at {self.target_f0_hz:g} Hz with the "
            f"smallest input ({self.input_signal.amp_min_a:g} A)",
            f"Every component value must be in the kit ({self.available_values.series} series; the TIA's "
            "compensation capacitor excepted)",
        ]

    def derived_soft_preferences(self) -> list[str]:
        return [
            f"Monte Carlo yield of at least {self.min_yield:.0%} with {self.tolerance_r:.0%} resistors and "
            f"{self.tolerance_c:.0%} capacitors",
            "Fewer op-amps and fewer distinct part values are better",
        ]


class ConstraintPatch(BaseModel):
    """What a ``constraint`` new-information event changes on the card (SPEC 13, 16 ``POST /constraint``).

    Every field is optional; only the ones given are applied. Unknown keys are rejected so a typo in a
    scenario script or an API call fails loudly instead of silently changing nothing.
    """

    model_config = ConfigDict(extra="forbid")

    available_capacitors_f: list[float] | None = Field(default=None, min_length=1, description="farads")
    available_resistors_ohm: list[float] | None = Field(default=None, min_length=1, description="ohms")
    min_rejection_db: float | None = None
    max_output_v: float | None = None
    detect_threshold_v: float | None = None
    opamp_gbw_hz: float | None = Field(default=None, gt=0)
    notes: str | None = Field(default=None, description="appended to the card's notes")

    #: card fields the plain-English mirrors describe; a change here regenerates them
    MIRRORED_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"available_capacitors_f", "available_resistors_ohm", "min_rejection_db", "max_output_v", "detect_threshold_v"}
    )

    def changes(self) -> dict[str, object]:
        """The fields that are set, by name."""
        return {k: v for k, v in self.model_dump().items() if v is not None}

    @property
    def is_empty(self) -> bool:
        return not self.changes()


def apply_patch(requirement: RequirementCard, patch: ConstraintPatch) -> RequirementCard:
    """A new card with ``patch`` applied; the input is not modified.

    The card keeps its ``id`` / ``created_at`` (it is the same requirement, amended mid-run). When a hard
    field changes, ``hard_constraints`` / ``soft_preferences`` are regenerated so the UI card never shows
    the old numbers; a patch that only adds notes leaves them alone. ``notes`` are appended, not replaced.
    """
    changes = patch.changes()
    card = requirement.model_copy(deep=True)
    parts = card.available_values
    if "available_capacitors_f" in changes:
        parts.capacitors = list(patch.available_capacitors_f or [])
    if "available_resistors_ohm" in changes:
        parts.resistors = list(patch.available_resistors_ohm or [])
    for name in ("min_rejection_db", "max_output_v", "detect_threshold_v", "opamp_gbw_hz"):
        if name in changes:
            setattr(card, name, changes[name])
    if patch.notes:
        card.notes = f"{card.notes}\n{patch.notes}".strip() if card.notes else patch.notes
    if ConstraintPatch.MIRRORED_FIELDS & set(changes):
        card.hard_constraints = card.derived_hard_constraints()
        card.soft_preferences = card.derived_soft_preferences()
    return RequirementCard.model_validate(card.model_dump())
