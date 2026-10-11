"""Phase-2 debug models (SPEC 7.5) and the probe-key string form (CLAUDE.md)."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.domain.design import (
    FaultKind,
    FaultMutation,
    Prediction,
    Stimulus,
    check_mutation_target,
    fill_mutation_target,
)
from app.domain.ids import new_id, utc_now

#: id of the "no fault / unmodeled" hypothesis the protocol always carries.
H0_ID = "h0"
#: fixed probe frequencies (Hz) from the stimulus menu contract.
PROBE_FREQS_HZ: tuple[float, ...] = (1500.0, 2000.0, 2500.0)

# matched against the lower-cased, stripped key (node names are lower-case; LLM bids may shout)
_PROBE_KEY_RE = re.compile(r"^(?P<node>[a-z0-9_]+)@(?:(?P<f>[0-9.]+(?:e[+-]?\d+)?)hz/(?P<amp>min|max)|dc)$")

HypothesisStatus = Literal["active", "withdrawn", "diagnosed"]


class Hypothesis(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    agent: str
    fault_kind: FaultKind
    location: str
    mutation: FaultMutation = Field(description="self-contained; mutation.target == location")
    statement: str
    prior: float = Field(default=0.0, ge=0.0, le=1.0, description="set by the protocol, not the agent")
    status: HypothesisStatus = Field(default="active", description="folded from AgentUpdated / Diagnosed events")
    step: int = Field(default=0, ge=0, description="debug step at which it was submitted (0 = initial round)")

    @model_validator(mode="before")
    @classmethod
    def _fill_target(cls, data: Any) -> Any:
        return fill_mutation_target(data)

    @model_validator(mode="after")
    def _target_matches_location(self) -> Hypothesis:
        check_mutation_target(self.location, self.mutation)
        return self


class ProbeOption(BaseModel):
    """One entry of the probe menu. The DC (operating point) probe has ``stimulus=None`` - its only form."""

    node: str
    stimulus: Stimulus | None = Field(default=None, description="None means the DC (operating point) probe")
    predictions: dict[str, Prediction] = Field(default_factory=dict, description="hypothesis id -> prediction")
    expected_info_gain_bits: float = 0.0

    @field_validator("stimulus", mode="after")
    @classmethod
    def _dc_is_none(cls, v: Stimulus | None) -> Stimulus | None:
        """A ``Stimulus(kind="dc")`` collapses to None so that equal probes compare equal."""
        return None if v is not None and v.kind == "dc" else v


class ProbeRequest(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    option: ProbeOption
    bidders: list[str] = Field(default_factory=list, description="agents that bid for this probe")
    instructions: str = Field(description="human-readable bench steps")
    step: int = Field(default=0, ge=0, description="debug step this probe belongs to")


class ProbeResult(BaseModel):
    request_id: str
    vpp: float | None = None
    dc: float | None = None
    freq_hz: float | None = None
    source: Literal["manual", "csv", "screenshot", "replay"]
    raw_ref: str | None = Field(default=None, description="path to the uploaded file, if any")
    confirmed_by_user: bool = False


class BeliefState(BaseModel):
    posteriors: dict[str, float] = Field(description="hypothesis id -> probability")
    entropy_bits: float = Field(ge=0)
    step: int = Field(ge=0)


class FixSpec(BaseModel):
    kind: Literal["component_change", "rewire", "accept_recalibrate"]
    component_ref: str | None = Field(default=None, description='e.g. "R_bpf2_R1" for component_change')
    new_value: float | None = Field(default=None, description="new ohms / farads for component_change")
    instruction: str = Field(default="", description="plain-English bench instruction")


# --- probe keys ----------------------------------------------------------------------------------


def _amp_label(amp_a: float, amp_min: float, amp_max: float) -> str:
    if math.isclose(amp_a, amp_min, rel_tol=1e-6, abs_tol=1e-15):
        return "min"
    if math.isclose(amp_a, amp_max, rel_tol=1e-6, abs_tol=1e-15):
        return "max"
    raise ValueError(f"stimulus amplitude {amp_a!r} is neither amp_min ({amp_min!r}) nor amp_max ({amp_max!r})")


def make_probe_key(node: str, stimulus: Stimulus | None, amp_min: float, amp_max: float) -> str:
    """``"{node}@{f_hz}Hz/{min|max}"`` for a sine stimulus, ``"{node}@dc"`` for None or a dc stimulus.

    The frequency is printed with 12 significant digits (``2000`` for the menu values) so that the key
    round-trips any frequency the protocol can hand out, not only the round ones.
    """
    if stimulus is None or stimulus.kind == "dc":
        return f"{node}@dc"
    return f"{node}@{stimulus.f_hz:.12g}Hz/{_amp_label(stimulus.amp_a, amp_min, amp_max)}"


def parse_probe_key(key: str, amp_min: float, amp_max: float) -> tuple[str, Stimulus | None]:
    """Inverse of :func:`make_probe_key`; case-insensitive. Raises ``ValueError`` on a malformed key."""
    m = _PROBE_KEY_RE.match(key.strip().lower())
    if m is None:
        raise ValueError(f"malformed probe key {key!r}; expected 'node@2000Hz/max' or 'node@dc'")
    node = m.group("node")
    if m.group("f") is None:
        return node, None
    amp = amp_min if m.group("amp") == "min" else amp_max
    return node, Stimulus(f_hz=float(m.group("f")), amp_a=amp, kind="sine")


def normalize_probe_key(key: str, amp_min: float, amp_max: float) -> str:
    """Canonical spelling of an LLM-supplied key (``'BPF1_OUT@2000HZ/MAX'`` -> ``'bpf1_out@2000Hz/max'``)."""
    node, stim = parse_probe_key(key, amp_min, amp_max)
    return make_probe_key(node, stim, amp_min, amp_max)


def stimulus_menu(
    amp_min: float, amp_max: float, freqs_hz: tuple[float, ...] = PROBE_FREQS_HZ
) -> list[Stimulus | None]:
    """The fixed probe stimulus menu: each frequency x {amp_min, amp_max}, then the DC probe (None)."""
    menu: list[Stimulus | None] = [
        Stimulus(f_hz=f, amp_a=amp, kind="sine") for f in freqs_hz for amp in (amp_min, amp_max)
    ]
    menu.append(None)
    return menu
