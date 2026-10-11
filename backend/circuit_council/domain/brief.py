"""The brief: what the person asked for, turned into node names, test conditions and measurable checks.

The intake step (one model call) drafts it from the request; the person answers its questions and confirms.
From then on every agent designs against the same brief and every verification runs the same analyses.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Analysis = Literal["tran", "ac", "op"]
NodeRole = Literal["input", "output", "supply", "reference", "internal"]
Comparator = Literal["<", "<=", ">", ">=", "between", "within"]

TRAN_METRICS: tuple[str, ...] = (
    "vmax", "vmin", "vpp", "vmean", "vrms", "freq_hz", "period_s", "duty", "rise_time_s", "fall_time_s",
    "overshoot_pct",
)  # fmt: skip
AC_METRICS: tuple[str, ...] = (
    "gain_db", "phase_deg", "f_3db_hz", "f_3db_low_hz", "f_3db_high_hz", "f_peak_hz", "peak_db", "gain_max_db",
    "bandwidth_hz", "f_notch_hz", "notch_depth_db",
)  # fmt: skip
OP_METRICS: tuple[str, ...] = ("v", "i", "power_w")
METRICS_BY_ANALYSIS: dict[str, tuple[str, ...]] = {"tran": TRAN_METRICS, "ac": AC_METRICS, "op": OP_METRICS}
ALL_METRICS: tuple[str, ...] = TRAN_METRICS + AC_METRICS + OP_METRICS
#: metrics that need ``at_hz``
AT_FREQUENCY_METRICS: frozenset[str] = frozenset({"gain_db", "phase_deg"})
#: transient metrics of a step response: measured from t = 0 unless the analysis sets ``measure_from``
STEP_METRICS: frozenset[str] = frozenset({"overshoot_pct", "rise_time_s", "fall_time_s"})
#: newlines and other control characters: never allowed in a one-line text that can reach a deck
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")
UNITS: dict[str, str] = {
    "vmax": "V", "vmin": "V", "vpp": "V", "vmean": "V", "vrms": "V", "freq_hz": "Hz", "period_s": "s",
    "duty": "", "rise_time_s": "s", "fall_time_s": "s", "overshoot_pct": "%", "gain_db": "dB", "phase_deg": "deg",
    "f_3db_hz": "Hz", "f_3db_low_hz": "Hz", "f_3db_high_hz": "Hz", "f_peak_hz": "Hz", "peak_db": "dB",
    "gain_max_db": "dB", "bandwidth_hz": "Hz", "f_notch_hz": "Hz", "notch_depth_db": "dB", "v": "V", "i": "A",
    "power_w": "W",
}  # fmt: skip

Metric = Literal[
    "vmax", "vmin", "vpp", "vmean", "vrms", "freq_hz", "period_s", "duty", "rise_time_s", "fall_time_s",
    "overshoot_pct", "gain_db", "phase_deg", "f_3db_hz", "f_3db_low_hz", "f_3db_high_hz", "f_peak_hz", "peak_db",
    "gain_max_db", "bandwidth_hz", "f_notch_hz", "notch_depth_db", "v", "i", "power_w",
]  # fmt: skip
#: angles: compared modulo 360 degrees
ANGLE_METRICS: frozenset[str] = frozenset({"phase_deg"})


def _wrap180(x: float) -> float:
    y = (x + 180.0) % 360.0 - 180.0
    return 180.0 if y == -180.0 else y


def _node(name: str) -> str:
    n = str(name).strip().lower()
    if n.startswith("v(") and n.endswith(")"):
        n = n[2:-1]
    if not n:
        raise ValueError("node name is empty")
    if any(ch.isspace() for ch in n):
        raise ValueError(f"node name {name!r} contains whitespace")
    return n


def one_line(value: str) -> str:
    """Validator for short labels and titles: one line, no control characters (a title is written into the deck)."""
    if _CONTROL_RE.search(value):
        raise ValueError("must be a single line without control characters")
    return value


def fmt_si(value: float, unit: str = "") -> str:
    """``1200 Hz`` -> ``1.2 kHz``; plain numbers for unitless values."""
    if value is None or not math.isfinite(value):
        return "n/a"
    if unit in ("", "%", "dB", "deg"):
        text = f"{value:.3g}" if abs(value) < 1e4 else f"{value:.4g}"
        return f"{text}{' ' + unit if unit and unit != '%' else unit}"
    prefixes = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")]
    mag = abs(value)
    if mag == 0.0:
        return f"0 {unit}"
    for scale, prefix in prefixes:
        if mag >= scale * 0.9999:
            return f"{value / scale:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


class NodeSpec(BaseModel):
    """A named node every proposal must use (so checks and plots mean the same thing for every design)."""

    name: str = Field(description="lower-case SPICE node name, e.g. in, out, vcc")
    role: NodeRole = "internal"
    description: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _norm(cls, v: str) -> str:
        return _node(v)


class KeyNumber(BaseModel):
    name: str
    value: float
    unit: str = ""


class AnalysisSpec(BaseModel):
    """One ngspice analysis every proposal is run through. One per kind."""

    kind: Analysis
    description: str = ""
    t_stop: float | None = Field(default=None, gt=0, description="transient end time, s")
    t_step: float | None = Field(default=None, gt=0, description="transient max step, s (default t_stop/2000)")
    measure_from: float | None = Field(
        default=None, ge=0,
        description="ignore the transient before this time, s (unset: t_stop/2, or 0 for rise/fall/overshoot checks)",
    )  # fmt: skip
    f_start: float | None = Field(default=None, gt=0)
    f_stop: float | None = Field(default=None, gt=0)
    points_per_decade: int = Field(default=30, ge=5, le=200)
    input_node: str | None = Field(default=None, description="AC: gains are V(node)/V(input_node); None = V(node)")

    @field_validator("input_node", mode="before")
    @classmethod
    def _norm(cls, v: str | None) -> str | None:
        return _node(v) if v else None

    @model_validator(mode="after")
    def _complete(self) -> AnalysisSpec:
        if self.kind == "tran":
            if self.t_stop is None:
                raise ValueError("a transient analysis needs t_stop")
            if self.t_step is None:
                self.t_step = self.t_stop / 2000
            if self.t_step > self.t_stop / 10:
                self.t_step = self.t_stop / 2000
            if self.measure_from is not None and self.measure_from >= self.t_stop:
                raise ValueError("measure_from must be before t_stop")
        elif self.kind == "ac":
            self.f_start = self.f_start or 1.0
            self.f_stop = self.f_stop or 1e6
            if self.f_start >= self.f_stop:
                raise ValueError("ac analysis needs f_start < f_stop")
        return self

    def window_start(self, metric: str | None = None) -> float:
        """Where transient measurements start: ``measure_from`` when set; otherwise 0 for step-response metrics
        (the step is usually at the start) and ``t_stop / 2`` for everything else (skip the start-up)."""
        if self.measure_from is not None:
            return self.measure_from
        if metric in STEP_METRICS or self.t_stop is None:
            return 0.0
        return self.t_stop / 2

    def line(self) -> str:
        if self.kind == "tran":
            return f".tran {self.t_step:g} {self.t_stop:g}"
        if self.kind == "ac":
            return f".ac dec {self.points_per_decade} {self.f_start:g} {self.f_stop:g}"
        return ".op"


class Check(BaseModel):
    """One measurable pass/fail statement about the circuit. Every number in a check is the person's target;
    every measured value comes from a simulation."""

    id: str = ""
    name: str
    analysis: Analysis
    node: str = Field(description="node to measure; for metric 'i' the name of the source, e.g. vcc")
    metric: Metric
    comparator: Comparator
    value: float
    value2: float | None = Field(default=None, description="upper bound for 'between'")
    tolerance: float | None = Field(default=None, gt=0, le=1, description="relative tolerance for 'within'")
    unit: str = ""
    at_hz: float | None = Field(default=None, gt=0, description="frequency for gain_db / phase_deg")
    hard: bool = Field(default=True, description="a failed hard check vetoes a design; soft checks only score")
    why: str = ""

    @field_validator("node", mode="before")
    @classmethod
    def _norm(cls, v: str) -> str:
        return _node(v)

    @model_validator(mode="after")
    def _consistent(self) -> Check:
        if self.metric not in METRICS_BY_ANALYSIS[self.analysis]:
            raise ValueError(f"metric {self.metric!r} is not a {self.analysis} metric")
        if self.metric in AT_FREQUENCY_METRICS and self.at_hz is None:
            raise ValueError(f"metric {self.metric!r} needs at_hz")
        if self.comparator == "between":
            if self.value2 is None:
                raise ValueError("'between' needs value2")
            if self.value2 < self.value:
                self.value, self.value2 = self.value2, self.value
        if self.comparator == "within" and self.tolerance is None:
            self.tolerance = 0.1
        if not self.unit:
            self.unit = UNITS.get(self.metric, "")
        return self

    def target_text(self) -> str:
        u = self.unit
        if self.comparator == "between":
            return f"between {fmt_si(self.value, u)} and {fmt_si(self.value2 or self.value, u)}"
        if self.comparator == "within":
            return f"within {100 * (self.tolerance or 0):.0f}% of {fmt_si(self.value, u)}"
        return f"{self.comparator} {fmt_si(self.value, u)}"

    def where_text(self) -> str:
        if self.metric == "i":
            return f"current delivered by source {self.node} (positive when the source supplies power, whatever its polarity) ({self.analysis})"
        if self.metric == "power_w":
            return f"power delivered by source {self.node} (positive when it supplies power, negative when it absorbs it) ({self.analysis})"
        at = f" at {fmt_si(self.at_hz, 'Hz')}" if self.at_hz else ""
        return f"{self.metric} of {self.node}{at} ({self.analysis})"

    def _center(self) -> float:
        return 0.5 * (self.value + self.value2) if self.comparator == "between" and self.value2 is not None else self.value

    def passes(self, measured: float | None) -> bool | None:
        if measured is None or not math.isfinite(measured):
            return None
        c, v = self.comparator, self.value
        if self.metric in ANGLE_METRICS:
            # the same phase can read +179 or -181 deg: compare the turn of it closest to the target
            measured = self._center() + _wrap180(measured - self._center())
        if c == "<":
            return measured < v
        if c == "<=":
            return measured <= v
        if c == ">":
            return measured > v
        if c == ">=":
            return measured >= v
        if c == "between":
            return v <= measured <= (self.value2 if self.value2 is not None else v)
        tol = self.tolerance or 0.1
        return abs(measured - v) <= tol * abs(v) if v != 0 else abs(measured) <= tol

    def passes_bound(self, op: str, bound: float) -> bool | None:
        """The verdict when the value is only known to be at least (``op`` ">=") or at most (``op`` "<=")
        ``bound``, e.g. a corner beyond the end of the sweep. None when the bound does not settle the check."""
        if not math.isfinite(bound):
            return None
        c, v = self.comparator, self.value
        hi_target = self.value2 if c == "between" and self.value2 is not None else v
        tol = (self.tolerance or 0.1) * (abs(v) if v != 0 else 1.0)
        if op == ">=":  # the true value is at least ``bound``
            settles = {">": (bound > v, True), ">=": (bound >= v, True), "<": (bound >= v, False), "<=": (bound > v, False),
                       "between": (bound > hi_target, False), "within": (bound > v + tol, False)}  # fmt: skip
        else:  # the true value is at most ``bound``
            settles = {"<": (bound < v, True), "<=": (bound <= v, True), ">": (bound <= v, False), ">=": (bound < v, False),
                       "between": (bound < v, False), "within": (bound < v - tol, False)}  # fmt: skip
        decided, verdict = settles[c]
        return verdict if decided else None


class Question(BaseModel):
    id: str = ""
    text: str
    why: str = ""
    default: str = Field(description="the answer assumed when the person does not reply")


class Answer(BaseModel):
    question_id: str
    text: str


class Brief(BaseModel):
    title: str = Field(max_length=80, description="one line")
    request: str = Field(default="", description="the person's words, verbatim")
    purpose: str = Field(description="one or two sentences: what the circuit is for")
    nodes: list[NodeSpec] = Field(min_length=1)
    supply: str = Field(description="e.g. 'single 5 V', 'dual +-12 V', 'none (passive)'")
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    test_conditions: list[str] = Field(
        default_factory=list,
        description="the sources every proposal must include, in words, e.g. 'VIN: 1 Vpp 1 kHz sine at in'",
    )
    constraints: list[str] = Field(default_factory=list)
    analyses: list[AnalysisSpec] = Field(min_length=1)
    checks: list[Check] = Field(min_length=1)
    questions: list[Question] = Field(default_factory=list, max_length=5)
    assumptions: list[str] = Field(default_factory=list)
    feasible: bool = Field(default=True, description="False when it cannot be simulated with the part library")
    infeasible_reason: str | None = None

    @field_validator("title")
    @classmethod
    def _title_one_line(cls, v: str) -> str:
        return one_line(v)

    @model_validator(mode="after")
    def _consistent(self) -> Brief:
        kinds = [a.kind for a in self.analyses]
        if len(set(kinds)) != len(kinds):
            raise ValueError("one analysis per kind (tran, ac, op)")
        for c in self.checks:
            if c.analysis not in kinds:
                raise ValueError(f"check {c.name!r} needs a {c.analysis} analysis in 'analyses'")
            if c.analysis == "ac" and c.at_hz is not None:
                ac = self.analyses[kinds.index("ac")]
                if not (ac.f_start or 0.0) <= c.at_hz <= (ac.f_stop or math.inf):
                    raise ValueError(
                        f"check {c.name!r}: at_hz {fmt_si(c.at_hz, 'Hz')} is outside the ac sweep "
                        f"{fmt_si(ac.f_start or 0.0, 'Hz')} to {fmt_si(ac.f_stop or 0.0, 'Hz')}"
                    )
        for i, c in enumerate(self.checks, 1):
            if not c.id:
                c.id = f"c{i}"
        for i, q in enumerate(self.questions, 1):
            if not q.id:
                q.id = f"q{i}"
        return self

    def analysis(self, kind: str) -> AnalysisSpec:
        for a in self.analyses:
            if a.kind == kind:
                return a
        raise KeyError(kind)

    @property
    def hard_checks(self) -> list[Check]:
        return [c for c in self.checks if c.hard]

    @property
    def node_names(self) -> list[str]:
        return [n.name for n in self.nodes]

    def nodes_with_role(self, *roles: str) -> list[str]:
        return [n.name for n in self.nodes if n.role in roles]
