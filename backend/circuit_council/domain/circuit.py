"""Circuit versions, measurements and verification results. Every number here came out of ngspice."""

from __future__ import annotations

import hashlib
import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from circuit_council.domain.brief import Analysis, Metric, fmt_si, one_line
from circuit_council.domain.ids import new_id, utc_now

PartKind = Literal["R", "C", "L", "D", "Q", "M", "J", "X", "V", "I", "E", "G", "F", "H", "B", "S", "K", "other"]
ACTIVE_KINDS: frozenset[str] = frozenset({"X", "Q", "M", "J"})


class Part(BaseModel):
    ref: str
    kind: PartKind
    nodes: list[str] = Field(default_factory=list)
    value: str = ""
    model: str | None = None


def netlist_hash(netlist: str) -> str:
    lines = [ln.strip().lower() for ln in netlist.splitlines() if ln.strip() and not ln.strip().startswith("*")]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


class CircuitVersion(BaseModel):
    """One concrete netlist an agent put forward (a proposal or a fix)."""

    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    round: int = 0
    agent: str
    kind: Literal["proposal", "fix"] = "proposal"
    parent_id: str | None = None
    label: str = Field(max_length=60)
    approach: str = Field(description="the idea in one or two sentences")
    rationale: str = Field(description="why the agent believes it meets the brief")
    netlist: str
    schematic_code: str | None = None
    schematic_svg: str | None = Field(default=None, description="path of the rendered schematic")
    parts: list[Part] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    netlist_hash: str = ""

    @field_validator("label")
    @classmethod
    def _label_one_line(cls, v: str) -> str:
        return one_line(v)

    @property
    def part_count(self) -> int:
        return len([p for p in self.parts if p.kind not in ("V", "I", "other")])

    @property
    def active_count(self) -> int:
        return len([p for p in self.parts if p.kind in ACTIVE_KINDS])


class Measurement(BaseModel):
    """A named number read from one simulation. ``source`` is always ``sim``: there is no other kind."""

    id: str = Field(default_factory=new_id)
    version_id: str
    analysis: Analysis
    node: str
    metric: Metric
    value: float
    unit: str = ""
    at_hz: float | None = None
    sim_id: str = ""
    source: Literal["sim"] = "sim"

    def text(self) -> str:
        at = f" at {fmt_si(self.at_hz, 'Hz')}" if self.at_hz else ""
        return f"{self.metric}({self.node}){at} = {fmt_si(self.value, self.unit)}"


class SimRecord(BaseModel):
    sim_id: str
    version_id: str | None = None
    analysis: Analysis
    analysis_line: str
    ok: bool
    error: str | None = None
    cached: bool = False
    latency_ms: int = 0
    artifact: str | None = None
    nodes: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    check_id: str
    name: str
    hard: bool
    passed: bool | None = Field(description="None when the value could not be measured")
    measured: float | None = None
    unit: str = ""
    where: str = ""
    target: str = ""
    measurement_id: str | None = None
    detail: str = ""
    bound: Literal[">=", "<="] | None = Field(
        default=None, description="set when the value lies beyond the sweep: measured is then a lower (>=) or upper (<=) bound"
    )

    def measured_text(self) -> str:
        if self.measured is None:
            return "n/a"
        return f"{self.bound} {fmt_si(self.measured, self.unit)}" if self.bound else fmt_si(self.measured, self.unit)

    def text(self) -> str:
        state = "pass" if self.passed else ("FAIL" if self.passed is False else "not measured")
        return f"{self.name}: {state} ({self.where} = {self.measured_text()}, wanted {self.target})"


class PlotRef(BaseModel):
    kind: Literal["scope", "bode"]
    title: str
    path: str
    nodes: list[str] = Field(default_factory=list)


#: check ids of the rows that stand for a failed analysis (``sim-tran``, ``sim-op`` ...)
SIM_CHECK_PREFIX = "sim-"


def sim_error_result(kind: str, error: str) -> CheckResult:
    """A failed analysis as a hard failing check row, so the fix loop and the fixers see it like any other failure."""
    return CheckResult(
        check_id=f"{SIM_CHECK_PREFIX}{kind}", name=f"{kind} simulation", hard=True, passed=False,
        where=f"{kind} analysis", target="runs without an error", detail=error,
    )  # fmt: skip


class Verification(BaseModel):
    """The brief's analyses run on one version: check results, plots and the operating point.

    A failed analysis is both in ``sim_errors`` and a hard failing row in ``results`` (``sim-<kind>``). In
    ``op_point`` a source current ``i(<source>)`` is the current the source delivers (positive = supplying).
    """

    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    version_id: str
    phase: Literal["design", "fix"] = "design"
    round: int = 0
    results: list[CheckResult] = Field(default_factory=list)
    plots: list[PlotRef] = Field(default_factory=list)
    sim_errors: list[str] = Field(default_factory=list)
    op_point: dict[str, float] = Field(default_factory=dict)
    measurement_ids: list[str] = Field(default_factory=list)

    @property
    def failing(self) -> list[CheckResult]:
        return [r for r in self.results if r.passed is not True]

    @property
    def failing_hard(self) -> list[CheckResult]:
        return [r for r in self.results if r.hard and r.passed is not True]

    @property
    def hard_passed(self) -> bool:
        return not self.failing_hard and not self.sim_errors

    @property
    def all_passed(self) -> bool:
        return not self.failing and not self.sim_errors

    def summary(self) -> str:
        rows = [r for r in self.results if not r.check_id.startswith(SIM_CHECK_PREFIX)]
        n = len(rows)
        ok = len([r for r in rows if r.passed])
        if self.sim_errors:
            return f"{ok} of {n} checks pass; simulation problems: {'; '.join(self.sim_errors)}"
        if ok == n:
            return f"all {n} checks pass"
        hard = len([r for r in rows if r.hard and r.passed is not True])
        return f"{ok} of {n} checks pass ({hard} hard check{'s' if hard != 1 else ''} failing)"

    def rank(self) -> tuple[bool, int, int]:
        """Larger is better: every hard check passes, then fewer failing hard checks, then fewer failing checks."""
        return (self.hard_passed, -len(self.failing_hard), -len(self.failing))


def finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None
