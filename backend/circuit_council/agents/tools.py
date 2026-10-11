"""The tools an agent may call during one step: simulate, run_checks, render_schematic, part_info.

The surface enforces the per-step tool-call budget, records a ``ToolCallRecord`` per call and registers every
number it returns as a :class:`Measurement` with a short id (``m12``) that evaluations must cite as evidence.
Failures are answered as ``{"error": ..., "error_kind": ...}`` payloads, never raised to the model.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from circuit_council.domain.brief import UNITS, AnalysisSpec, Brief
from circuit_council.domain.circuit import Measurement
from circuit_council.domain.tools import StepBudget, ToolCallRecord
from circuit_council.sim import checks
from circuit_council.sim.deck import parse_netlist
from circuit_council.sim.library import catalog
from circuit_council.sim.library import part_info as _part_info
from circuit_council.sim.schematic import labels_match, render_schematic

log = logging.getLogger(__name__)

TOOL_NAMES: tuple[str, ...] = ("simulate", "run_checks", "render_schematic", "part_info")
REPORTED: dict[str, tuple[str, ...]] = {
    "tran": ("vmax", "vmin", "vpp", "vmean", "freq_hz", "duty", "rise_time_s"),
    "ac": ("gain_max_db", "f_3db_hz", "f_peak_hz", "f_3db_low_hz", "f_3db_high_hz"),
    "op": ("v", "i"),
}


class StepScope(BaseModel):
    agent: str
    phase: str = "design"
    round: int = 0
    step: int | None = None
    budget: StepBudget = Field(default_factory=StepBudget)


class MeasurementStore:
    """Run-wide registry of measurements with short ids. Thread-safe (agents run concurrently)."""

    def __init__(self) -> None:
        self._items: dict[str, Measurement] = {}
        self._n = 0
        self._lock = threading.Lock()

    def add(self, m: Measurement) -> Measurement:
        with self._lock:
            self._n += 1
            m.id = f"m{self._n}"
            self._items[m.id] = m
        return m

    def get(self, mid: str) -> Measurement | None:
        return self._items.get(mid)

    def resolve(self, ids: list[str]) -> list[Measurement]:
        return [self._items[i] for i in ids if i in self._items]

    def __contains__(self, mid: object) -> bool:
        return mid in self._items

    def __len__(self) -> int:
        return len(self._items)


class SimulateArgs(BaseModel):
    netlist: str = Field(min_length=10, description="the complete ngspice netlist to simulate")
    analysis: Literal["tran", "ac", "op"] = Field(description="which of the brief's analyses to run")
    nodes: list[str] | None = Field(default=None, max_length=8, description="nodes to report; default: the brief's input and output nodes")
    at_hz: list[float] | None = Field(default=None, max_length=6, description="ac only: also report gain and phase at these frequencies")
    t_stop: float | None = Field(default=None, gt=0, description="tran only: a different end time in seconds")
    f_start: float | None = Field(default=None, gt=0, description="ac only: a different start frequency")
    f_stop: float | None = Field(default=None, gt=0, description="ac only: a different stop frequency")


class RunChecksArgs(BaseModel):
    netlist: str = Field(min_length=10, description="the complete ngspice netlist to check against the brief")


class RenderSchematicArgs(BaseModel):
    code: str = Field(min_length=5, description="schemdraw code; the drawing must end up in the variable d")
    netlist: str | None = Field(default=None, description="the netlist it draws, to check every part is labelled")


class PartInfoArgs(BaseModel):
    name: str = Field(description="a library part name, e.g. NE555")


def _sig(x: float, digits: int = 4) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{digits}g}")


class ToolSurface:
    def __init__(self, brief: Brief | None, store: MeasurementStore, artifacts_dir: Path, version_id: str | None = None) -> None:
        self.brief = brief
        self.store = store
        self.artifacts_dir = Path(artifacts_dir)
        self.version_id = version_id
        self.records: list[ToolCallRecord] = []
        self.scope: StepScope | None = None
        self._calls = 0
        self._schematics = 0

    @classmethod
    def tool_specs(cls) -> dict[str, tuple[type[BaseModel], str]]:
        return {
            "simulate": (
                SimulateArgs,
                "Run one of the brief's analyses (tran, ac or op) on a netlist and get measurements with ids. "
                "Use it while designing; every number you state must come from here or run_checks.",
            ),
            "run_checks": (
                RunChecksArgs,
                "Run every check of the brief on a netlist: pass/fail per check with the measured value and a measurement id. "
                "Call it once per netlist you evaluate.",
            ),
            "render_schematic": (
                RenderSchematicArgs,
                "Render schemdraw code to an SVG schematic and report which netlist parts are missing a label.",
            ),
            "part_info": (PartInfoArgs, "Pins, parameters and an example line for a library part."),
        }

    # -- step bookkeeping ---------------------------------------------------------------------------------

    def begin_step(self, scope: StepScope) -> None:
        self.scope = scope
        self._calls = 0

    def end_step(self) -> list[ToolCallRecord]:
        scope = self.scope
        self.scope = None
        if scope is None:
            return []
        return [r for r in self.records if (r.agent, r.phase, r.round) == (scope.agent, scope.phase, scope.round)]

    @property
    def remaining_calls(self) -> int | None:
        if self.scope is None:
            return None
        return max(0, self.scope.budget.max_tool_calls - self._calls)

    def _record(self, tool: str, args: dict[str, Any], t0: float, ok: bool, summary: str, mids: list[str] | None = None, error: str | None = None) -> ToolCallRecord:
        sc = self.scope
        rec = ToolCallRecord(
            agent=sc.agent if sc else "direct", phase=sc.phase if sc else "direct", round=sc.round if sc else 0,
            step=sc.step if sc else None, tool=tool, args=_short_args(args), result_summary=summary[:300],
            measurement_ids=mids or [], ok=ok, error=error, latency_ms=int((time.perf_counter() - t0) * 1000),
        )  # fmt: skip
        self.records.append(rec)
        return rec

    def _budget(self, tool: str, args: dict[str, Any], t0: float) -> dict[str, Any] | None:
        if self.scope is not None and self._calls >= self.scope.budget.max_tool_calls:
            msg = f"budget exhausted: {self.scope.budget.max_tool_calls} tool calls per step; answer with what you have"
            self._record(tool, args, t0, False, msg, error=msg)
            return {"error": msg, "error_kind": "budget_exhausted"}
        self._calls += 1
        return None

    def _error(self, tool: str, args: dict[str, Any], t0: float, kind: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self._record(tool, args, t0, False, message, error=message)
        out = {"error": message, "error_kind": kind}
        if extra:
            out.update(extra)
        return out

    # -- tools ---------------------------------------------------------------------------------------------

    async def simulate(self, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if (b := self._budget("simulate", kwargs, t0)) is not None:
            return b
        try:
            args = SimulateArgs(**kwargs)
        except ValidationError as exc:
            return self._error("simulate", kwargs, t0, "bad_arguments", f"bad arguments: {_short_validation(exc)}")
        if self.brief is None:
            return self._error("simulate", kwargs, t0, "no_brief", "there is no brief yet")
        try:
            spec = self.brief.analysis(args.analysis)
        except KeyError:
            return self._error("simulate", kwargs, t0, "bad_arguments", f"the brief has no {args.analysis} analysis; it runs {[a.kind for a in self.brief.analyses]}")
        brief = self.brief
        try:
            if args.analysis == "tran" and args.t_stop:
                spec = AnalysisSpec(kind="tran", t_stop=args.t_stop, description=spec.description)
            if args.analysis == "ac" and (args.f_start or args.f_stop):
                spec = AnalysisSpec(kind="ac", f_start=args.f_start or spec.f_start, f_stop=args.f_stop or spec.f_stop, points_per_decade=spec.points_per_decade, input_node=spec.input_node)
        except ValidationError as exc:
            return self._error("simulate", kwargs, t0, "bad_arguments", f"bad analysis range: {_short_validation(exc)}")
        if spec is not self.brief.analysis(args.analysis):
            brief = self.brief.model_copy(update={"analyses": [spec if a.kind == args.analysis else a for a in self.brief.analyses]})
        bundle = await checks.simulate(args.netlist, brief, self.version_id, kinds=[args.analysis])
        if not bundle.parsed.ok:
            return self._error("simulate", kwargs, t0, "bad_netlist", "netlist problems: " + "; ".join(bundle.parsed.errors), {"warnings": bundle.parsed.warnings})
        if bundle.errors:
            return self._error("simulate", kwargs, t0, "sim_error", bundle.errors.get(args.analysis, "simulation failed"), {"warnings": bundle.parsed.warnings})
        out = bundle.outputs[args.analysis]
        nodes = [n.lower() for n in args.nodes] if args.nodes else (brief.nodes_with_role("input", "output") or out.top_level_nodes[:6])
        table = checks.node_metrics(bundle, brief, args.analysis, nodes)
        rows: list[dict[str, Any]] = []
        mids: list[str] = []

        def add(node: str, metric: str, value: float, at_hz: float | None = None) -> None:
            if value is None or not math.isfinite(value):
                return
            m = self.store.add(Measurement(version_id=self.version_id or "", analysis=args.analysis, node=node, metric=metric, value=value, unit=UNITS.get(metric, ""), at_hz=at_hz, sim_id=out.sim_id))  # type: ignore[arg-type]
            mids.append(m.id)
            row: dict[str, Any] = {"id": m.id, "node": node, "metric": metric, "value": _sig(value), "unit": m.unit}
            if at_hz:
                row["at_hz"] = at_hz
            rows.append(row)

        for node, metrics in table.items():
            for metric, value in metrics.items():
                if metric in REPORTED[args.analysis]:
                    add(node, metric, value)
        if args.analysis == "ac":
            freqs = list(args.at_hz or []) or sorted({c.at_hz for c in brief.checks if c.analysis == "ac" and c.at_hz})
            for node in nodes:
                for f in freqs:
                    for metric in ("gain_db", "phase_deg"):
                        v, _ = checks.value_of(bundle, brief, "ac", node, metric, f)
                        if v is not None:
                            add(node, metric, v, f)
        missing = [n for n in nodes if n not in table and f"i({n})" not in table]
        payload: dict[str, Any] = {
            "analysis": args.analysis, "analysis_line": spec.line(), "sim_id": out.sim_id, "cached": out.cached,
            "nodes_in_circuit": out.top_level_nodes[:20], "measurements": rows, "warnings": bundle.parsed.warnings,
        }  # fmt: skip
        if missing:
            payload["warnings"] = payload["warnings"] + [f"node {n} is not in this circuit" for n in missing]
        self._record("simulate", kwargs, t0, True, f"{args.analysis}: {len(rows)} measurements on {', '.join(table)}", mids)
        return payload

    async def run_checks(self, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if (b := self._budget("run_checks", kwargs, t0)) is not None:
            return b
        try:
            args = RunChecksArgs(**kwargs)
        except ValidationError as exc:
            return self._error("run_checks", kwargs, t0, "bad_arguments", f"bad arguments: {_short_validation(exc)}")
        if self.brief is None:
            return self._error("run_checks", kwargs, t0, "no_brief", "there is no brief yet")
        bundle = await checks.simulate(args.netlist, self.brief, self.version_id)
        if not bundle.parsed.ok:
            return self._error("run_checks", kwargs, t0, "bad_netlist", "netlist problems: " + "; ".join(bundle.parsed.errors), {"warnings": bundle.parsed.warnings})
        results, measurements = checks.run_checks(bundle, self.brief, self.version_id or "")
        remap: dict[str, str] = {}
        for m in measurements:
            old = m.id
            self.store.add(m)
            remap[old] = m.id
        rows = []
        for r in results:
            if r.measurement_id:
                r.measurement_id = remap.get(r.measurement_id, r.measurement_id)
            row = {
                "check_id": r.check_id, "name": r.name, "hard": r.hard, "passed": r.passed,
                "measured": _sig(r.measured) if r.measured is not None else None, "unit": r.unit, "where": r.where,
                "target": r.target, "measurement_id": r.measurement_id, "detail": r.detail,
            }  # fmt: skip
            if r.bound:
                row["bound"] = r.bound  # measured is only a lower (>=) or upper (<=) bound: it lies beyond the sweep
            rows.append(row)
        failing_hard = [r.name for r in results if r.hard and r.passed is not True]
        payload = {
            "all_passed": all(r.passed for r in results) and not bundle.errors,
            "hard_passed": not failing_hard and not bundle.errors,
            "failing_hard": failing_hard,
            "results": rows,
            "sim_errors": [f"{k}: {v}" for k, v in bundle.errors.items()],
            "warnings": bundle.parsed.warnings,
        }
        n_pass = len([r for r in results if r.passed])
        self._record("run_checks", kwargs, t0, True, f"{n_pass}/{len(results)} checks pass" + (f"; sim errors: {len(bundle.errors)}" if bundle.errors else ""), [r.measurement_id for r in results if r.measurement_id])
        return payload

    async def render_schematic(self, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if (b := self._budget("render_schematic", kwargs, t0)) is not None:
            return b
        try:
            args = RenderSchematicArgs(**kwargs)
        except ValidationError as exc:
            return self._error("render_schematic", kwargs, t0, "bad_arguments", f"bad arguments: {_short_validation(exc)}")
        self._schematics += 1
        agent = self.scope.agent if self.scope else "direct"
        rnd = self.scope.round if self.scope else 0
        path = self.artifacts_dir / "schematics" / f"{agent}_r{rnd}_{self._schematics}.svg"
        result = await asyncio.to_thread(render_schematic, args.code, path)
        if not result.ok:
            return self._error("render_schematic", kwargs, t0, "bad_schematic", result.error or "schematic failed")
        missing: list[str] = []
        if args.netlist:
            try:
                parsed = parse_netlist(args.netlist)
                missing = labels_match(result.labels, [p.ref for p in parsed.parts if p.kind not in ("other",)])
            except Exception:  # noqa: BLE001 - a bad netlist here is not this tool's problem
                missing = []
        self._record("render_schematic", kwargs, t0, True, f"svg with {len(result.labels)} labels; missing {len(missing)}")
        return {"ok": True, "svg_path": result.svg_path, "labels": result.labels, "missing_labels": missing}

    async def part_info(self, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if (b := self._budget("part_info", kwargs, t0)) is not None:
            return b
        try:
            args = PartInfoArgs(**kwargs)
        except ValidationError as exc:
            return self._error("part_info", kwargs, t0, "bad_arguments", f"bad arguments: {_short_validation(exc)}")
        info = _part_info(args.name)
        if info is None:
            names = [e["name"] for e in catalog().get("parts", [])]
            return self._error("part_info", kwargs, t0, "unknown_part", f"no part named {args.name!r}", {"known": names})
        self._record("part_info", kwargs, t0, True, f"{args.name}: {info.get('description', '')}")
        return info


def _short_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 400:
            out[k] = v[:400] + f"... ({len(v)} chars)"
        else:
            out[k] = v
    return out


def _short_validation(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:4])
