"""Run a brief's analyses on a netlist and turn the traces into measurements and check results."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from circuit_council.domain.brief import (
    AC_METRICS,
    OP_METRICS,
    TRAN_METRICS,
    UNITS,
    AnalysisSpec,
    Brief,
    Check,
)
from circuit_council.domain.circuit import CheckResult, Measurement, SimRecord
from circuit_council.domain.errors import DeckRefused, SimError
from circuit_council.sim import engine, metrics
from circuit_council.sim.deck import ParsedNetlist, build_deck, parse_netlist

log = logging.getLogger(__name__)


@dataclass
class SimBundle:
    """One netlist run through some of the brief's analyses."""

    parsed: ParsedNetlist
    outputs: dict[str, engine.SimOutput] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    records: list[SimRecord] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.parsed.ok


async def simulate(
    netlist: str, brief: Brief, version_id: str | None = None, kinds: list[str] | None = None, title: str | None = None
) -> SimBundle:
    """Parse ``netlist`` and run each requested analysis of ``brief`` (all of them by default)."""
    try:
        parsed = parse_netlist(netlist, title=title or brief.title)
    except DeckRefused as exc:
        parsed = ParsedNetlist(title=brief.title, errors=[str(exc)])
    bundle = SimBundle(parsed=parsed)
    if not parsed.ok:
        return bundle
    specs = [a for a in brief.analyses if kinds is None or a.kind in kinds]

    async def one(spec: AnalysisSpec) -> None:
        line = spec.line()
        deck = build_deck(parsed, line)
        try:
            out = await engine.arun(deck, line, spec.kind)
        except SimError as exc:
            bundle.errors[spec.kind] = str(exc)
            bundle.records.append(SimRecord(sim_id=engine.sim_id_for(deck, line), version_id=version_id, analysis=spec.kind, analysis_line=line, ok=False, error=str(exc)))
            return
        bundle.outputs[spec.kind] = out
        bundle.records.append(
            SimRecord(
                sim_id=out.sim_id, version_id=version_id, analysis=spec.kind, analysis_line=line, ok=True,
                cached=out.cached, latency_ms=out.latency_ms, artifact=str(engine.cache_dir() / f"{out.sim_id}.npz"),
                nodes=out.top_level_nodes,
            )
        )  # fmt: skip

    await asyncio.gather(*(one(s) for s in specs))
    return bundle


# --- reading values -------------------------------------------------------------------------------------


def _finite(x: float | None) -> float | None:
    return x if x is not None and isinstance(x, (int, float)) and math.isfinite(x) else None


def _source_voltage(bundle: SimBundle, source: str) -> tuple[Any, float | None]:
    """The source part and the dc voltage across it (V(n+) - V(n-)) at the operating point, when known."""
    part = next((p for p in bundle.parsed.parts if p.ref.lower() == source.lower()), None)
    out = bundle.outputs.get("op")
    if part is None or out is None or len(part.nodes) < 2:
        return part, None
    vp = 0.0 if part.nodes[0] in ("0", "gnd") else metrics.op_value(out.traces, part.nodes[0])
    vn = 0.0 if part.nodes[1] in ("0", "gnd") else metrics.op_value(out.traces, part.nodes[1])
    return part, (vp - vn) if vp is not None and vn is not None else None


def delivered_current(bundle: SimBundle, source: str, raw: float) -> float:
    """ngspice reports a voltage source's branch current flowing into its + terminal and on through the source.
    The app reports the current a voltage source delivers, signed by power: positive when the source supplies
    power whatever its polarity (a -9 V rail feeding the circuit reads positive), negative when it absorbs power."""
    part, volts = _source_voltage(bundle, source)
    if part is None or part.kind != "V":
        return raw
    return -raw * (-1.0 if volts is not None and volts < 0 else 1.0)


def delivered_power(bundle: SimBundle, source: str, raw: float) -> float | None:
    """Power a voltage source delivers, -I(+ -> -) * (V(n+) - V(n-)): positive when it supplies power."""
    _, volts = _source_voltage(bundle, source)
    return None if volts is None else -raw * volts


def value_of(bundle: SimBundle, brief: Brief, analysis: str, node: str, metric: str, at_hz: float | None = None) -> tuple[float | None, str]:
    """``(value, reason)``: the metric of ``node`` in the given analysis, or ``(None, why not)``.

    Op metric ``i`` is the current a source delivers (positive when it supplies power, whatever its polarity);
    ``power_w`` is the power it delivers (negative when it absorbs power)."""
    val, reason, _ = measure(bundle, brief, analysis, node, metric, at_hz)
    return val, reason


def measure(bundle: SimBundle, brief: Brief, analysis: str, node: str, metric: str, at_hz: float | None = None) -> tuple[float | None, str, metrics.Bound | None]:
    """:func:`value_of` plus, when the value lies beyond an end of the ac sweep, the bound it is known to respect."""
    out = bundle.outputs.get(analysis)
    if out is None:
        return None, bundle.errors.get(analysis, f"no {analysis} analysis was run"), None
    node = node.lower()
    if analysis == "op":
        if metric == "v":
            return _finite(metrics.op_value(out.traces, node)), "" if node in out.traces else f"node {node} not in the circuit", None
        if metric == "i":
            key = f"i({node})"
            raw = metrics.op_value(out.traces, key)
            if raw is None:
                return None, f"no source named {node}", None
            return _finite(delivered_current(bundle, node, raw)), "", None
        if metric == "power_w":
            raw = metrics.op_value(out.traces, f"i({node})")
            part = next((p for p in bundle.parsed.parts if p.ref.lower() == node), None)
            if raw is None or part is None or len(part.nodes) < 2:
                return None, f"no source named {node}", None
            p = delivered_power(bundle, node, raw)
            if p is None:
                return None, f"could not read the voltage across {node}", None
            return _finite(p), "", None
        return None, f"{metric} is not an op metric", None
    trace = out.trace(node) if not node.startswith("i(") else out.traces.get(node)
    if trace is None and analysis == "tran" and metric == "i":
        trace = out.traces.get(f"i({node})")
    if trace is None:
        return None, f"node {node} is not in the circuit (nodes: {', '.join(out.top_level_nodes[:12])})", None
    if analysis == "tran":
        spec = brief.analysis("tran")
        m, notes = metrics.tran_measure(out.axis, trace, spec.window_start(metric))
        if metric not in m:
            return None, f"{metric} is not a transient metric", None
        val = _finite(m.get(metric))
        return val, "" if val is not None else notes.get(metric, f"{metric} could not be measured"), None
    if analysis == "ac":
        spec = brief.analysis("ac")
        h = np.asarray(trace)
        if spec.input_node:
            ref = out.trace(spec.input_node)
            if ref is not None:
                h = h / np.where(np.abs(ref) < 1e-30, 1e-30, ref)
        if metric in ("gain_db", "phase_deg"):
            if at_hz is None:
                return None, f"{metric} needs at_hz", None
            val = _finite(metrics.ac_at(out.axis, h, at_hz, metric))
            if val is None and out.axis.size:
                return None, f"at_hz {at_hz:g} Hz is outside the sweep ({float(out.axis[0]):g} to {float(out.axis[-1]):g} Hz)", None
            return val, "", None
        m, notes, bounds = metrics.ac_measure_bounds(out.axis, h)
        if metric not in m:
            return None, f"{metric} is not an ac metric", None
        val = _finite(m.get(metric))
        return val, "" if val is not None else notes.get(metric, f"{metric} could not be measured"), (bounds.get(metric) if val is None else None)
    return None, f"unknown analysis {analysis}", None


def node_metrics(bundle: SimBundle, brief: Brief, analysis: str, nodes: list[str] | None = None, limit: int = 10) -> dict[str, dict[str, float]]:
    """Every metric of the given (or all top-level) nodes for one analysis, for tool summaries."""
    out = bundle.outputs.get(analysis)
    if out is None:
        return {}
    chosen = [n.lower() for n in nodes] if nodes else out.top_level_nodes[:limit]
    result: dict[str, dict[str, float]] = {}
    for node in chosen:
        if analysis == "op":
            v = metrics.op_value(out.traces, node)
            if v is not None:
                result[node] = {"v": v}
            continue
        names = TRAN_METRICS if analysis == "tran" else AC_METRICS
        row: dict[str, float] = {}
        for metric in names:
            if metric in ("gain_db", "phase_deg"):
                continue
            val, _ = value_of(bundle, brief, analysis, node, metric)
            if val is not None:
                row[metric] = val
        if row:
            result[node] = row
    if analysis == "op":
        for key in out.source_currents[:limit]:
            v = metrics.op_value(out.traces, key)
            if v is not None:
                result[key] = {"i": delivered_current(bundle, key[2:-1], v)}
    return result


def run_checks(bundle: SimBundle, brief: Brief, version_id: str) -> tuple[list[CheckResult], list[Measurement]]:
    """Evaluate every check of the brief against the bundle. Each measured value becomes a Measurement."""
    results: list[CheckResult] = []
    measurements: list[Measurement] = []
    for c in brief.checks:
        val, reason, bound = measure(bundle, brief, c.analysis, c.node, c.metric, c.at_hz)
        mid: str | None = None
        if val is not None:
            out = bundle.outputs.get(c.analysis)
            m = Measurement(
                version_id=version_id, analysis=c.analysis, node=c.node, metric=c.metric, value=val,
                unit=c.unit or UNITS.get(c.metric, ""), at_hz=c.at_hz, sim_id=out.sim_id if out else "",
            )  # fmt: skip
            measurements.append(m)
            mid = m.id
        if val is None and bound is not None:
            # the value lies beyond the sweep: a corner above f_stop still settles "f_3db_high_hz > 20 kHz"
            passed = c.passes_bound(bound.op, bound.value)
            results.append(CheckResult(
                check_id=c.id, name=c.name, hard=c.hard, passed=passed, measured=bound.value, bound=bound.op, unit=c.unit,
                where=c.where_text(), target=c.target_text(), detail=bound.reason,
            ))  # fmt: skip
            continue
        passed = c.passes(val)
        results.append(
            CheckResult(
                check_id=c.id, name=c.name, hard=c.hard, passed=passed, measured=val, unit=c.unit,
                where=c.where_text(), target=c.target_text(), measurement_id=mid,
                detail=reason if val is None else ("pass" if passed else "outside the target"),
            )
        )  # fmt: skip
    return results, measurements


def all_metrics_for(check: Check) -> tuple[str, ...]:
    return {"tran": TRAN_METRICS, "ac": AC_METRICS, "op": OP_METRICS}[check.analysis]
