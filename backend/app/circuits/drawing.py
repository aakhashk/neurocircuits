"""Schematic rendering with schemdraw (SVG backend): one row, stages left to right, node labels on the
inter-stage wires, plain black on white. Fault overrides are drawn: a reversed diode is drawn reversed, a
moved reference is labelled where it connects ("GND (vref missing)"), a slow op-amp carries its GBW and a
sagging supply is noted next to the label."""

from __future__ import annotations

import schemdraw
import schemdraw.elements as elm

from app.circuits.compiler import (
    INPUT_NODE,
    PD_CAP_F,
    CompileContext,
    opamp_choice,
    safe_comment,
    stage_rails,
)
from app.circuits.templates import get_template
from app.circuits.templates.base import fmt_si
from app.domain.design import Design
from app.domain.errors import SimError

__all__ = ["draw_design"]

WIRE = 0.7


def _node_label(d: schemdraw.Drawing, node: str) -> None:
    d.add(elm.Line().right(WIRE))
    d.add(elm.Dot().label(node, loc="top", fontsize=10))
    d.add(elm.Line().right(WIRE))


def draw_design(design: Design) -> str:
    """SVG text of the whole chain. Raises ``KeyError`` for an unknown template."""
    schemdraw.use("svg")
    d = schemdraw.Drawing(show=False)
    d.config(unit=2.0, fontsize=8, lw=1.2, color="black", bgcolor="white")
    # stimulus: photodiode current source and its capacitance into node pd
    d.add(elm.Ground())
    src = d.add(elm.SourceI().up().label("Iin\nphotodiode", loc="top"))
    d.add(elm.Line().at(src.end).right(0.8))
    pd = d.add(elm.Dot().label(INPUT_NODE, loc="top", fontsize=10))
    d.add(elm.Capacitor().down().label(f"Cpd\n{fmt_si(PD_CAP_F, 'F')}", loc="bottom"))
    d.add(elm.Ground())
    d.here = pd.center
    d.add(elm.Line().right(WIRE))
    try:
        ctx = CompileContext.from_netlist(design.netlist)
    except SimError:  # not compiled yet: only the overrides matter for the drawing
        ctx = CompileContext(supply_v=3.3, opamp_gbw_hz=1e6, f_hz=2000.0, amp_a=1e-6)
    opamp = opamp_choice()
    for stage in design.stages:
        template = get_template(stage.template)
        rails, _ = stage_rails(design, stage, ctx, opamp)
        template.draw(d, stage.stage_id, stage.components, rails)
        _node_label(d, template.probe_node(stage.stage_id))
    # schemdraw parses label text as SVG markup (and $...$ as mathtext): only harmless characters reach it
    label = safe_comment(design.topology_label)
    if "supply_v" in design.overrides:
        label += f"\nsupply {design.overrides['supply_v']:g} V (fault)"
    d.add(elm.Label().label(label, loc="right", fontsize=11))
    return d.get_imagedata("svg").decode("utf-8")
