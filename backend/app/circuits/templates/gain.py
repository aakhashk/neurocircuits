"""Non-inverting gain stage referenced to ``vref`` (SPEC 8.1): ``gain = 1 + Rf/Rg``, ``Rg`` near 10 kΩ.

``Rg`` is the kit value near 10 kΩ (within a factor :data:`RG_SPAN`) whose rounded ``Rf`` realises the asked
gain most closely (ties -> closest to 10 kΩ): with ``Rg`` fixed at 10 kΩ the E12 grid alone would miss the
gain by up to 7 %, which is most of a chain's tolerance budget."""

from __future__ import annotations

from collections.abc import Mapping

import schemdraw
import schemdraw.elements as elm

from app.circuits.equations import nearest_available, noninverting_gain, noninverting_rf
from app.circuits.templates.base import (
    Rails,
    by_role,
    comp,
    fmt_si,
    fmt_value,
    opamp_label,
    opamp_output_hint,
    register,
    schema_check,
)
from app.domain.design import ComponentValue
from app.domain.requirement import AvailableParts

RG_TARGET = 10e3
#: Rg candidates are kit values within this factor of RG_TARGET
RG_SPAN = 2.2


class GainTemplate:
    name = "gain"
    params_schema: dict[str, tuple[type, float, float]] = {"gain": (float, 1.0, 100.0)}
    roles = ("Rf", "Rg")
    has_opamp = True

    def solve(self, params: Mapping[str, float], available: AvailableParts) -> list[ComponentValue]:
        schema_check(self.params_schema, params, ("gain",))
        gain = float(params["gain"])
        kit = sorted(float(r) for r in available.resistors)
        candidates = [r for r in kit if RG_TARGET / RG_SPAN <= r <= RG_TARGET * RG_SPAN] or [nearest_available(RG_TARGET, kit)]
        best: tuple[tuple[float, float], float, float, float] | None = None
        for rg in candidates:
            rf_ideal = noninverting_rf(gain, rg)
            # gain 1 would need Rf = 0; the smallest kit resistor keeps the part list honest (gain 1.01)
            rf = nearest_available(rf_ideal, kit) if rf_ideal > 0 else min(kit)
            key = (round(abs(noninverting_gain(rf, rg) - gain) / gain, 9), abs(rg - RG_TARGET) / RG_TARGET)
            if best is None or key < best[0]:
                best = (key, rg, rf, rf_ideal)
        assert best is not None
        _, rg, rf, rf_ideal = best
        return [comp("R", "", "Rf", rf, rf_ideal), comp("R", "", "Rg", rg, rg)]

    def actual_params(self, comps: list[ComponentValue]) -> dict[str, float]:
        r = by_role(comps)
        return {"gain": noninverting_gain(r["Rf"].value, r["Rg"].value)}

    def netlist(self, stage_id: str, comps: list[ComponentValue], in_node: str, out_node: str, rails: Rails) -> str:
        r = by_role(comps)
        n1 = f"{stage_id}_n1"
        return "\n".join(
            [
                rails.opamp_line(stage_id, in_node, n1, out_node),
                f"{r['Rf'].ref} {n1} {out_node} {fmt_value(r['Rf'].value)}",
                f"{r['Rg'].ref} {n1} {rails.vref} {fmt_value(r['Rg'].value)}",
            ]
        )

    def draw(self, d: schemdraw.Drawing, stage_id: str, comps: list[ComponentValue], rails: Rails | None = None) -> None:
        r = by_role(comps)
        rails = rails or Rails()
        # flipped: the + input is on top so the input wire comes straight in; Rg and the Rf loop sit below
        op = d.add(elm.Opamp(leads=True).flip().anchor("in2").label(opamp_label(stage_id, rails), loc="center", ofst=(0, 0.9)))
        d.add(elm.Line().at(op.in1).left(0.5))
        n1 = d.add(elm.Dot())
        d.add(elm.Resistor().down(1.8).label(f"{r['Rg'].ref}\n{fmt_si(r['Rg'].value, 'Ω')}", loc="bottom"))
        d.add(elm.Dot(open=True).label(rails.vref_label, loc="bottom"))
        d.add(elm.Line().at(op.out).right(0.6))
        n_out = d.add(elm.Dot())
        d.add(elm.Line().at(n1.center).left(0.6))
        d.add(elm.Line().down(3.4))
        d.add(elm.Resistor().right().tox(n_out.center).label(f"{r['Rf'].ref}\n{fmt_si(r['Rf'].value, 'Ω')}", loc="bottom"))
        d.add(elm.Line().toy(n_out.center))
        d.here = n_out.center

    def probe_node(self, stage_id: str) -> str:
        return f"{stage_id}_out"

    def pin_hint(self, stage_id: str, opamp_index: int | None) -> str:
        return opamp_output_hint(opamp_index)


TEMPLATE = register(GainTemplate())
