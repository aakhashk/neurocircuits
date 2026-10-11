"""Diode envelope detector (SPEC 8.1): ``D1`` into ``R1 || C1`` returned to ``vref``. Param ``tau_s = R1*C1``.

``R1`` is chosen as large as the kit allows (10 kΩ–1 MΩ) so the diode runs at low current and drops less.
A ``polarity`` knob of -1 (fault ``reversed_diode``) swaps the diode terminals.
"""

from __future__ import annotations

from collections.abc import Mapping

import schemdraw
import schemdraw.elements as elm

from app.circuits.equations import nearest_available, peak_detector_tau, relative_error
from app.circuits.templates.base import Rails, by_role, comp, fmt_si, fmt_value, register, schema_check
from app.domain.design import ComponentValue
from app.domain.requirement import AvailableParts

DIODE_MODEL = "D1N4148"
R_MIN = 10e3
R_MAX = 1e6


class PeakDetTemplate:
    name = "peak_det"
    params_schema: dict[str, tuple[type, float, float]] = {"tau_s": (float, 1e-4, 1.0)}
    roles = ("D1", "R1", "C1")
    has_opamp = False

    def solve(self, params: Mapping[str, float], available: AvailableParts) -> list[ComponentValue]:
        schema_check(self.params_schema, params, ("tau_s",))
        tau = float(params["tau_s"])
        best: tuple[tuple[int, float, float], float, float, float] | None = None
        for c in sorted(set(float(x) for x in available.capacitors)):
            r_ideal = tau / c
            r = nearest_available(r_ideal, available.resistors)
            in_range = R_MIN <= r_ideal <= R_MAX
            key = (0 if in_range else 1, relative_error(r, r_ideal), -r)  # in range, least error, largest R
            if best is None or key < best[0]:
                best = (key, c, r_ideal, r)
        assert best is not None
        _, c, r_ideal, r = best
        return [
            comp("D", "", "D1", 0.0, None, model=DIODE_MODEL),
            comp("R", "", "R1", r, r_ideal),
            comp("C", "", "C1", c, c),
        ]

    def actual_params(self, comps: list[ComponentValue]) -> dict[str, float]:
        r = by_role(comps)
        return {"tau_s": peak_detector_tau(r["R1"].value, r["C1"].value)}

    def netlist(self, stage_id: str, comps: list[ComponentValue], in_node: str, out_node: str, rails: Rails) -> str:
        r = by_role(comps)
        anode, cathode = (in_node, out_node) if rails.knobs.get("polarity", 1) >= 0 else (out_node, in_node)
        return "\n".join(
            [
                f"{r['D1'].ref} {anode} {cathode} {r['D1'].model or DIODE_MODEL}",
                f"{r['R1'].ref} {out_node} {rails.vref} {fmt_value(r['R1'].value)}",
                f"{r['C1'].ref} {out_node} {rails.vref} {fmt_value(r['C1'].value)}",
            ]
        )

    def draw(self, d: schemdraw.Drawing, stage_id: str, comps: list[ComponentValue], rails: Rails | None = None) -> None:
        r = by_role(comps)
        rails = rails or Rails()
        diode = elm.Diode().right()
        label = f"{r['D1'].ref}\n{r['D1'].model or DIODE_MODEL}"
        if rails.knobs.get("polarity", 1) < 0:  # fault reversed_diode: draw it the way it is fitted
            diode = diode.reverse()
            label += "\n(fitted backwards)"
        d.add(diode.label(label))
        n_out = d.add(elm.Dot())
        d.add(elm.Line().down(0.5))
        n = d.add(elm.Dot())
        d.add(elm.Resistor().down(1.8).label(f"{r['R1'].ref}\n{fmt_si(r['R1'].value, 'Ω')}", loc="top"))
        bottom = d.add(elm.Dot(open=True).label(rails.vref_label, loc="bottom"))
        d.add(elm.Line().at(n.center).right(1.4))
        d.add(elm.Capacitor().down().toy(bottom.center).label(f"{r['C1'].ref}\n{fmt_si(r['C1'].value, 'F')}", loc="bottom"))
        d.add(elm.Line().tox(bottom.center))
        d.here = n_out.center

    def probe_node(self, stage_id: str) -> str:
        return f"{stage_id}_out"

    def pin_hint(self, stage_id: str, opamp_index: int | None) -> str:
        return (
            f"cathode of D_{stage_id}_D1 (the junction with R_{stage_id}_R1 and C_{stage_id}_C1, "
            "measured against ground)"
        )


TEMPLATE = register(PeakDetTemplate())
