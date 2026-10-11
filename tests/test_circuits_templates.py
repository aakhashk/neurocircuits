"""Templates (SPEC 8), compiler (SPEC 8.4), seeds (SPEC 8.2), drawing and pin hints (SPEC 17.4)."""

from __future__ import annotations

import math
import re
from functools import cache

import pytest
from app.circuits import compiler
from app.circuits.compiler import (
    CompileContext,
    check_deck_safe,
    check_stage_contract,
    compile,
    deck_of,
    derive_label,
    design_from_specs,
    kit_exempt,
    model_used,
    not_in_kit,
    pin_hints,
    recompile,
    safe_comment,
    set_stimulus,
    stimulus_lines,
    stimulus_of,
)
from app.circuits.drawing import draw_design
from app.circuits.seeds import SEED_TOPOLOGIES, chain_window, seed_specs, seeded_designs, size_chain
from app.circuits.templates import all_templates, get_template, mcp6004_pin_hint
from app.circuits.templates.base import Rails, Template, fmt_si, fmt_value, rebind
from app.circuits.templates.mfb_bpf import range_warnings
from app.circuits.templates.tia import min_cf
from app.domain.design import Design, StageInstance, Stimulus
from app.domain.errors import SimError
from app.domain.requirement import ConstraintPatch, apply_patch
from app.domain.roles import TOPOLOGY_LABELS
from app.domain.steps import StageSpec
from app.scenarios.loader import load_requirement


@cache
def _req():
    return load_requirement("beacon_2khz")


@cache
def _seeds() -> tuple[Design, ...]:
    return tuple(seeded_designs(_req()))


# --- registry and protocol -----------------------------------------------------------------------------------


def test_registry_has_the_four_v1_templates():
    assert set(all_templates()) == {"tia", "mfb_bpf", "gain", "peak_det"}
    for name, t in all_templates().items():
        assert isinstance(t, Template) and t.name == name
        assert t.probe_node("x") == "x_out"
    with pytest.raises(KeyError):
        get_template("sk_bpf")


def test_mfb_solve_picks_c_with_resistors_in_range_and_recomputes_actual():
    t = get_template("mfb_bpf")
    comps = t.solve({"f0": 2000, "Q": 5, "gain": 2}, _req().available_values)
    by = {c.role: c for c in comps}
    assert set(by) == {"R1", "R2", "R3", "C1", "C2"}
    assert by["C1"].value == by["C2"].value and by["C1"].value in _req().available_values.capacitors
    for role in ("R1", "R2", "R3"):
        assert by[role].value in _req().available_values.resistors
        assert 1e3 <= by[role].ideal_value <= 1e6
    actual = t.actual_params(comps)
    assert actual["f0"] == pytest.approx(2000, rel=0.05)
    assert actual["Q"] == pytest.approx(5, rel=0.1)
    assert actual["gain"] == pytest.approx(2, rel=0.2)
    with pytest.raises(ValueError):
        t.solve({"f0": 2000, "Q": 1, "gain": 5}, _req().available_values)
    with pytest.raises(ValueError):
        t.solve({"f0": 2000, "Q": 5}, _req().available_values)
    assert range_warnings(comps) == []
    # no kit capacitor puts every resistor in 1 kOhm - 1 MOhm: buildable, but the agents are told
    wide = t.solve({"f0": 2000, "Q": 20, "gain": 0.1}, _req().available_values)
    assert range_warnings(wide) and "outside the 1 kΩ–1 MΩ range" in range_warnings(wide)[0]


def test_mfb_capacitor_ties_go_to_the_better_realised_f0():
    """E12 repeats every decade, so 1 nF and 10 nF cost the same rounding error for Q 3 / gain 3; a
    capacitor within 2 % of the best error that realises f0 / Q better wins (4.7 nF: f0 +1.4 % not +3.1 %)."""
    t = get_template("mfb_bpf")
    comps = {c.role: c for c in t.solve({"f0": 2000, "Q": 3, "gain": 3}, _req().available_values)}
    assert comps["C1"].value == 4.7e-9
    assert t.actual_params(list(comps.values()))["f0"] == pytest.approx(2028, abs=2)


def test_actual_params_use_the_unequal_capacitor_formulas():
    t = get_template("mfb_bpf")
    comps = rebind(t.solve({"f0": 2000, "Q": 5, "gain": 2}, _req().available_values), "bpf1")
    by = {c.role: c for c in comps}
    by["C1"].value = 10 * by["C2"].value  # F25-shaped fault: C1 one decade high
    actual = t.actual_params(comps)
    r1, r3, c1, c2 = by["R1"].value, by["R3"].value, by["C1"].value, by["C2"].value
    assert actual["gain"] == pytest.approx(r3 * c2 / (r1 * (c1 + c2)))
    assert actual["Q"] < 3.5  # the geometric-mean shortcut reported ~5


def test_tia_gain_and_detector_solve():
    req = _req()
    tia = get_template("tia").solve({"rf": 100e3, "cf": 22e-12}, req.available_values)
    assert [(c.role, c.value) for c in tia] == [("Rf", 100e3), ("Cf", 22e-12)]
    no_cf = {c.role: c for c in get_template("tia").solve({"rf": 95e3}, req.available_values)}
    assert no_cf["Rf"].value == 100e3
    # no Cf asked: the stability minimum sqrt(Cpd / (2 pi Rf GBW)) is fitted anyway; the kit has no pF parts, so
    # it is rounded up to the next E12 ceramic (5.64 pF -> 6.8 pF), not left at a non-standard value
    assert no_cf["Cf"].value == pytest.approx(6.8e-12) and no_cf["Cf"].ideal_value == pytest.approx(min_cf(100e3))
    tiny = {c.role: c for c in get_template("tia").solve({"rf": 10e3, "cf": 1e-12}, req.available_values)}
    assert tiny["Cf"].value >= min_cf(10e3) > 1e-12
    # a kit with pF ceramics: a close kit value is used
    with_pf = req.available_values.model_copy(update={"capacitors": [10e-12, 22e-12, 47e-12, *req.available_values.capacitors]})
    assert {c.role: c for c in get_template("tia").solve({"rf": 95e3}, with_pf)}["Cf"].value == 10e-12
    # the floor follows the card's op-amp speed (context param gbw_hz, filled in by the design builder)
    slow = {c.role: c for c in get_template("tia").solve({"rf": 10e3, "gbw_hz": 2e4}, req.available_values)}
    assert slow["Cf"].ideal_value == pytest.approx(min_cf(10e3, 2e4)) and slow["Cf"].value >= 1e-10
    gain = get_template("gain").solve({"gain": 4.9}, req.available_values)
    by = {c.role: c for c in gain}
    assert by["Rg"].value == 10e3 and by["Rf"].value == 39e3
    assert get_template("gain").actual_params(gain)["gain"] == pytest.approx(4.9)
    # Rg near 10 kOhm is chosen so the E12 grid lands the gain closely (Rg fixed at 10k: 22k/10k = 3.2)
    three = {c.role: c for c in get_template("gain").solve({"gain": 3.13}, req.available_values)}
    assert get_template("gain").actual_params(list(three.values()))["gain"] == pytest.approx(3.13, rel=0.005)
    assert three["Rg"].value != 10e3 and three["Rg"].ideal_value == three["Rg"].value
    unity = {c.role: c for c in get_template("gain").solve({"gain": 1.0}, req.available_values)}
    assert unity["Rf"].value == 100  # smallest kit resistor instead of a 0 ohm part
    det = get_template("peak_det").solve({"tau_s": 0.01}, req.available_values)
    by = {c.role: c for c in det}
    assert by["D1"].kind == "D" and by["D1"].model == "D1N4148" and by["D1"].value == 0
    assert by["R1"].value * by["C1"].value == pytest.approx(0.01, rel=0.05)
    assert by["R1"].value == 1e6  # prefers the largest R (lowest diode current)


def test_netlists_use_contract_refs_and_rails():
    rails = Rails()
    t = get_template("mfb_bpf")
    comps = t.solve({"f0": 2000, "Q": 3, "gain": 3}, _req().available_values)


    net = t.netlist("bpf2", rebind(comps, "bpf2"), "bpf1_out", "bpf2_out", rails)
    assert "R_bpf2_R1 bpf1_out bpf2_n1" in net and "X_bpf2 vref bpf2_n2 bpf2_out vcc 0 OPAMP_BEHAV GBW=1e+06" in net
    det = get_template("peak_det")
    dcomps = rebind(det.solve({"tau_s": 0.01}, _req().available_values), "det")
    assert "D_det_D1 gain_out det_out D1N4148" in det.netlist("det", dcomps, "gain_out", "det_out", rails)
    reversed_ = det.netlist("det", dcomps, "gain_out", "det_out", Rails(knobs={"polarity": -1}))
    assert "D_det_D1 det_out gain_out D1N4148" in reversed_
    assert fmt_value(1e-8) == "1e-08" and fmt_value(100000) == "100000"
    assert fmt_si(19900, "Ω") == "19.9 kΩ" and fmt_si(1e-8, "F") == "10 nF" and fmt_si(2.2e-11, "F") == "22 pF"


# --- compiler --------------------------------------------------------------------------------------------------


def test_compile_deck_structure_and_stimulus_block():
    d = _seeds()[0]
    deck = d.netlist
    lines = deck.splitlines()
    assert lines[0].startswith("* circuit-council 3xMFB-Q5 design_id=")
    assert '.include "' in deck and deck.count(".include") == 1 and "opamp_behav.lib" in deck
    assert model_used(d) == "OPAMP_BEHAV behavioral, GBW 1 MHz" and "* cc-model: OPAMP_BEHAV" in deck
    assert compiler.OPTION_LINE in deck
    assert "VCC vcc 0 dc 3.3" in deck and "VREF vref 0 dc 1.65" in deck
    assert "Iin 0 pd dc 0 ac 1 sin(0 3e-06 2000)" in deck.replace(f"sin(0 {fmt_value(_req().input_signal.amp_max_a)} 2000)", "sin(0 3e-06 2000)")
    assert "Cpd pd 0 2e-11" in deck
    assert not re.search(r"^\.(ac|tran|op)\b", deck, re.M)  # analysis lines belong to the runner
    assert deck.rstrip().endswith(".end")
    assert ".save v(pd) v(tia_out) v(bpf1_out) v(bpf2_out) v(bpf3_out) v(gain_out) v(det_out) v(vcc) v(vref)" in deck
    for ref in ("R_tia_Rf", "C_tia_Cf", "R_bpf1_R1", "C_bpf3_C2", "R_gain_Rg", "D_det_D1", "C_det_C1"):
        assert ref in deck
    assert "X_tia vref pd tia_out" in deck and "X_gain bpf3_out gain_n1 gain_out" in deck
    # stimulus swapping
    assert stimulus_lines(None) == ["* --- stimulus ---", "Iin 0 pd dc 0 ac 1", "Cpd pd 0 2e-11", "* --- end stimulus ---"]
    assert stimulus_lines(Stimulus(f_hz=1500, amp_a=2e-6), include_pd_cap=False)[1] == "Iin 0 pd dc 0 ac 1 sin(0 2e-06 1500)"
    swapped = set_stimulus(deck, Stimulus(f_hz=2500, amp_a=1e-6))
    assert "sin(0 1e-06 2500)" in swapped and swapped.count("Iin ") == 1 and "Cpd pd 0 2e-11" in swapped
    assert stimulus_of(swapped) == Stimulus(f_hz=2500, amp_a=1e-6)
    assert stimulus_of(set_stimulus(deck, None)) is None
    assert stimulus_of(set_stimulus(deck, Stimulus(f_hz=0, amp_a=1e-6, kind="dc"))) == Stimulus(f_hz=0, amp_a=1e-6, kind="dc")
    assert CompileContext.from_netlist(deck) == CompileContext.from_requirement(_req())


def test_compiler_refuses_bad_designs_and_empty_netlists():
    req = _req()
    with pytest.raises(SimError):
        deck_of(Design(stages=_seeds()[0].stages, topology_label="x"))
    with pytest.raises(SimError):
        deck_of("   ")
    with pytest.raises(SimError):
        compile(Design(stages=[StageInstance(stage_id="gain", template="gain")], topology_label="x"), req)
    with pytest.raises(ValueError):
        design_from_specs([StageSpec(stage_id="Tia!", template="tia", params={"rf": 1e5})], req)
    with pytest.raises(ValueError):
        design_from_specs(
            [StageSpec(stage_id="tia", template="tia", params={"rf": 1e5}), StageSpec(stage_id="tia", template="tia", params={"rf": 1e5})], req
        )
    with pytest.raises(KeyError):
        design_from_specs([StageSpec(stage_id="tia", template="nope")], req)
    with pytest.raises(ValueError):
        design_from_specs([StageSpec(stage_id="tia", template="tia", params={"rf": 1e5}, components={"Rf": -5.0})], req)


def test_stage_ids_follow_the_contract():
    """CLAUDE.md: tia, bpf1..bpfN, gain, det in signal order; anything else is a plain ValueError."""
    req = _req()
    ok = seed_specs(req, "3xMFB-Q5")
    check_stage_contract(ok)
    renamed = [s.model_copy(update={"stage_id": {"bpf1": "f1"}.get(s.stage_id, s.stage_id)}) for s in ok]
    with pytest.raises(ValueError, match="must be named 'bpf1'"):
        design_from_specs(renamed, req)
    skipped = [s for s in ok if s.stage_id != "bpf2"]  # bpf1, bpf3: not consecutive
    with pytest.raises(ValueError, match="'bpf2'"):
        check_stage_contract(skipped)
    detector_named_env = [s.model_copy(update={"stage_id": "env"}) if s.template == "peak_det" else s for s in ok]
    with pytest.raises(ValueError, match="'det'"):
        check_stage_contract(detector_named_env)
    out_of_order = [ok[0], ok[4], *ok[1:4], ok[5]]  # gain before the filters
    with pytest.raises(ValueError, match="out of order"):
        check_stage_contract(out_of_order)
    with pytest.raises(ValueError, match="lower-case"):
        check_stage_contract([ok[0].model_copy(update={"stage_id": "tia\n"}), *ok[1:]])  # re.match + $ accepted this
    with pytest.raises(ValueError, match="first stage"):
        check_stage_contract([ok[1].model_copy(update={"stage_id": "bpf1"})])


def test_the_title_is_a_single_safe_comment_and_unsafe_decks_are_refused():
    req = _req()
    d = design_from_specs(seed_specs(req, "2xMFB-Q3"), req, topology_label="2xMFB-Q3")
    d.topology_label = "x\nRX_INJECTED bpf1_out 0 10\n.control\nshell touch /tmp/pwned\n.endc"
    deck = compile(d, req)
    first, second = deck.splitlines()[:2]
    assert first.startswith("* circuit-council x RX_INJECTED") and second.startswith("* cc-context:")
    assert not any(ln.lstrip().startswith((".control", "RX_", "shell")) for ln in deck.splitlines())  # all in one comment
    assert safe_comment("a\r\nb;c") == "a b_c"
    check_deck_safe(deck)
    with pytest.raises(SimError, match="refused"):
        check_deck_safe(deck.replace(".end", ".control\nrun\n.endc\n.end"))
    with pytest.raises(SimError, match="refused"):
        check_deck_safe(deck + ".exec shell ls\n")
    with pytest.raises(SimError, match="outside"):
        check_deck_safe('.include "/etc/passwd"\n')


def test_design_from_specs_component_overrides_and_labels():
    req = _req()
    specs = seed_specs(req, "2xMFB-Q3")
    specs[1] = specs[1].model_copy(update={"components": {"R1": 10e3}})
    d = design_from_specs(specs, req)
    assert d.component("bpf1", "R1").value == 10e3 and d.component("bpf1", "R1").ideal_value != 10e3
    assert d.stage("bpf1").actual["gain"] != d.stage("bpf2").actual["gain"]
    assert d.topology_label == "2xMFB-Q3" and d.is_compiled and d.probe_nodes == ["tia_out", "bpf1_out", "bpf2_out", "gain_out", "det_out"]
    assert derive_label(seeded_designs(req)[2].stages) == "2xMFB-stagger"
    assert derive_label(seeded_designs(req)[3].stages) == "1xMFB-Q8+gain"
    assert not_in_kit(d, req.available_values) == []
    d.component("gain", "Rf").value = 12345
    assert not_in_kit(d, req.available_values) == ["R_gain_Rf"]
    with pytest.raises(ValueError):
        design_from_specs([specs[0].model_copy(update={"components": {"Rz": 1}})], req)


def test_the_tia_compensation_capacitor_is_kit_exempt_and_no_seed_breaks_on_a_10nf_kit():
    """SPEC 13's demo event ("only 10 nF capacitors") replaces the whole capacitor list; the TIA's pF Cf is a
    stability part, exempt from the kit, so every seed is still buildable from the amended kit."""
    req = _req()
    amended = apply_patch(req, ConstraintPatch(available_capacitors_f=[1e-8]))
    for label in SEED_TOPOLOGIES:
        d = design_from_specs(seed_specs(amended, label), amended, topology_label=label)
        assert not_in_kit(d, amended.available_values) == [], label
        assert kit_exempt(d) == ["C_tia_Cf"] and d.component("tia", "Cf").value < 1e-10  # still a pF ceramic
        assert all(c.value == 1e-8 for s in d.stages for c in s.components if c.kind == "C" and s.template != "tia")
    old = _seeds()[0]  # designed before the event: its 1 nF filter capacitors are now out of the kit
    assert not_in_kit(old, amended.available_values) and "C_tia_Cf" not in not_in_kit(old, amended.available_values)
    # a part_limit (slower op-amp) resizes the stability floor through the builder's context param
    slow = apply_patch(req, ConstraintPatch(opamp_gbw_hz=2e4))
    tia_slow = design_from_specs([StageSpec(stage_id="tia", template="tia", params={"rf": 10e3})], slow)
    tia_fast = design_from_specs([StageSpec(stage_id="tia", template="tia", params={"rf": 10e3})], req)
    assert tia_slow.component("tia", "Cf").value > 5 * tia_fast.component("tia", "Cf").value
    assert "gbw_hz" not in tia_slow.stage("tia").params  # the agent's params are stored as given


def test_mixed_q_label_and_unsafe_labels_in_the_drawing():
    req = _req()
    specs = seed_specs(req, "3xMFB-Q5")
    specs[2] = specs[2].model_copy(update={"params": {**specs[2].params, "Q": 3.0}})
    specs[3] = specs[3].model_copy(update={"params": {**specs[3].params, "Q": 3.0}})
    d = design_from_specs(specs, req)
    assert d.topology_label == "3xMFB-mixedQ"  # not "3xMFB-Q5": the label describes every filter
    weird = _seeds()[0].model_copy(deep=True, update={"topology_label": 'A&B <x> "q" $y$'})
    svg = draw_design(weird)
    assert svg.lstrip().startswith(("<?xml", "<svg")) and "A_B _x_ _q_ _y_" in svg


def test_recompile_uses_recorded_context_and_overrides():
    d = _seeds()[1].model_copy(deep=True)
    d.overrides = {"supply_v": 2.5, "bpf2.vref": 0.0, "bpf1.gbw": 1e5, "det.polarity": -1}
    deck = recompile(d)
    assert "VCC vcc 0 dc 2.5" in deck and "VREF vref 0 dc 1.25" in deck
    assert "X_bpf2 bpf2_vref bpf2_n2 bpf2_out" in deck and "V_bpf2_vref bpf2_vref 0 dc 0" in deck
    assert "R_bpf2_R2 bpf2_n1 bpf2_vref" in deck
    assert "X_bpf1 vref bpf1_n2 bpf1_out vcc 0 OPAMP_BEHAV GBW=100000" in deck
    assert "D_det_D1 det_out gain_out D1N4148" in deck
    d.overrides = {"gain.vref": 1.0}
    assert "V_gain_vref gain_vref 0 dc 1" in recompile(d)


# --- seeds ----------------------------------------------------------------------------------------------------------


def test_seeded_designs_match_the_menu():
    seeds = _seeds()
    assert [d.topology_label for d in seeds] == list(TOPOLOGY_LABELS) == list(SEED_TOPOLOGIES)
    assert [d.opamp_count for d in seeds] == [5, 4, 4, 3]
    for d in seeds:
        assert d.is_compiled and d.stages[0].stage_id == "tia" and d.stages[-1].stage_id == "det"
        assert d.probe_nodes[-1] == "det_out" and not_in_kit(d, _req().available_values) == []
        assert all(c.value > 0 for s in d.stages for c in s.components if c.kind != "D")
        assert d.stage("gain").actual["gain"] >= 2.7  # a real gain stage: its faults must be visible
        for s in d.stages:
            if s.template == "mfb_bpf":  # E12 parts: realised f0 within 4 % of the label (Q8 +3.5 % is the worst)
                assert abs(s.actual["f0"] - s.params["f0"]) / s.params["f0"] < 0.04
    q3 = seeds[1]
    assert [s.params["Q"] for s in q3.stages if s.template == "mfb_bpf"] == [3.0, 3.0]
    stagger = seeds[2]
    f0s = [s.params["f0"] for s in stagger.stages if s.template == "mfb_bpf"]
    assert f0s == pytest.approx([2000 * 0.97, 2000 * 1.03])
    realised = [s.actual["f0"] for s in stagger.stages if s.template == "mfb_bpf"]
    assert realised == pytest.approx([1925, 2100], abs=5)  # the kit grid stretches the 6 % stagger to 9 %
    q8 = seeds[3]
    assert [s.params["Q"] for s in q8.stages if s.template == "mfb_bpf"] == [8.0]
    assert q8.stage("gain").params["gain"] > seeds[0].stage("gain").params["gain"]


def test_chain_sizing_heuristic():
    req = _req()
    low, high = chain_window(req)
    assert low > req.detect_threshold_v and high == pytest.approx(req.max_output_v - req.supply_v / 2)
    rf, gain, info = size_chain(req, [2.0, 2.0, 2.0])
    assert rf in req.available_values.resistors and 1.0 <= gain <= 100
    assert info["K_bpf"] == 8 and info["K_peak"] == 8
    # with the realised filter gains no filter output exceeds the window top at amp_max
    assert rf * 8 * req.input_signal.amp_max_a <= high * 1.1
    rf_hi, gain_hi, _ = size_chain(req, [1.0])
    assert gain_hi > gain  # a single unity-gain filter needs the gain stage (1xMFB-Q8+gain)


# --- drawing and pin hints --------------------------------------------------------------------------------------


def test_drawing_renders_every_seed_as_svg():
    for d in _seeds():
        svg = draw_design(d)
        assert svg.startswith("<svg") or svg.lstrip().startswith("<?xml") or "<svg" in svg[:200]
        assert "</svg>" in svg
        for node in d.probe_nodes:
            assert node in svg
        for s in d.stages:
            for c in s.components:
                assert c.ref in svg
        assert d.topology_label in svg


def test_drawing_shows_fault_overrides():
    from app.faults.library import get_fault
    from app.spice.faults import inject

    d = _seeds()[0]
    nominal = draw_design(d)
    reversed_ = draw_design(inject(d, get_fault("F30").mutation))
    assert reversed_ != nominal and "fitted backwards" in reversed_
    assert "GND (vref missing)" in draw_design(inject(d, get_fault("F20").mutation))
    assert "GBW 10 kHz" in draw_design(inject(d, get_fault("F29").mutation))
    assert "supply 2.5 V" in draw_design(inject(d, get_fault("F23").mutation))


def test_vendor_model_is_used_when_present(tmp_path, monkeypatch):
    """SPEC 8.3: a dropped-in MCP6004.lib (Microchip pin order +in -in V+ V- out) replaces OPAMP_BEHAV,
    except where a fault fits a slow op-amp; the deck records which model it used."""
    lib = tmp_path / "MCP6004.lib"
    lib.write_text(
        "* stand-in vendor model with Microchip pin order\n"
        ".SUBCKT MCP6001 1 2 3 4 5\n"
        "X1 1 2 5 3 4 OPAMP_BEHAV GBW=1e6\n"
        ".ENDS MCP6001\n"
    )
    monkeypatch.setattr(compiler, "VENDOR_LIB", lib)
    req = _req()
    d = design_from_specs(seed_specs(req, "1xMFB-Q8+gain"), req)
    assert "X_bpf1 vref bpf1_n2 vcc 0 bpf1_out MCP6001" in d.netlist and d.netlist.count(".include") == 2
    assert model_used(d) == "MCP6001 vendor macro-model (MCP6004.lib)"
    slow = d.model_copy(deep=True)
    slow.overrides = {"gain.gbw": 1e4}
    assert "X_gain bpf1_out gain_n1 gain_out vcc 0 OPAMP_BEHAV GBW=10000" in recompile(slow)
    check_deck_safe(d.netlist)


@pytest.mark.spice
def test_tia_without_cf_does_not_peak(tmp_path_factory):
    """The 20 pF photodiode would make an uncompensated TIA peak 7-14 dB at a few hundred kHz."""
    from app.spice import runner

    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    req = _req()
    for rf in (39e3, 180e3):
        d = design_from_specs([StageSpec(stage_id="tia", template="tia", params={"rf": rf})], req)
        ac = runner.run_ac(d, f_start=100, f_stop=10e6, points_per_decade=50)
        mag = abs(ac.v("tia_out"))
        assert 20 * math.log10(mag.max() / mag[0]) < 1.0


def test_pin_hints_follow_the_mcp6004_pinout():
    assert mcp6004_pin_hint(0) == ("U1", "A", 1, 2, 3)
    assert mcp6004_pin_hint(1) == ("U1", "B", 7, 6, 5)
    assert mcp6004_pin_hint(2) == ("U1", "C", 8, 9, 10)
    assert mcp6004_pin_hint(3) == ("U1", "D", 14, 13, 12)
    assert mcp6004_pin_hint(4) == ("U2", "A", 1, 2, 3)
    hints = pin_hints(_seeds()[0])  # node -> hint, SPEC 17.4 wording (pins from the MCP6004 datasheet)
    assert hints["tia_out"] == "U1 pin 1 (MCP6004 output A)"
    assert hints["bpf1_out"] == "U1 pin 7 (MCP6004 output B)"
    assert hints["bpf3_out"] == "U1 pin 14 (MCP6004 output D)"
    assert hints["gain_out"] == "U2 pin 1 (MCP6004 output A)"
    assert "D_det_D1" in hints["det_out"] and "R_det_R1" in hints["det_out"] and "→" not in hints["det_out"]
    assert pin_hints(_seeds()[3])["gain_out"] == "U1 pin 8 (MCP6004 output C)"
    assert math.isfinite(_seeds()[0].stage("det").actual["tau_s"])
