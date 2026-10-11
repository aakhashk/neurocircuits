from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from app.domain import ReplayPolicy
from app.scenarios import loader
from app.scenarios.loader import SCENARIOS_DIR, list_scenarios, load_requirement, load_scenario
from app.yamlutil import yaml_load


def test_yaml_floats_without_dot_or_signed_exponent():
    assert yaml_load("a: 1e-8\nb: 1.0e6\nc: 2.2e-9\nd: 100\ne: '1e-8'") == {
        "a": 1e-8, "b": 1e6, "c": 2.2e-9, "d": 100, "e": "1e-8"}


def test_reference_requirement_card():
    card = load_requirement("beacon_2khz")
    assert card.title == "2 kHz beacon detector"
    # tuned numbers: docs/tuning.md (M1 review round 2); min_rejection_db 9 still needs sign-off (docs/decisions.md)
    assert card.target_f0_hz == 2000 and card.reject_f_hz == [1500, 2500] and card.min_rejection_db == 9
    assert card.supply_v == 3.3 and card.opamp == "MCP6004" and card.opamp_gbw_hz == 1e6
    # a 3:1 photodiode range (1-3 uA)
    assert card.input_signal.amp_min_a == pytest.approx(1e-6) and card.input_signal.amp_max_a == pytest.approx(3e-6)
    assert card.input_signal.amp_max_a / card.input_signal.amp_min_a >= 3 - 1e-9
    assert card.max_output_v == 3.0 and card.detect_threshold_v == 0.05
    assert (card.tolerance_r, card.tolerance_c, card.min_yield) == (0.05, 0.10, 0.90)
    res = card.available_values.resistors
    assert len(res) == 49 and res[0] == 100 and res[-1] == 1_000_000 and res == sorted(res)
    assert all(isinstance(v, float) for v in res)
    caps = card.available_values.capacitors
    # SPEC's kit (1 nF - 10 uF): the TIA's pF compensation capacitor is kit-exempt, so no pF ceramics are added
    assert caps == pytest.approx([1e-9, 2.2e-9, 4.7e-9, 10e-9, 22e-9, 47e-9, 100e-9, 1e-6, 10e-6])
    assert card.available_values.series == "E12"
    assert len(card.hard_constraints) >= 3 and len(card.soft_preferences) >= 2


def test_loaders_hand_out_fresh_objects():
    a, b = load_requirement("beacon_2khz"), load_requirement("beacon_2khz.yaml")
    assert a is not b and a.id != b.id
    assert a.model_dump(exclude={"id", "created_at"}) == b.model_dump(exclude={"id", "created_at"})
    a.available_values.capacitors = [1e-8]  # a "constraint" event edits the card in place ...
    assert len(load_requirement("beacon_2khz").available_values.capacitors) == 9  # ... and the next run is untouched
    sc = load_scenario("beacon-demo-01")
    sc.phase2.max_probes = 1
    assert load_scenario("beacon-demo-01").phase2.max_probes == 8


def test_demo_scenario_matches_spec_13():
    sc = load_scenario("beacon-demo-01")
    assert sc.mode == "replay" and sc.requirement == "beacon_2khz.yaml"
    assert sc.phase1.max_rounds == 4
    kinds = [(e.after_round, e.kind) for e in sc.phase1.events]
    assert kinds == [(2, "monte_carlo"), (3, "constraint")]
    assert sc.phase1.events[1].payload == {"available_capacitors_f": [1e-8]}
    assert isinstance(sc.phase1.events[1].payload["available_capacitors_f"][0], float)
    assert sc.phase1.events[1].text == "Lab kit only has 10 nF capacitors."
    # the demo fault and the debug that earns its evidence with probes: docs/decisions.md "Demo fault selection"
    assert sc.phase2.fault == "F14" and sc.phase2.measurement_noise == 0.03 and sc.phase2.max_probes == 8
    assert sc.phase2.acceptance_as_evidence is False
    assert sc.replay_policy == ReplayPolicy() and sc.replay_policy.pick_design == "first_pareto"
    assert sc.replay_policy.unidentifiable == "physical_check"


def test_live_scenario_and_listing():
    live = load_scenario("beacon-live-01")
    assert live.mode == "live" and live.phase2.fault == "F14", "the fault planted on the real demo board"
    assert live.phase2.acceptance_as_evidence is False
    assert [e.kind for e in live.phase1.events] == ["monte_carlo", "constraint"]
    listed = {s.id: s for s in list_scenarios()}
    assert {"beacon-demo-01", "beacon-live-01"} <= set(listed)
    assert listed["beacon-demo-01"].fault == "F14" and listed["beacon-live-01"].mode == "live"
    assert "beacon_2khz" not in listed


def test_listing_skips_a_malformed_file(tmp_path: Path, monkeypatch, caplog):
    for f in SCENARIOS_DIR.glob("*.yaml"):
        shutil.copy(f, tmp_path / f.name)
    (tmp_path / "zz-broken.yaml").write_text("id: zz-broken\nrequirement: beacon_2khz.yaml\nphase1:\n  max_rounds: 0\n")
    (tmp_path / "zz-typo.yaml").write_text("id: zz-typo\nrequirement: beacon_2khz.yaml\nphase1: {}\nreplay_policy: {pick_design: random}\n")
    monkeypatch.setattr(loader, "SCENARIOS_DIR", tmp_path)
    ids = {s.id for s in list_scenarios()}
    assert ids == {"beacon-demo-01", "beacon-live-01"}
    assert "zz-broken.yaml" in caplog.text and "zz-typo.yaml" in caplog.text


def test_missing_and_wrong_kind():
    with pytest.raises(FileNotFoundError):
        load_scenario("nope")
    with pytest.raises(ValueError):
        load_scenario("beacon_2khz")
    with pytest.raises(ValueError):
        load_requirement("beacon-demo-01")
