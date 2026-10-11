"""app/replay.py pieces that need no simulation: where a replay fault goes, and what the scripted council
suspects (the full pipeline runs in tests/test_cli.py)."""

from __future__ import annotations

import pytest
from app.circuits.seeds import seeded_designs
from app.domain import FaultNotApplicable
from app.domain.steps import HypothesizeContext, Mismatch
from app.faults.library import get_fault
from app.protocol.interfaces import CouncilMember
from app.replay import ScriptedMember, SimBook, board_for, scripted_council, specs_of
from app.scenarios.loader import load_requirement


def test_board_for_falls_back_to_a_seed_that_has_the_faults_stage():
    req = load_requirement("beacon_2khz")
    q3 = next(d for d in seeded_designs(req) if d.topology_label == "2xMFB-Q3")
    design, board, note = board_for(get_fault("F01"), q3, req)  # F01 is bpf3.R2: a 2-stage design has no bpf3
    assert design.topology_label == "3xMFB-Q5" and board.parent_id == design.id
    assert "does not fit the decided 2xMFB-Q3" in note
    assert board.component("bpf3", "R2").value == design.component("bpf3", "R2").value * 0.1
    design, board, note = board_for(get_fault("F07"), q3, req)
    assert design is q3 and note == "" and board.component("bpf2", "R1").value == q3.component("bpf2", "R1").value * 10


def test_board_for_raises_when_no_seed_has_the_stage():
    from app.domain.design import FaultSpec

    req = load_requirement("beacon_2khz")
    q3 = next(d for d in seeded_designs(req) if d.topology_label == "2xMFB-Q3")
    ghost = FaultSpec(
        id="FX", kind="value_wrong", location="bpf9.R1", mutation={"op": "scale", "factor": 10}, prevalence=0.1,
        description="x", symptom_hint="x",
    )
    with pytest.raises(FaultNotApplicable):
        board_for(ghost, q3, req)


async def test_scripted_hypotheses_follow_the_role_bias_at_the_first_bad_stage():
    req = load_requirement("beacon_2khz")
    design = next(d for d in seeded_designs(req) if d.topology_label == "3xMFB-Q5")
    bad = [Mismatch(name="vpp", node=n, predicted_mean=1.0, predicted_sigma=0.1, measured=0.0, unit="V") for n in ("gain_out", "bpf3_out")]
    ctx = HypothesizeContext(requirement=req, design=design, mismatches=bad)
    council = scripted_council(("selectivity", "robustness", "headroom", "kit", "assembly"), SimBook())
    assert all(isinstance(m, CouncilMember) for m in council)
    by_role = {m.role: (await m.hypothesize(ctx)).hypotheses for m in council}
    assert [(h.fault_kind, h.location) for h in by_role["selectivity"]] == [("value_wrong", "bpf3.R2"), ("wrong_cap_decade", "bpf3.C1")]
    assert [(h.fault_kind, h.location) for h in by_role["headroom"]] == [("opamp_slow", "bpf3.opamp"), ("supply_sag", "supply")]
    assert by_role["kit"][0].location == "bpf3.R1" and by_role["kit"][0].mutation.factor == 10
    assert {h.fault_kind for h in by_role["assembly"]} == {"open", "missing_vref"}
    # no mismatch at all: the first stage is the suspect
    first = await ScriptedMember("kit", SimBook()).hypothesize(HypothesizeContext(requirement=req, design=design))
    assert first.hypotheses[0].location == "tia.Rf"


def test_specs_of_round_trips_values_without_the_diode():
    req = load_requirement("beacon_2khz")
    design = seeded_designs(req)[0]
    specs = specs_of(design)
    det = next(s for s in specs if s.template == "peak_det")
    assert "D1" not in (det.components or {}) and det.components
    assert all(s.components is None for s in specs_of(design, with_values=False))
