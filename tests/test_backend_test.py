"""The rule-based ``test`` backend (SPEC 6.2) on realistic contexts: the four seeded designs of the reference
card, real simulations through the real tool surface, driven through ``CouncilAgent`` exactly as in a run.

Every role answers every step with a valid output model; every evaluation cites measurement ids the step's own
tool calls returned. Small Monte Carlo / prediction counts keep the module fast on a cold simulation cache.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from app.agents.base import CouncilAgent
from app.agents.context_render import render
from app.circuits.seeds import seeded_designs
from app.domain.debug import BeliefState, Hypothesis, ProbeOption, ProbeRequest, ProbeResult
from app.domain.design import Stimulus
from app.domain.negotiation import Evaluation, Proposal, RoundResult
from app.domain.roles import AGENT_ROLES, PHASE1_ROLES
from app.domain.steps import (
    BidContext,
    BidOut,
    EigRow,
    EvaluateAllOut,
    EvaluateContext,
    FixContext,
    HypothesizeContext,
    Mismatch,
    ProposeContext,
    ReactContext,
    UpdateContext,
)
from app.domain.tools import StepBudget
from app.faults.library import get_fault
from app.llm.backend_test import ROUND1_SEEDS, TEST_MODEL_NAME, TestBackend
from app.scenarios.loader import load_requirement
from app.spice import runner
from app.spice.predict import make_predictor
from app.spice.toolsurface import DesignRegistry, ToolSurface
from conftest import make_design, make_measurement

MC_SAMPLES = 4
PREDICT_SAMPLES = 2


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    card = load_requirement("beacon_2khz")
    seeds = seeded_designs(card)
    registry = DesignRegistry()
    for d in seeds:
        registry.register(d)
    predictor = make_predictor(card, n_mc=PREDICT_SAMPLES)
    backend = TestBackend()
    surfaces: list[ToolSurface] = []

    def factory() -> ToolSurface:
        surfaces.append(ToolSurface(card, registry=registry, predictor=predictor, mc_samples=MC_SAMPLES))
        return surfaces[-1]

    agents = {role: CouncilAgent(role, backend, factory, StepBudget(), None, model_name=TEST_MODEL_NAME) for role in AGENT_ROLES}
    by_label = {d.topology_label: d for d in seeds}
    proposals = [Proposal(round=1, agent=role, design=by_label[ROUND1_SEEDS[role]], rationale="seed") for role in PHASE1_ROLES]
    yield {"card": card, "seeds": seeds, "registry": registry, "agents": agents, "proposals": proposals, "surfaces": surfaces, "by_label": by_label}
    runner.set_cache_dir(None)


def _raw(agent: CouncilAgent) -> Any:
    """The backend's own output of the agent's last step (before the evidence check)."""
    return agent.history[-1].result.output


@pytest.mark.spice
async def test_round_1_each_role_picks_its_seed(world):
    ctx = ProposeContext(requirement=world["card"], round=1, seeded_designs=world["seeds"])
    for role in AGENT_ROLES:
        out = await world["agents"][role].propose(ctx)
        seed = world["by_label"][ROUND1_SEEDS[role]]
        assert out.design_id == seed.id and [s.stage_id for s in out.stages] == [s.stage_id for s in seed.stages]
        assert all(s.params == st.params for s, st in zip(out.stages, seed.stages, strict=True))
        assert out.rationale.startswith(f"{role}: I propose the {seed.topology_label} seed.")
        assert any(ch.isdigit() for ch in out.rationale), "the rationale cites a simulated number"
        assert len(world["agents"][role].history[-1].tool_calls) == 1


@pytest.mark.spice
async def test_proposal_rationales_quote_the_numbers_the_evaluations_use(world):
    """Review fix: Selectivity's rationale used to quote the TIA output's rejection (0.0 dB, the first match of the
    name); it must quote the worst rejection at the last filter output, the number its own evaluation scores."""
    import re

    card = world["card"]
    q5 = world["by_label"]["3xMFB-Q5"]
    sel = world["agents"]["selectivity"]
    out = await sel.propose(ProposeContext(requirement=card, round=1, seeded_designs=world["seeds"]))
    m = re.search(r"At (\w+) it rejects (\d+) Hz by (-?[\d.]+) dB", out.rationale)
    assert m is not None, out.rationale
    node, f_hz, quoted = m.group(1), float(m.group(2)), float(m.group(3))
    assert node == "bpf3_out" and quoted > card.min_rejection_db
    props = [Proposal(round=1, agent="selectivity", design=q5, rationale=out.rationale)]
    (verdict,) = (await sel.evaluate(EvaluateContext(requirement=card, round=1, proposals=props))).verdicts
    evidence = [sel.store.get(mid) for mid in verdict.evidence_measurement_ids]
    worst = min(evidence, key=lambda e: e.value)
    assert worst.node == "bpf3_out" and worst.stimulus.f_hz == f_hz
    assert quoted == pytest.approx(worst.value, abs=0.05)
    # Robustness names the cascade's Q at the last filter output, not "its sharpest filter"
    rob = await world["agents"]["robustness"].propose(ProposeContext(requirement=card, round=1, seeded_designs=[q5]))
    assert "whole filter chain has Q" in rob.rationale and "bpf3_out" in rob.rationale


@pytest.mark.spice
async def test_later_rounds_nudge_the_chosen_design(world):
    props = world["proposals"]
    chosen = props[0]  # selectivity's 3xMFB-Q5
    prev = RoundResult(round=1, proposals=props, evaluations=[], chosen_id=chosen.id, rule_applied="nash")
    ctx = ProposeContext(requirement=world["card"], round=2, prior_proposals=props, previous_round=prev)
    outs = {role: await world["agents"][role].propose(ctx) for role in PHASE1_ROLES}
    for role, out in outs.items():
        assert out.responding_to == [chosen.id] and out.design_id in world["registry"], role
        design = world["registry"].get(out.design_id)
        assert design.parent_id == chosen.design.id and design.is_compiled
    q = {role: [s.params["Q"] for s in outs[role].stages if s.template == "mfb_bpf"] for role in outs}
    assert q["selectivity"] == [6.0, 6.0, 6.0] and q["robustness"] == [4.0, 4.0, 4.0]
    base_gain = next(s.params["gain"] for s in chosen.design.stages if s.template == "gain")
    head_gain = next(s.params["gain"] for s in outs["headroom"].stages if s.template == "gain")
    assert head_gain == pytest.approx(base_gain * 0.8, rel=1e-3)
    assert len(q["kit"]) == 2 and world["registry"].get(outs["kit"].design_id).opamp_count == 4, "kit drops a stage: one package"
    assert world["registry"].get(outs["selectivity"].design_id).topology_label == "3xMFB-Q6"


@pytest.mark.spice
async def test_every_role_evaluates_every_seed_with_real_evidence(world):
    props = world["proposals"]
    ctx = EvaluateContext(requirement=world["card"], round=1, proposals=props)
    scores: dict[str, dict[str, float]] = {}
    vetoes: dict[str, set[str]] = {}
    for role in AGENT_ROLES:
        agent = world["agents"][role]
        out = await agent.evaluate(ctx)
        raw = _raw(agent)
        assert isinstance(raw, EvaluateAllOut) and [v.proposal_id for v in raw.verdicts] == [p.id for p in props]
        surface = world["surfaces"][-1]
        for v in raw.verdicts:
            assert v.evidence_measurement_ids, (role, v.proposal_id)
            for mid in v.evidence_measurement_ids:
                assert surface.measurements.get(mid) is not None, f"{role} cited {mid}, which its tools never returned"
                assert agent.store.get(mid) is not None
            assert 0.0 <= v.score <= 1.0 and v.argument
        assert out.verdicts == raw.verdicts, "nothing had to be dropped"
        calls = agent.history[-1].tool_calls
        max_mc = len(props) if role == "robustness" else 1  # Robustness: one Monte Carlo per proposal design
        assert len(calls) <= 6 and sum(c.tool == "monte_carlo" for c in calls) <= max_mc
        scores[role] = {v.proposal_id: v.score for v in raw.verdicts}
        vetoes[role] = {v.proposal_id for v in raw.verdicts if v.hard_fail}
    label = {p.id: p.design.topology_label for p in props}
    q5, q3, stagger, q8 = (next(p.id for p in props if label[p.id] == x) for x in ("3xMFB-Q5", "2xMFB-Q3", "2xMFB-stagger", "1xMFB-Q8+gain"))
    # SPEC 10 on docs/tuning.md's seeds: Selectivity vetoes 2xMFB-Q3 (8.6 dB < 9 dB) and prefers 3xMFB-Q5
    assert q3 in vetoes["selectivity"] and max(scores["selectivity"], key=scores["selectivity"].get) == q5
    assert scores["selectivity"][q5] == pytest.approx(0.89, abs=0.02)
    # Kit: two MCP6004 packages cost 0.2
    assert scores["kit"][q5] < min(scores["kit"][x] for x in (q3, stagger, q8)) - 0.15 and not vetoes["kit"]
    # Robustness runs one Monte Carlo per proposal and scores each by its own yield (SPEC 10: score = mc_yield;
    # no estimate stands in for a simulation), vetoing below 50 %
    robustness = world["agents"]["robustness"]
    rob_calls = robustness.history[-1].tool_calls
    assert sorted(c.args["design_id"] for c in rob_calls if c.tool == "monte_carlo") == sorted(p.design.id for p in props)
    assert all(c.tool == "monte_carlo" for c in rob_calls)
    for v in _raw(robustness).verdicts:
        (m,) = [robustness.store.get(mid) for mid in v.evidence_measurement_ids]
        assert m.name == "mc_yield" and m.source == "mc" and v.score == pytest.approx(m.value, abs=1e-4)
        assert v.hard_fail == (m.value < 0.5)
    assert q3 in vetoes["robustness"], "2xMFB-Q3 fails the rejection limit on nominal parts, so every board fails"
    assert not vetoes["assembly"] and all(0 <= s <= 1 for s in scores["headroom"].values())


@pytest.mark.spice
async def test_fix_negotiation_evaluations_are_phase_fix(world):
    props = [Proposal(round=0, agent="kit", design=world["by_label"]["2xMFB-stagger"], rationale="fix")]
    agent = world["agents"]["assembly"]
    out = await agent.evaluate(EvaluateContext(requirement=world["card"], round=0, proposals=props))
    assert len(out.verdicts) == 1 and not out.verdicts[0].hard_fail
    assert {c.phase for c in agent.history[-1].tool_calls} == {"fix"}


def _mc_info(props: list[Proposal], chosen: Proposal, yields: dict[str, float], n: int = 12) -> dict[str, Any]:
    return {
        "kind": "monte_carlo", "round": 2, "text": f"Monte Carlo on {chosen.design.topology_label}",
        "data": {"mc_summary": {"yield": yields[chosen.id], "n": n}, "proposal_id": chosen.id, "mc_yield_by_proposal": yields},
    }


def _eval(p: Proposal, agent: str, score: float) -> Evaluation:
    return Evaluation(proposal_id=p.id, agent=agent, round=2, score=score, hard_fail=False, evidence=[make_measurement()], argument="a")


async def test_reactions_follow_the_policy():
    """No tools needed: robustness compares the yield with min_yield, selectivity its favourite's yield."""
    card = load_requirement("beacon_2khz")
    props = [Proposal(round=2, agent=a, design=make_design(f"D{i}"), rationale="r") for i, a in enumerate(("selectivity", "robustness"))]
    backend = TestBackend()

    async def react(role: str, info: dict[str, Any], own: list[Evaluation]):
        ctx = ReactContext(requirement=card, round=2, new_information=info, current_choice=props[0].design, proposals=props, own_evaluations=own)
        return (await backend.run_step(role, render("react", role, ctx, "ReactOut"), __import__("app.domain.steps", fromlist=["ReactOut"]).ReactOut, None, StepBudget())).output  # type: ignore[arg-type]

    low = _mc_info(props, props[0], {props[0].id: 0.58, props[1].id: 0.8})
    high = _mc_info(props, props[0], {props[0].id: 0.95, props[1].id: 0.8})
    assert (await react("robustness", low, [])).position_change == "softened"
    assert (await react("robustness", high, [])).position_change == "unchanged"
    fav_first = [_eval(props[0], "selectivity", 0.9), _eval(props[1], "selectivity", 0.2)]
    out = await react("selectivity", low, fav_first)
    assert out.position_change == "softened" and "58%" in out.statement and "80%" in out.statement
    assert (await react("selectivity", high, fav_first)).position_change == "unchanged"
    assert (await react("kit", low, [])).position_change == "unchanged"
    constraint = {"kind": "constraint", "round": 3, "text": "Lab kit only has 10 nF capacitors.", "data": {"changes": {}}}
    out = await react("selectivity", constraint, fav_first)
    assert out.position_change == "unchanged" and "10 nF" in out.statement


# --- phase 2 -------------------------------------------------------------------------------------------------------


def _f07_mismatches(card) -> list[Mismatch]:
    """The acceptance readings of a 3xMFB-Q5 board with F07 (BPF2 R1 a decade high), from a replay run."""
    stim = Stimulus(f_hz=card.target_f0_hz, amp_a=card.input_signal.amp_max_a)
    return [
        Mismatch(name="vpp", node="bpf2_out", stimulus=stim, predicted_mean=0.257, predicted_sigma=0.036, measured=0.026, unit="V"),
        Mismatch(name="vpp", node="bpf3_out", stimulus=stim, predicted_mean=0.584, predicted_sigma=0.157, measured=0.053, unit="V"),
        Mismatch(name="vpp", node="gain_out", stimulus=stim, predicted_mean=2.092, predicted_sigma=0.575, measured=0.191, unit="V"),
    ]


@pytest.mark.spice
async def test_hypotheses_come_from_the_library_and_explain_the_mismatch(world):
    from app.agents.roles import ROLE_SPECS
    from app.faults.library import load_faults

    card = world["card"]
    design = world["by_label"]["3xMFB-Q5"]
    ctx = HypothesizeContext(requirement=card, design=design, mismatches=_f07_mismatches(card))
    library: dict[tuple[str, str], list] = {}
    for f in load_faults():
        library.setdefault((f.kind, f.location), []).append(f.mutation)
    found: dict[str, list[tuple[str, str]]] = {}
    for role in AGENT_ROLES:
        agent = world["agents"][role]
        out = await agent.hypothesize(ctx)
        assert 1 <= len(out.hypotheses) <= 3
        for h in out.hypotheses:
            assert h.fault_kind in ROLE_SPECS[role].bias_kinds, (role, h.fault_kind)
            stage = h.location.partition(".")[0]
            assert h.location == "supply" or design.stage(stage) is not None
            assert h.mutation in library[(h.fault_kind, h.location)], "the mutation is copied from the fault library"
        found[role] = [(h.fault_kind, h.location) for h in out.hypotheses]
        assert {c.phase for c in agent.history[-1].tool_calls} <= {"debug"}
        assert all(c.tool == "predict_probe" for c in agent.history[-1].tool_calls)
    truth = (get_fault("F07").kind, get_fault("F07").location)
    assert truth in found["kit"] and truth in found["selectivity"], found
    assert ("wrong_cap_decade", "bpf1.C1") not in found["selectivity"], "bpf1 read correctly: a bpf1 fault is ruled out"


def _hyps() -> list[Hypothesis]:
    return [
        Hypothesis(agent="kit", fault_kind="value_wrong", location="bpf2.R1", mutation={"op": "scale", "factor": 10},
                   statement="kit: R1 (also proposed by selectivity)", prior=0.5),
        Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="a", prior=0.3),
        Hypothesis(agent="headroom", fault_kind="supply_sag", location="supply",
                   mutation={"op": "set_param", "param": "vcc", "param_value": 2.5}, statement="h", prior=0.2),
    ]


async def test_bids_take_the_best_probe_or_a_near_tie_on_a_suspected_stage():
    card = load_requirement("beacon_2khz")
    design = make_design()
    hyps = _hyps()
    beliefs = BeliefState(posteriors={hyps[0].id: 0.5, hyps[1].id: 0.3, hyps[2].id: 0.15, "h0": 0.05}, entropy_bits=1.5, step=0)
    rows = [EigRow(probe_key="gain_out@2000Hz/max", eig_bits=1.00), EigRow(probe_key="bpf2_out@2000Hz/max", eig_bits=0.97),
            EigRow(probe_key="bpf1_out@2000Hz/max", eig_bits=0.5)]
    backend = TestBackend()

    async def bid(role: str) -> BidOut:
        ctx = BidContext(requirement=card, design=design, eig_table=rows, hypotheses=hyps, beliefs=beliefs)
        return (await backend.run_step(role, render("bid", role, ctx, "BidOut"), BidOut, None, StepBudget())).output  # type: ignore[arg-type]

    assert (await bid("assembly")).preferred_probe == "bpf2_out@2000Hz/max", "within 5 % and on its suspected stage"
    assert (await bid("selectivity")).preferred_probe == "bpf2_out@2000Hz/max", "co-proposer of the bpf2 hypothesis"
    assert (await bid("headroom")).preferred_probe == "gain_out@2000Hz/max", "supply has no probe: the best one"


async def test_updates_withdraw_dead_hypotheses_once():
    from app.domain.steps import UpdateOut

    card = load_requirement("beacon_2khz")
    hyps = _hyps()
    before = BeliefState(posteriors={hyps[0].id: 0.5, hyps[1].id: 0.3, hyps[2].id: 0.15, "h0": 0.05}, entropy_bits=1.5, step=0)
    after = BeliefState(posteriors={hyps[0].id: 0.99, hyps[1].id: 0.001, hyps[2].id: 0.004, "h0": 0.005}, entropy_bits=0.1, step=1)
    request = ProbeRequest(option=ProbeOption(node="bpf2_out", stimulus=Stimulus(f_hz=2000, amp_a=3e-6)), instructions="i", step=1)
    result = ProbeResult(request_id=request.id, vpp=0.026, dc=1.65, source="replay", confirmed_by_user=True)
    ctx = UpdateContext(requirement=card, design=make_design(), probe_request=request, result=result, belief_before=before, belief_after=after, hypotheses=hyps)
    backend = TestBackend()

    async def update(role: str) -> UpdateOut:
        return (await backend.run_step(role, render("update", role, ctx, "UpdateOut"), UpdateOut, None, StepBudget())).output  # type: ignore[arg-type]

    out = await update("assembly")
    assert out.withdraw_hypothesis_ids == [hyps[1].id] and "0.026" in out.statement and "99%" in out.statement
    assert (await update("assembly")).withdraw_hypothesis_ids == [], "the same hypothesis is not withdrawn twice"
    assert (await update("kit")).withdraw_hypothesis_ids == [], "its hypothesis is alive"
    assert (await update("headroom")).withdraw_hypothesis_ids == [hyps[2].id]


@pytest.mark.parametrize(
    ("fault_id", "kind", "ref", "named"),
    [
        ("F07", "component_change", "R_bpf2_R1", "bpf2.R1"),
        ("F25", "component_change", "C_bpf1_C1", "bpf1.C1"),
        ("F02", "rewire", "R_bpf2_R3", "bpf2.R3"),
        ("F14", "rewire", "R_bpf2_R1", "bpf2.R1"),
        ("F17", "rewire", "R_bpf2_R1", "bpf2.R3"),
        ("F20", "rewire", "X_bpf2", "bpf2.vref"),
        ("F23", "rewire", "vcc", "supply"),
        ("F28", "rewire", "X_bpf1", "bpf1.opamp"),
        ("F30", "rewire", "D_det_D1", "det.D1"),
    ],
)
async def test_fixes_restore_the_diagnosed_location(fault_id, kind, ref, named):
    from app.domain.steps import FixOut

    card = load_requirement("beacon_2khz")
    design = seeded_designs(card)[0]  # 3xMFB-Q5: every stage the faults above need
    fault = get_fault(fault_id)
    lead = Hypothesis(agent="kit", fault_kind=fault.kind, location=fault.location, mutation=fault.mutation, statement="s", prior=0.4)
    beliefs = BeliefState(posteriors={lead.id: 0.9, "h0": 0.1}, entropy_bits=0.5, step=2)
    ctx = FixContext(requirement=card, leading_hypothesis=lead, design=design, beliefs=beliefs)
    out = (await TestBackend().run_step("assembly", render("fix", "assembly", ctx, "FixOut"), FixOut, None, StepBudget())).output  # type: ignore[arg-type]
    assert out.fix.kind == kind and out.fix.component_ref == ref and named in out.fix.instruction
    if kind == "component_change":
        stage, _, role = fault.location.partition(".")
        assert math.isclose(out.fix.new_value, design.component(stage, role).value)
    assert "90%" in out.rationale


async def test_canned_fallback_without_a_context():
    backend = TestBackend()
    res = await backend.run_step("kit", "no context block", EvaluateAllOut, None, StepBudget())  # type: ignore[arg-type]
    assert res.output.verdicts[0].evidence_measurement_ids == ["canned-measurement"]
    assert res.usage.input_tokens == 0 and res.usage.output_tokens == 0 and res.usage.cost_usd == 0.0
    assert res.model_name == TEST_MODEL_NAME and res.backend == "test" and res.tool_calls == []
