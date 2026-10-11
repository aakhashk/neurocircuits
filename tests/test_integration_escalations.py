"""SPEC 24.7 on the real simulator, no LLM: the three escalation kinds reach the human gate with every number
coming from ngspice.

- ``pick_design``: two builds of ``3xMFB-Q5`` that differ only in the TIA's kit-exempt compensation capacitor
  (22 pF / 27 pF; its corner is ~700 kHz, far above every measurement), scored by the real-simulation SPEC 10
  objectives of ``tests/test_integration_phase1.py``. Half the council proposes each build: identical score
  vectors, identical Nash products, a forced tie (SPEC 11.5c).
- ``unmodeled``: the bench has F30 (detector diode fitted backwards) and nobody hypothesizes a detector fault:
  the readings are far from every hypothesis and flow to ``h0`` (SPEC 12.5).
- ``unidentifiable``: two hypotheses whose mutations give identical predictions, on the ``2xMFB-stagger``
  seed: the gain stage's ``Rf`` a decade low (F04) and its ``Rg`` a decade high (the two resistors of one
  divider: same gain), and ``Rf`` shorted (F15) vs ``Rg`` open (F10, both a follower). Both pairs end with
  the physical check (SPEC 12.5). On ``3xMFB-Q5`` none of these faults leaves the acceptance bands, and
  F01 vs F26 is a near twin whose posterior split follows the fault library's base rates (docs/decisions.md).

The bench is :class:`app.replay.ReplayMeasurer` (the fault-injected seed at nominal values, 3 % vpp noise),
predictions are :func:`app.spice.predict.make_predictor` with 10 samples, and the acceptance readings start
phase 2 as the engine runs it.
"""

from __future__ import annotations

from functools import cache

import pytest
from app.circuits.compiler import design_from_specs, pin_hints
from app.circuits.seeds import seeded_designs
from app.domain import H0_ID, HypothesisSpec, parse_escalation
from app.faults.library import base_rates, get_fault
from app.protocol.acceptance import run_acceptance
from app.protocol.phase1 import run_phase1
from app.protocol.phase2 import run_phase2
from app.replay import ReplayMeasurer, specs_of
from app.scenarios.loader import load_requirement
from app.spice import runner
from app.spice.predict import make_predictor
from fakes import FakeGate, FakeMember, FakeSink
from test_integration_phase1 import SimObjectives, real_build, real_monte_carlo, sim_council, stores_of
from test_integration_phase2_f01 import spec_of

pytestmark = pytest.mark.spice


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def _card():
    return load_requirement("beacon_2khz")


def seed(label: str):
    return next(d for d in seeded_designs(_card()) if d.topology_label == label)


def q5_seed():
    return seed("3xMFB-Q5")


# --- pick_design ---------------------------------------------------------------------------------------------


async def test_pick_design_on_two_builds_the_simulator_cannot_tell_apart():
    card = _card()
    first = q5_seed()
    specs = specs_of(first)
    specs[0].components["Cf"] = 27e-12  # the TIA compensation capacitor: kit-exempt, invisible below 100 kHz
    second = design_from_specs(specs, card)
    objectives = SimObjectives(card)
    await objectives.prepare_all([first, second])
    for role in ("selectivity", "robustness", "headroom", "kit"):
        assert objectives.score(role, first) == objectives.score(role, second), role
        assert objectives.veto(role, first) is None and objectives.veto(role, second) is None, role
    # indifferent agents propose whichever build they simulated first: half the council each
    members = sim_council(objectives, reverse_ties=("headroom", "kit"))
    sink, gate = FakeSink(), FakeGate()
    decision = await run_phase1(
        card, members, [first, second], sink, gate,
        build_design=real_build, monte_carlo=real_monte_carlo, stores=stores_of(members), max_rounds=4, mc_samples=10,
    )
    assert [kind for kind, _ in gate.asks] == ["pick_design"], "the gate receives the tie"
    tie = parse_escalation("pick_design", gate.asks[0][1])
    assert len(tie.pareto_ids) == 2 and "within 3 %" in tie.text
    products = list(gate.asks[0][1]["nash_products"].values())
    assert products[0] == pytest.approx(products[1], rel=0.03)
    cfs = {p.id: p.design.component("tia", "Cf").value for r in decision.round_results for p in r.proposals}
    assert {cfs[pid] for pid in tie.pareto_ids} == {22e-12, 27e-12}
    assert decision.rule == "human" and len(decision.round_results) == 1, "the human's pick ends phase 1"
    assert decision.design.component("tia", "Cf").value == cfs[tie.pareto_ids[0]]
    assert sink.count("DesignDecided") == 1 and sink.of("HumanDecided")[0]["decision"]["kind"] == "pick_design"


# --- phase 2 escalations ---------------------------------------------------------------------------------------

#: the gain stage's divider, Rf from the output to the inverting input and Rg from there to the reference: a
#: decade-low Rf and a decade-high Rg give the same gain 1 + Rf / Rg, so identical predictions everywhere
RG_DECADE_HIGH = HypothesisSpec(
    fault_kind="value_wrong",
    location="gain.Rg",
    mutation={"op": "scale", "factor": 10.0},
    statement="Gain stage Rg one decade too high (colour bands misread)",
)


def spec(item: str | HypothesisSpec) -> HypothesisSpec:
    return item if isinstance(item, HypothesisSpec) else spec_of(get_fault(item))


async def debug(seed_label: str, bench_fault: str, hypotheses: dict[str, tuple[str | HypothesisSpec, ...]]):
    """Acceptance on the seeded ``seed_label`` board with ``bench_fault``, then phase 2 with fake members
    proposing ``hypotheses`` (library ids or specs, per role). Returns (outcome, gate, sink, design)."""
    card = _card()
    design = seed(seed_label)
    bench = ReplayMeasurer.for_fault(design, get_fault(bench_fault), card, noise=0.03, seed=0)
    predictor = make_predictor(card, n_mc=10, seed=0)
    sink, gate = FakeSink(), FakeGate()
    hints = pin_hints(design)
    acceptance = await run_acceptance(design, card, predictor=predictor, bench=bench, sink=sink, pin_hints=hints)
    assert acceptance.mismatches, f"{bench_fault} must show at the acceptance probes of {seed_label}"
    members = [FakeMember(role, hypotheses=[spec(h) for h in items]) for role, items in hypotheses.items()]
    outcome = await run_phase2(
        card, design, members, sink, gate,
        predictor=predictor, bench=bench, base_rates=base_rates(), pin_hints=hints, max_probes=8, seed=0,
        acceptance=acceptance,
    )
    return outcome, gate, sink, design


async def test_unmodeled_when_nobody_suspects_the_real_fault():
    # F30: the detector diode is backwards; the council only suspects filter, gain and supply faults
    outcome, gate, sink, _ = await debug(
        "3xMFB-Q5",
        "F30",
        {
            "selectivity": ("F01", "F25"),
            "robustness": ("F06", "F33"),
            "headroom": ("F23", "F29"),
            "kit": ("F07", "F04"),
            "assembly": ("F13", "F02", "F20"),
        },
    )
    assert [kind for kind, _ in gate.asks] == ["unmodeled"], "the gate receives the unmodeled card"
    card = parse_escalation("unmodeled", gate.asks[0][1])
    assert card.posteriors[H0_ID] >= 0.85
    assert outcome.status == "unmodeled" and outcome.probes_used == 0
    assert outcome.beliefs[-1].posteriors[H0_ID] >= 0.85
    assert not sink.of("Diagnosed")


@pytest.mark.parametrize(
    ("bench_fault", "twin"),
    [
        ("F04", RG_DECADE_HIGH),  # gain Rf a decade low == gain Rg a decade high: same kind, same prior
        ("F15", "F10"),  # gain Rf shorted == gain Rg open: both a follower (priors 0.06 vs 0.20 by kind)
    ],
    ids=["Rf-low=Rg-high", "Rf-short=Rg-open"],
)
async def test_unidentifiable_twins_get_the_physical_check(bench_fault, twin):
    """On ``2xMFB-stagger``: on ``3xMFB-Q5`` no gain-stage fault leaves the acceptance bands (docs/decisions.md)."""
    outcome, gate, sink, design = await debug(
        "2xMFB-stagger",
        bench_fault,
        {
            "selectivity": ("F07",),
            "kit": (bench_fault,),
            "robustness": (twin,),
            "headroom": ("F23",),
            "assembly": ("F20",),
        },
    )
    assert [kind for kind, _ in gate.asks] == ["unidentifiable"], "the gate receives the unidentifiable card"
    card = parse_escalation("unidentifiable", gate.asks[0][1])
    by_location = {h.location: h for h in outcome.hypotheses}
    pair = [get_fault(bench_fault).location, spec(twin).location]
    tied = {by_location[loc].id for loc in pair}
    assert tied <= set(card.hypothesis_ids)
    final = outcome.beliefs[-1].posteriors
    assert sum(final[h] for h in tied) >= 0.85 and max(final[h] for h in tied) < 0.85
    assert card.max_eig_bits is not None and card.max_eig_bits < 0.05
    for loc in pair:  # the physical check names both parts (lift one leg / measure out of circuit)
        stage, _, role = loc.partition(".")
        assert design.component(stage, role).ref in card.physical_action
    assert outcome.status == "unidentifiable" and outcome.probes_used <= 8
    assert not sink.of("Diagnosed")
