"""SPEC 24.3 on the real simulator, no LLM: phase 1 on the reference requirement reaches a design decision and
records at least one dissent.

Four fake council members (``tests/fakes.py`` :class:`FakeMember`) whose ``score_fn`` / ``veto_fn`` are SPEC 10's
objectives and hard constraints computed from real ``app.spice`` simulations (cached per circuit):

- Selectivity: ``mean clamp((rejection_db - min_rejection_db) / 20, 0, 1)`` at the reject frequencies on the
  last filter output; veto when any is below ``min_rejection_db``.
- Robustness: ``mc_yield`` of a 10-sample Monte Carlo (seed 0); veto below 0.5.
- Headroom: the smallest ``headroom_v`` over the op-amp outputs at f0 / amp_max divided by the supply, minus
  the worst ``clip_fraction``; veto when ``clip_fraction > 0.02`` at amp_max or ``det_v`` at f0 / amp_min is
  below ``detect_threshold_v``.
- Kit: ``1 - mean relative rounding error - 0.1 * distinct values not in the kit - 0.2 * extra MCP6004
  packages`` (``ceil(opamp_count / 4) - 1``: SPEC 26's "2xMFB vs 3xMFB cost term", CLAUDE.md's "penalise
  designs that need a second chip"); the TIA compensation capacitor is kit-exempt (docs/decisions.md); veto
  when a part is not in the kit.

Scores are reported to two decimals, as an agent would state them. Each member proposes its best-scoring
design among the ones it knows (the seeds, then the round's proposals) that it does not veto itself and that
nobody has vetoed so far (SPEC 11: "later: counter others"; veto reasons are broadcast every round). Every evaluation cites the real
measurements behind the score (SPEC 24.6). The tension that produces the dissent is documented in
docs/tuning.md ("Phase 1 tension").
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from functools import cache

import pytest
from app.circuits.compiler import design_from_specs, kit_exempt, not_in_kit
from app.circuits.seeds import seeded_designs
from app.domain import EvaluateAllOut, EvaluateOut, Measurement
from app.domain.design import Design, McSummary
from app.domain.requirement import RequirementCard
from app.domain.steps import ProposeContext, StageSpec
from app.protocol.common import design_key
from app.protocol.phase1 import run_phase1
from app.replay import specs_of
from app.scenarios.loader import load_requirement, load_scenario
from app.spice import measure, runner
from app.spice.montecarlo import mc
from app.spice.suite import find, standard_measurements
from fakes import FakeGate, FakeMember, FakeSink

pytestmark = pytest.mark.spice

ROBUSTNESS_MC_SAMPLES = 10
#: Kit's cost of a second MCP6004 package (SPEC 26 "add 2xMFB vs 3xMFB cost term to Kit")
EXTRA_PACKAGE_PENALTY = 0.2
OPAMPS_PER_PACKAGE = 4
SCORE_DECIMALS = 2


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def reference_card() -> RequirementCard:
    return load_requirement("beacon_2khz")


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if not math.isfinite(x) else max(lo, min(hi, x))


def _card_key(card: RequirementCard) -> str:
    return card.model_dump_json(exclude={"id", "created_at"})


def last_filter_node(design: Design) -> str:
    return next(s.out_node for s in reversed(design.stages) if s.template == "mfb_bpf")


class SimObjectives:
    """SPEC 10's phase-1 objectives on real simulations: ``prepare`` runs (and caches by circuit and card) the
    AC sweep, the two f0 transients and a 10-sample Monte Carlo; ``score`` / ``veto`` / ``evidence`` then read
    the cache synchronously, which is what :class:`FakeMember`'s ``score_fn`` / ``veto_fn`` need. ``card`` is
    the requirement as amended so far: members call :meth:`use` with their step's card (SPEC 13 constraint
    events change the kit and the limits mid-negotiation)."""

    def __init__(self, card: RequirementCard, mc_samples: int = ROBUSTNESS_MC_SAMPLES) -> None:
        self.card = card
        self.mc_samples = mc_samples
        self._ms: dict[tuple[str, str], list[Measurement]] = {}
        self._mc: dict[tuple[str, str], McSummary] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def use(self, card: RequirementCard) -> None:
        self.card = card

    def _key(self, design: Design) -> tuple[str, str]:
        return design_key(design), _card_key(self.card)

    async def prepare(self, design: Design) -> None:
        key, card = self._key(design), self.card
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key not in self._ms:
                ms, summary = await asyncio.gather(
                    standard_measurements(design, card, ("ac", "tran_min", "tran_max")),
                    mc(design, card, self.mc_samples, seed=0),
                )
                self._ms[key], self._mc[key] = ms, summary

    async def prepare_all(self, designs: Sequence[Design]) -> None:
        await asyncio.gather(*(self.prepare(d) for d in designs))

    # -- raw ingredients --------------------------------------------------------------------------------

    def measurements(self, design: Design) -> list[Measurement]:
        return self._ms[self._key(design)]

    def summary(self, design: Design) -> McSummary:
        return self._mc[self._key(design)]

    def rejections(self, design: Design) -> list[Measurement]:
        node = last_filter_node(design)
        return [m for f in self.card.reject_f_hz if (m := find(self.measurements(design), "rejection_db", node, f_hz=f)) is not None]

    def swing(self, design: Design) -> tuple[list[Measurement], list[Measurement], Measurement]:
        ms, card = self.measurements(design), self.card
        f0, amp_max, amp_min = card.target_f0_hz, card.input_signal.amp_max_a, card.input_signal.amp_min_a
        nodes = [s.out_node for s in design.stages if s.template != "peak_det"]
        heads = [m for n in nodes if (m := find(ms, "headroom_v", n, f_hz=f0, amp_a=amp_max)) is not None]
        clips = [m for n in nodes if (m := find(ms, "clip_fraction", n, f_hz=f0, amp_a=amp_max)) is not None]
        det = find(ms, "det_v", "det_out", f_hz=f0, amp_a=amp_min)
        assert heads and clips and det is not None, f"missing transient measurements for {design.topology_label}"
        return heads, clips, det

    def kit_parts(self, design: Design) -> tuple[float, int, int]:
        """(mean relative rounding error, distinct values not in the kit, extra MCP6004 packages)."""
        exempt = set(kit_exempt(design))
        comps = [c for s in design.stages for c in s.components if c.kind in ("R", "C") and c.ideal_value and c.ref not in exempt]
        err = sum(abs(c.value - c.ideal_value) / c.ideal_value for c in comps) / len(comps) if comps else 0.0  # type: ignore[operator]
        missing = set(not_in_kit(design, self.card.available_values))
        distinct = len({round(c.value, 15) for c in comps if c.ref in missing})
        packages = math.ceil(design.opamp_count / OPAMPS_PER_PACKAGE)
        return err, distinct, max(0, packages - 1)

    # -- SPEC 10 ------------------------------------------------------------------------------------------

    def score(self, role: str, design: Design) -> float:
        card = self.card
        if role == "selectivity":
            rej = self.rejections(design)
            raw = sum(_clamp((m.value - card.min_rejection_db) / 20.0) for m in rej) / len(rej)
        elif role == "robustness":
            raw = self.summary(design).yield_
        elif role == "headroom":
            heads, clips, _ = self.swing(design)
            raw = _clamp(min(m.value for m in heads) / card.supply_v - max(m.value for m in clips))
        elif role == "kit":
            err, distinct, extra = self.kit_parts(design)
            raw = _clamp(1.0 - err - 0.1 * distinct - EXTRA_PACKAGE_PENALTY * extra)
        else:
            raw = 0.5
        return round(raw, SCORE_DECIMALS)

    def veto(self, role: str, design: Design) -> str | None:
        card = self.card
        if role == "selectivity":
            worst = min(self.rejections(design), key=lambda m: m.value)
            if worst.value < card.min_rejection_db:
                return f"rejection {worst.value:.1f} dB at {worst.stimulus.f_hz:g} Hz is below {card.min_rejection_db:g} dB"  # type: ignore[union-attr]
        elif role == "robustness":
            y = self.summary(design).yield_
            if y < 0.5:
                return f"Monte Carlo yield {y:.0%} of {self.summary(design).n} boards is below 50 %"
        elif role == "headroom":
            _, clips, det = self.swing(design)
            clip = max(m.value for m in clips)
            if clip > 0.02:
                return f"clips {clip:.0%} of the time at the strongest input"
            if det.value < card.detect_threshold_v:
                return f"detector {det.value:.3f} V is below {card.detect_threshold_v:g} V at the weakest input"
        elif role == "kit":
            missing = not_in_kit(design, card.available_values)
            if missing:
                return f"{len(missing)} part(s) not in the kit ({', '.join(missing[:3])})"
        return None

    def evidence(self, role: str, design: Design) -> list[Measurement]:
        """The real measurements behind ``score`` / ``veto`` (SPEC 24.6: never empty, never an LLM number)."""
        if role == "selectivity":
            return self.rejections(design)
        if role == "robustness":
            s = self.summary(design)
            return [measure.mc_yield(s, sim_id=f"mc:{design_key(design)[:16]}:{s.seed}:{s.n}")]
        if role == "headroom":
            heads, clips, det = self.swing(design)
            return [min(heads, key=lambda m: m.value), max(clips, key=lambda m: m.value), det]
        node = last_filter_node(design)
        gain = find(self.measurements(design), "gain_db", node, f_hz=self.card.target_f0_hz)
        assert gain is not None
        return [gain]


class SimMember(FakeMember):
    """A :class:`FakeMember` whose objective and veto are :class:`SimObjectives` on real simulations, whose
    evaluations cite those measurements, and which counter-proposes (SPEC 11 step 1)."""

    def __init__(self, role: str, objectives: SimObjectives, *, reverse_ties: bool = False, **kwargs) -> None:
        super().__init__(
            role,
            score_fn=lambda d: objectives.score(role, d),
            veto_fn=lambda d: objectives.veto(role, d),
            propose_fn=self._pick,
            **kwargs,
        )
        self.objectives = objectives
        self.reverse_ties = reverse_ties
        self.known: dict[str, Design] = {}
        self.vetoed_keys: set[str] = set()

    def _candidates(self, ctx: ProposeContext) -> list[Design]:
        for d in [*ctx.seeded_designs, *(p.design for p in ctx.prior_proposals)]:
            self.known.setdefault(design_key(d), d)
        return list(self.known.values())

    def _pick(self, ctx: ProposeContext) -> list[StageSpec]:
        # the veto reasons broadcast after every round (SPEC 11 step 3) are remembered for the whole negotiation
        vetoed = {e.proposal_id for e in ctx.evaluations if e.hard_fail}
        proposals = [*ctx.prior_proposals, *(ctx.previous_round.proposals if ctx.previous_round else [])]
        self.vetoed_keys |= {design_key(p.design) for p in proposals if p.id in vetoed}
        pool = self._candidates(ctx)
        ok = [d for d in pool if design_key(d) not in self.vetoed_keys and self.veto_fn(d) is None] or pool
        if self.reverse_ties:
            ok = list(reversed(ok))
        return specs_of(max(ok, key=self.score_fn))

    async def propose(self, ctx: ProposeContext):
        self.objectives.use(ctx.requirement)
        await self.objectives.prepare_all([*ctx.seeded_designs, *(p.design for p in ctx.prior_proposals), *self.known.values()])
        return await super().propose(ctx)

    async def evaluate(self, ctx) -> EvaluateAllOut:
        self._enter("evaluate", ctx)
        self.objectives.use(ctx.requirement)
        await self.objectives.prepare_all([p.design for p in ctx.proposals])
        verdicts = []
        for proposal in ctx.proposals:
            design = proposal.design
            score, veto = self.score_fn(design), self.veto_fn(design)
            evidence = self.objectives.evidence(self.role, design)
            for m in evidence:
                self.store.record(m)
            verdicts.append(
                EvaluateOut(
                    proposal_id=proposal.id,
                    score=score,
                    hard_fail=veto is not None,
                    hard_fail_reason=veto,
                    evidence_measurement_ids=[m.id for m in evidence],
                    argument=f"{self.role}: {design.topology_label} scores {score:.2f}"
                    + (f"; veto: {veto}" if veto else "")
                    + f" ({', '.join(f'{m.name} {m.value:.3g}' for m in evidence)}).",
                    risk_kind=self.risk_kind,
                )
            )
        return EvaluateAllOut(verdicts=verdicts)


def sim_council(objectives: SimObjectives, reverse_ties: Sequence[str] = ()) -> list[SimMember]:
    risk = {"selectivity": "value_wrong", "robustness": "wrong_cap_decade"}
    return [
        SimMember(role, objectives, reverse_ties=role in reverse_ties, risk_kind=risk.get(role))
        for role in ("selectivity", "robustness", "headroom", "kit")
    ]


async def real_build(stages: list[StageSpec], card: RequirementCard) -> Design:
    return await asyncio.to_thread(design_from_specs, stages, card)


async def real_monte_carlo(design: Design, card: RequirementCard, n: int) -> McSummary:
    return await mc(design, card, n, seed=0)


def stores_of(members: Sequence[FakeMember]):
    by_role = {m.role: m.store for m in members}
    return lambda role, round_: by_role[role]


async def test_phase1_on_real_sims_decides_with_a_dissent():
    """SPEC 24.3 with the reference scenario's Monte Carlo event after round 2 (10-sample Monte Carlo)."""
    card = reference_card()
    objectives = SimObjectives(card)
    members = sim_council(objectives)
    scenario = load_scenario("beacon-demo-01")
    sink, gate = FakeSink(), FakeGate()
    decision = await run_phase1(
        card,
        members,
        seeded_designs(card),
        sink,
        gate,
        build_design=real_build,
        monte_carlo=real_monte_carlo,
        stores=stores_of(members),
        scheduled_events=[e for e in scenario.phase1.events if e.kind == "monte_carlo"],
        max_rounds=scenario.phase1.max_rounds,
        mc_samples=ROBUSTNESS_MC_SAMPLES,
    )
    table = []
    for r in decision.round_results:
        by_id = {p.id: p for p in r.proposals}
        chosen = by_id[r.chosen_id].design.topology_label if r.chosen_id in by_id else "-"
        vetoed = {e.proposal_id for e in r.evaluations if e.hard_fail}
        table.append(
            f"  round {r.round}: {r.rule_applied:<8} chosen {chosen:<14} "
            + ", ".join(f"{p.agent}={p.design.topology_label}{'(vetoed)' if p.id in vetoed else ''}" for p in r.proposals)
        )
    dissents = [d["dissent"] for d in sink.of("DissentRecorded")]
    print("\n" + "\n".join(table))
    print("  dissents: " + "; ".join(f"{d['agent']} margin {d['margin']:.2f}: {d['statement']}" for d in dissents))

    assert not decision.stopped and sink.count("DesignDecided") == 1
    assert decision.rule in ("dominant", "nash") and len(decision.round_results) <= 4
    assert not gate.asks, "no escalation on the reference requirement"
    # SPEC 24.3: at least one dissent, and it is a real one: the agent's preferred design survived the veto
    # and beats the chosen one on its own objective by more than the 0.10 margin
    assert dissents, "SPEC 24.3: the objectives must be in tension"
    for d in dissents:
        r = next(rr for rr in decision.round_results if rr.chosen_id == d["chosen_id"])
        scores = {e.proposal_id: e.score for e in r.evaluations if e.agent == d["agent"]}
        vetoed = {e.proposal_id for e in r.evaluations if e.hard_fail}
        assert d["preferred_id"] not in vetoed and d["preferred_id"] != d["chosen_id"]
        assert scores[d["preferred_id"]] - scores[d["chosen_id"]] == pytest.approx(d["margin"]) and d["margin"] > 0.10
    # SPEC 24.6: every evaluation carries real simulation evidence
    evaluations = [e for r in decision.round_results for e in r.evaluations]
    assert evaluations and all(e.evidence for e in evaluations)
    assert all(m.source in ("sim", "mc") and m.sim_id for e in evaluations for m in e.evidence)
    # the Monte Carlo event fired after round 2 and moved credibility from ground truth (SPEC 11.3)
    mc_events = [n for n in sink.of("NewInformation") if n["kind"] == "monte_carlo"]
    assert len(mc_events) == 1 and len(decision.round_results) >= 3, "a round with a scheduled event never ends by convergence"
    assert decision.mc_summary is not None and decision.mc_summary.n == ROBUSTNESS_MC_SAMPLES
