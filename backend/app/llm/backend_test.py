"""The ``test`` backend (SPEC 6.2): a deterministic, rule-based council that works the way an LLM agent does.

``make smoke`` and the offline tests run the whole pipeline through the same code path as a live run
(``CouncilAgent`` -> ``AgentBackend.run_step`` -> ``ToolSurface``); only the "model" differs. The policy reads the
step's data from the prompt (the fenced JSON block :mod:`app.agents.context_render` writes, i.e. exactly what an
LLM sees), calls the tool surface it is handed (budgets and measurement ids are enforced there), and derives the
output model from the tool results:

- **ProposeOut**: round 1 picks a different seed per role (Selectivity ``3xMFB-Q5``, Robustness ``2xMFB-Q3``,
  Headroom ``2xMFB-stagger``, Kit ``1xMFB-Q8+gain``); later rounds nudge the chosen design toward the role's
  objective (Selectivity +1 Q per filter, Robustness -1 Q, Headroom 20 % less gain, Kit one filter stage fewer
  with its gain moved into the gain stage), compile it with ``compile_design`` and respond to the chosen id.
- **EvaluateAllOut**: simulate every proposal (``simulate`` or ``compare``, within the budget), score it with the
  role's SPEC 10 formula, veto on the role's hard constraint, cite the measurement ids the tools returned.
  Robustness runs one ``monte_carlo`` per proposal design (its evaluate budget allows one per design,
  ``app.agents.base.MC_PER_PROPOSAL_ROLES``) and scores each by that yield; a proposal whose Monte Carlo it
  could not run gets no verdict (no estimate stands in for a simulation, SPEC 0).
- **ReactOut**: Robustness ``unchanged`` when the Monte Carlo yield meets ``min_yield`` else ``softened``;
  Selectivity ``softened`` when its favourite's yield is below another proposal's; the others ``unchanged``.
- **HypothesizeOut**: 1-3 entries of the fault library (``app/faults/beacon_faults.yaml``) of the role's bias
  kinds on stages the design has, nearest the first stage out of band, kept when ``predict_probe`` says they
  explain the mismatches and leave the stages that read correctly alone (mutation copied from the library).
- **BidOut**: the largest-EIG probe; near-ties (5 %) go to the probe on a stage the role suspects.
- **UpdateOut**: withdraw the role's hypotheses whose posterior fell below 0.02.
- **FixOut**: put the leading hypothesis' part back to its design value, or a rewire naming the location.

Usage is zero tokens and ``$0``; no sleeps. A prompt without the JSON block (or a model without a policy) falls
back to the canned outputs of :data:`CANNED`; ``outputs`` overrides any step.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import Purpose
from app.domain.debug import FixSpec
from app.domain.errors import StepFailed
from app.domain.steps import (
    BidOut,
    EvaluateAllOut,
    EvaluateOut,
    FixOut,
    HypothesisSpec,
    HypothesizeOut,
    ProposeOut,
    ReactOut,
    StageSpec,
    UpdateOut,
)
from app.domain.tools import StepBudget, Usage
from app.llm.backends import StepResult, ToolSurfaceLike
from app.llm.prompt_block import parse_context

log = logging.getLogger(__name__)

OutputBuilder = Callable[[str, str], BaseModel]
TEST_MODEL_NAME = "test:canned"

#: SPEC 10 round-1 picks (the task's policy): one seed per role so the council starts from four designs
ROUND1_SEEDS: dict[str, str] = {
    "selectivity": "3xMFB-Q5",
    "robustness": "2xMFB-Q3",
    "headroom": "2xMFB-stagger",
    "kit": "1xMFB-Q8+gain",
    "assembly": "3xMFB-Q5",
}
#: SPEC 10 "phase-2 hypothesis bias" as fault kinds (app.agents.roles.ROLE_SPECS says the same in words)
BIAS_KINDS: dict[str, tuple[str, ...]] = {
    "selectivity": ("value_wrong", "wrong_cap_decade"),
    "robustness": ("value_wrong",),
    "headroom": ("opamp_slow", "supply_sag"),
    "kit": ("value_wrong", "wrong_cap_decade"),
    "assembly": ("open", "short", "swapped", "missing_vref", "reversed_diode"),
}
Q_MIN, Q_MAX = 2.0, 10.0
HEADROOM_GAIN_STEP = 0.8
WITHDRAW_BELOW = 0.02
BID_TIE = 0.05
#: a hypothesis "explains" a mismatch when its predicted reading is this much closer to the bench than nominal
EXPLAIN_FRACTION = 0.35
OPAMP_TEMPLATES = frozenset({"tia", "mfb_bpf", "gain", "sk_bpf"})


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if not math.isfinite(x) else max(lo, min(hi, x))


def _finite(x: Any) -> bool:
    return isinstance(x, int | float) and math.isfinite(x)


# --- readings from tool payloads --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One measurement a tool returned, in the form the policy needs: id, name, node, where, value."""

    id: str
    name: str
    node: str | None
    at: str | None
    value: float | None


def _at(stimulus: dict[str, Any] | None, amp_min: float, amp_max: float) -> str | None:
    """``"2500Hz"`` (AC), ``"2000Hz/max"`` (transient) or None, the same spelling ``compare`` uses."""
    if not stimulus:
        return None
    f, a = float(stimulus.get("f_hz", 0.0)), float(stimulus.get("amp_a", 0.0))
    if a == 0:
        return f"{f:g}Hz"
    if math.isclose(a, amp_min, rel_tol=1e-6):
        return f"{f:.12g}Hz/min"
    if math.isclose(a, amp_max, rel_tol=1e-6):
        return f"{f:.12g}Hz/max"
    return f"{f:g}Hz/{a:g}A"


def _find(readings: Sequence[Reading], name: str, node: str | None = None, at: str | None = None) -> Reading | None:
    for r in readings:
        if r.name == name and (node is None or r.node == node) and (at is None or r.at == at) and _finite(r.value):
            return r
    return None


# --- design summaries (context_render.design_summary) -------------------------------------------------------------


def _stages(d: dict[str, Any]) -> list[dict[str, Any]]:
    return list(d.get("stages") or [])


def _mfb(d: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in _stages(d) if s.get("template") == "mfb_bpf"]


def _filter_out(d: dict[str, Any]) -> str:
    """The last filter output (SPEC 10 Selectivity / the Monte Carlo rejection check)."""
    mfb = _mfb(d)
    if mfb:
        return f"{mfb[-1]['id']}_out"
    nodes = _opamp_nodes(d)
    return nodes[-1] if nodes else "gain_out"


def _filter_out_of_specs(stages: Sequence[StageSpec]) -> str:
    """:func:`_filter_out` for stage specs (a design this step just compiled)."""
    return _filter_out({"stages": [{"id": s.stage_id, "template": s.template} for s in stages]})


def _opamp_nodes(d: dict[str, Any]) -> list[str]:
    return [f"{s['id']}_out" for s in _stages(d) if s.get("template") in OPAMP_TEMPLATES]


def _specs(d: dict[str, Any]) -> list[StageSpec]:
    """Stage specs that name exactly ``d``'s params (parts re-solved from them)."""
    return [StageSpec(stage_id=s["id"], template=s["template"], params=dict(s.get("params") or {})) for s in _stages(d)]


def _label_for(stages: Sequence[StageSpec], role: str) -> str:
    mfb = [s for s in stages if s.template == "mfb_bpf"]
    qs = [float(s.params.get("Q", 0.0)) for s in mfb]
    f0s = {round(float(s.params.get("f0", 0.0)), 3) for s in mfb}
    label = f"{len(mfb)}xMFB" + ("-stagger" if len(f0s) > 1 else "") + (f"-Q{max(qs):g}" if qs else "")
    gain = next((s for s in stages if s.template == "gain"), None)
    if role == "headroom" and gain is not None:
        label += f"-g{float(gain.params.get('gain', 1.0)):.2f}"
    return label[:40]


def _fmt_part(value: float, kind: str) -> str:
    unit = "ohm" if kind == "R" else "F" if kind == "C" else ""
    for scale, prefix in ((1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(value) >= scale * 0.999:
            return f"{value / scale:g} {prefix}{unit}".strip()
    return f"{value:g} {unit}".strip()


# --- the policy ---------------------------------------------------------------------------------------------------


class _Policy:
    """One step of one role: reads ``data`` (the prompt's JSON), calls ``tools``, returns the output model."""

    def __init__(
        self,
        role: str,
        data: dict[str, Any],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        withdrawn: set[tuple[str, str]] | None = None,
    ) -> None:
        self.role = role
        #: (role, hypothesis id) this backend already let go of (a co-held hypothesis stays on the table)
        self.withdrawn = withdrawn if withdrawn is not None else set()
        self.data = data
        self.tools = tools
        self.budget = budget
        self.card: dict[str, Any] = data.get("requirement") or {}
        self.calls = 0
        self.mc_runs = 0
        self.amp_min = float(self.card.get("amp_min_a", 0.0))
        self.amp_max = float(self.card.get("amp_max_a", 0.0))
        self.f0 = float(self.card.get("target_f0_hz", 2000.0))

    # -- tools -------------------------------------------------------------------------------------------------

    @property
    def calls_left(self) -> int:
        return self.budget.max_tool_calls - self.calls

    async def call(self, tool: str, **kwargs: Any) -> dict[str, Any] | None:
        """One tool call; None when the budget is spent or the tool answered with an error."""
        if self.calls >= self.budget.max_tool_calls:
            return None
        if tool == "monte_carlo":
            if self.mc_runs >= self.budget.max_mc_runs:
                return None
            self.mc_runs += 1
        self.calls += 1
        payload = await getattr(self.tools, tool)(**kwargs)
        if not isinstance(payload, dict) or payload.get("error"):
            log.info("test backend %s: %s failed: %s", self.role, tool, (payload or {}).get("error") if isinstance(payload, dict) else payload)
            return None
        return payload

    def _readings(self, payload: dict[str, Any]) -> list[Reading]:
        return [
            Reading(m["id"], m["name"], m.get("node"), _at(m.get("stimulus"), self.amp_min, self.amp_max), m.get("value"))
            for m in payload.get("measurements") or []
            if isinstance(m, dict) and "id" in m and "name" in m
        ]

    async def simulate(self, design_id: str, analysis: str = "ac", **args: Any) -> list[Reading] | None:
        payload = await self.call("simulate", design_id=design_id, analysis=analysis, args=args)
        return None if payload is None else self._readings(payload)

    async def gather(self, design_ids: Sequence[str], need_tran: bool, reserve: int = 0) -> dict[str, list[Reading]]:
        """Readings per design within the budget: one AC ``simulate`` per design when only AC is needed and it
        fits, else ``compare`` pairs (every analysis of two designs per call)."""
        out: dict[str, list[Reading]] = {d: [] for d in design_ids}
        if not need_tran and len(design_ids) <= self.calls_left - reserve:
            for did in design_ids:
                readings = await self.simulate(did, "ac")
                if readings:
                    out[did] = readings
            return out
        ids = list(design_ids)
        for i in range(0, len(ids), 2):
            if self.calls_left - reserve <= 0:
                break
            a = ids[i]
            b = ids[i + 1] if i + 1 < len(ids) else ids[i]
            payload = await self.call("compare", design_id_a=a, design_id_b=b)
            if payload is None:
                continue
            for row in payload.get("rows") or []:
                for did, key_id, key_v in ((a, "id_a", "a"), (b, "id_b", "b")):
                    if row.get(key_id):
                        out[did].append(Reading(row[key_id], row["name"], row.get("node"), row.get("at"), row.get(key_v)))
        return out

    # -- dispatch ----------------------------------------------------------------------------------------------

    async def run(self, output_model: type[BaseModel]) -> BaseModel:
        handlers = {
            ProposeOut: self.propose,
            EvaluateAllOut: self.evaluate,
            ReactOut: self.react,
            HypothesizeOut: self.hypothesize,
            BidOut: self.bid,
            UpdateOut: self.update,
            FixOut: self.fix,
        }
        handler = handlers.get(output_model)
        if handler is None:
            raise StepFailed(f"test backend has no policy for {output_model.__name__}")
        return await handler()

    # -- phase 1: propose --------------------------------------------------------------------------------------

    async def propose(self) -> ProposeOut:
        seeds = self.data.get("seeded_designs") or []
        if seeds:
            want = ROUND1_SEEDS.get(self.role, ROUND1_SEEDS["selectivity"])
            seed = next((s for s in seeds if s.get("label") == want), seeds[0])
            fact = await self._cite(seed["design_id"], seed, _filter_out(seed))
            return ProposeOut(
                stages=_specs(seed),
                rationale=f"{self.role}: I propose the {seed['label']} seed. {fact}",
                responding_to=[],
                design_id=seed["design_id"],
            )
        prior = self.data.get("prior_proposals") or []
        if not prior:
            raise StepFailed(f"{self.role} has nothing to propose or counter")
        chosen_id = (self.data.get("previous_round") or {}).get("chosen_id")
        base_p = next((p for p in prior if p["proposal_id"] == chosen_id), None) or self._fallback_base(prior)
        base = base_p["design"]
        responding = [base_p["proposal_id"]]
        nudged = self._nudge(base)
        if nudged is not None:
            stages, what = nudged
            label = _label_for(stages, self.role)
            payload = await self.call(
                "compile_design",
                stages=[s.model_dump(exclude_none=True) for s in stages],
                topology_label=label,
                parent_id=base["design_id"],
            )
            if payload is not None and payload.get("design_id"):
                fact = await self._cite(payload["design_id"], None, _filter_out_of_specs(stages), compiled=payload)
                return ProposeOut(
                    stages=stages,
                    rationale=f"{self.role}: I {what} on {base_p['agent']}'s {base['label']}, giving {label}. {fact}",
                    responding_to=responding,
                    design_id=payload["design_id"],
                )
        fact = await self._cite(base["design_id"], base, _filter_out(base))
        return ProposeOut(
            stages=_specs(base),
            rationale=f"{self.role}: I back {base_p['agent']}'s {base['label']} as it stands. {fact}",
            responding_to=responding,
            design_id=base["design_id"],
        )

    def _fallback_base(self, prior: list[dict[str, Any]]) -> dict[str, Any]:
        """Nothing was chosen last round: the proposal this role scored best among those nobody vetoed."""
        evals = self.data.get("evaluations") or []
        vetoed = {e["proposal_id"] for e in evals if e.get("hard_fail")}
        mine = {e["proposal_id"]: e["score"] for e in evals if e.get("agent") == self.role}
        pool = [p for p in prior if p["proposal_id"] not in vetoed] or prior
        own = [p for p in pool if p.get("agent") == self.role]
        return max(pool, key=lambda p: (mine.get(p["proposal_id"], -1.0), p in own))

    def _nudge(self, base: dict[str, Any]) -> tuple[list[StageSpec], str] | None:
        stages = _specs(base)
        mfb = [s for s in stages if s.template == "mfb_bpf"]
        gain = next((s for s in stages if s.template == "gain"), None)
        if self.role == "selectivity" and mfb:
            new_q = [min(Q_MAX, round(float(s.params.get("Q", 1.0)) + 1.0, 3)) for s in mfb]
            if all(math.isclose(q, float(s.params.get("Q", 1.0))) for q, s in zip(new_q, mfb, strict=True)):
                return None
            for s, q in zip(mfb, new_q, strict=True):
                s.params["Q"] = q
            return stages, "raised every filter's Q by 1"
        if self.role == "robustness" and mfb:
            new_q = [max(Q_MIN, round(float(s.params.get("Q", 1.0)) - 1.0, 3)) for s in mfb]
            if all(math.isclose(q, float(s.params.get("Q", 1.0))) for q, s in zip(new_q, mfb, strict=True)):
                return None
            for s, q in zip(mfb, new_q, strict=True):
                s.params["Q"] = q
            return stages, "lowered every filter's Q by 1"
        if self.role == "headroom" and gain is not None:
            g = float(gain.params.get("gain", 1.0))
            new_g = max(1.0, round(g * HEADROOM_GAIN_STEP, 3))
            if new_g >= g - 1e-9:
                return None
            gain.params["gain"] = new_g
            return stages, f"lowered the gain stage from {g:.3g} to {new_g:.3g}"
        if self.role == "kit" and len(mfb) >= 2 and gain is not None:
            dropped = mfb[-1]
            summary = next((s for s in _stages(base) if s["id"] == dropped.stage_id), {})
            g_drop = (summary.get("actual") or {}).get("gain") or dropped.params.get("gain", 1.0)
            stages = [s for s in stages if s.stage_id != dropped.stage_id]
            gain = next(s for s in stages if s.template == "gain")
            gain.params["gain"] = round(float(gain.params.get("gain", 1.0)) * float(g_drop), 3)
            return stages, f"removed filter stage {dropped.stage_id} and moved its gain into the gain stage"
        return None

    async def _cite(
        self, design_id: str, summary: dict[str, Any] | None, filter_out: str, compiled: dict[str, Any] | None = None
    ) -> str:
        """One simulated number backing a proposal (SPEC 10.2 rule 2), read where the role's evaluation reads it:
        rejection and the chain's Q at the last filter output ``filter_out`` (SPEC 10 Selectivity), never the
        first node that happens to carry the measurement name (the TIA output rejects nothing)."""
        min_rej = float(self.card.get("min_rejection_db", 0.0))
        if self.role == "headroom":
            readings = await self.simulate(design_id, "tran", f_hz=self.f0, amp="max") or []
            heads = [r for r in readings if r.name == "headroom_v" and _finite(r.value)]
            if heads:
                low = min(heads, key=lambda r: r.value)  # type: ignore[arg-type,return-value]
                return f"It keeps {low.value:.2f} V from the rails at {low.node} with the strongest input (headroom_v)."
            return "I could not simulate its headroom this step."
        readings = await self.simulate(design_id, "ac") or []
        if self.role == "robustness":
            q = _find(readings, "q_actual", filter_out)
            if q is not None:
                # the cascade's Q at the last filter output is higher than any one stage's: say which it is
                return (
                    f"The whole filter chain has Q {q.value:.1f} at {q.node} (q_actual); low Q means part tolerances "
                    "detune it less."
                )
            return "I could not simulate its Q this step."
        if self.role == "kit":
            gain = _find(readings, "gain_db", "gain_out", f"{self.f0:g}Hz")
            opamps = (compiled or {}).get("opamp_count") or (summary or {}).get("opamps")
            packages = max(1, math.ceil(int(opamps or 1) / 4))
            missing = (compiled or {}).get("not_in_kit")
            if missing is None:
                missing = ((summary or {}).get("kit") or {}).get("not_in_kit", [])
            text = f"It needs {opamps} op-amps ({packages} MCP6004 package{'s' if packages > 1 else ''})"
            text += f" and {len(missing)} part(s) outside the kit" if missing else " and every part is in the kit"
            return text + (f"; {gain.value:.1f} dB at {self.f0:g} Hz with these parts (gain_db)." if gain else ".")
        rows = [(float(f), _find(readings, "rejection_db", filter_out, f"{float(f):g}Hz")) for f in self.card.get("reject_f_hz", [])]
        got = [(f, r) for f, r in rows if r is not None]
        if got:
            f, worst = min(got, key=lambda fr: fr[1].value)  # type: ignore[arg-type,return-value]
            return (
                f"At {worst.node} it rejects {f:g} Hz by {worst.value:.1f} dB (rejection_db; the card needs {min_rej:g} dB)."
            )
        return "I could not simulate its rejection this step."

    # -- phase 1: evaluate -------------------------------------------------------------------------------------

    async def evaluate(self) -> EvaluateAllOut:
        proposals = self.data.get("proposals") or []
        designs: dict[str, dict[str, Any]] = {}
        for p in proposals:
            designs.setdefault(p["design_id"], p["design"])
        ids = list(designs)
        readings: dict[str, list[Reading]] = {d: [] for d in ids}
        mc: dict[str, dict[str, Any]] = {}
        if self.role == "robustness":  # its score is each design's Monte Carlo yield: one run per design
            for did in ids:
                payload = await self.call("monte_carlo", design_id=did)
                if payload is not None and payload.get("measurement_ids"):
                    mc[did] = payload
        else:
            readings = await self.gather(ids, need_tran=self.role == "headroom")
        verdicts: list[EvaluateOut] = []
        for p in proposals:
            did = p["design_id"]
            judged = self._judge(designs[did], readings.get(did, []), mc.get(did))
            if judged is None:
                continue
            score, veto, evidence, argument, risk = judged
            if not evidence:
                continue
            verdicts.append(
                EvaluateOut(
                    proposal_id=p["proposal_id"],
                    score=round(_clamp(score), 4),
                    hard_fail=veto is not None,
                    hard_fail_reason=veto,
                    evidence_measurement_ids=evidence,
                    argument=argument,
                    risk_kind=risk,
                )
            )
        if not verdicts:
            raise StepFailed(f"{self.role} could not measure any proposal")
        return EvaluateAllOut(verdicts=verdicts)

    def _judge(
        self, d: dict[str, Any], readings: list[Reading], mc: dict[str, Any] | None
    ) -> tuple[float, str | None, list[str], str, str | None] | None:
        if self.role == "selectivity":
            return self._selectivity(d, readings)
        if self.role == "robustness":
            return self._robustness(d, readings, mc)
        if self.role == "headroom":
            return self._headroom(d, readings)
        if self.role == "kit":
            return self._kit(d, readings)
        return self._assembly(d, readings)

    def _rejections(self, d: dict[str, Any], readings: list[Reading]) -> list[tuple[float, Reading]]:
        out = _filter_out(d)
        rows = [(float(f), _find(readings, "rejection_db", out, f"{float(f):g}Hz")) for f in self.card.get("reject_f_hz", [])]
        return [(f, r) for f, r in rows if r is not None]

    def _selectivity(self, d: dict[str, Any], readings: list[Reading]):
        got = self._rejections(d, readings)
        if not got:
            return None
        min_rej = float(self.card.get("min_rejection_db", 0.0))
        score = sum(_clamp((r.value - min_rej) / 20.0) for _, r in got) / len(got)  # type: ignore[operator]
        f_w, worst = min(got, key=lambda fr: fr[1].value)  # type: ignore[arg-type,return-value]
        veto = None
        if worst.value < min_rej:  # type: ignore[operator]
            veto = f"rejection {worst.value:.1f} dB at {f_w:g} Hz is below the {min_rej:g} dB minimum"
        argument = (
            f"{d['label']}: {worst.value:.1f} dB rejection at {f_w:g} Hz on {worst.node} (the card needs {min_rej:g} dB); "
            f"selectivity score {score:.2f}."
        )
        return score, veto, [r.id for _, r in got], argument, ("wrong_cap_decade" if score < 0.5 else None)

    def _robustness(self, d: dict[str, Any], readings: list[Reading], mc: dict[str, Any] | None):
        """Score = the design's Monte Carlo yield; no Monte Carlo, no verdict (never an estimate)."""
        if mc is not None:
            y, n = float(mc.get("yield", 0.0)), int(mc.get("n", 0))
            veto = f"Monte Carlo yield {y:.0%} of {n} boards is below 50 %" if y < 0.5 else None
            worst_stage = max((mc.get("fails_by_stage") or {}).items(), key=lambda kv: kv[1], default=None)
            blame = f"; most failures start in {worst_stage[0]}" if worst_stage and worst_stage[1] else ""
            argument = (
                f"{d['label']}: {y:.0%} of {n} simulated boards with {self.card.get('tolerance_r', 0.05):.0%} resistors and "
                f"{self.card.get('tolerance_c', 0.1):.0%} capacitors pass every hard limit (mc_yield){blame}."
            )
            return y, veto, list(mc["measurement_ids"]), argument, ("value_wrong" if y < 0.7 else None)
        return None

    def _headroom(self, d: dict[str, Any], readings: list[Reading]):
        at_max, at_min = f"{self.f0:.12g}Hz/max", f"{self.f0:.12g}Hz/min"
        heads = [r for n in _opamp_nodes(d) if (r := _find(readings, "headroom_v", n, at_max)) is not None]
        clips = [r for n in _opamp_nodes(d) if (r := _find(readings, "clip_fraction", n, at_max)) is not None]
        det = _find(readings, "det_v", "det_out", at_min)
        if not heads or det is None:
            return None
        supply = float(self.card.get("supply_v", 3.3))
        threshold = float(self.card.get("detect_threshold_v", 0.0))
        low = min(heads, key=lambda r: r.value)  # type: ignore[arg-type,return-value]
        clip = max(clips, key=lambda r: r.value) if clips else None  # type: ignore[arg-type,return-value]
        clip_v = float(clip.value) if clip is not None else 0.0  # type: ignore[arg-type]
        score = _clamp(float(low.value) / (supply / 2.0)) * (1.0 - _clamp(clip_v))  # type: ignore[arg-type]
        veto = None
        if clip_v > 0.02 and clip is not None:
            veto = f"clips {clip_v:.1%} of the time at {clip.node} with the strongest input"
        elif float(det.value) < threshold:  # type: ignore[arg-type]
            veto = f"detector output {det.value:.3f} V is below the {threshold:g} V threshold with the weakest input"
        argument = (
            f"{d['label']}: {low.value:.2f} V from the rail at {low.node} with the strongest input, clipping {clip_v:.1%}; "
            f"detector {det.value:.3f} V at the weakest input (needs {threshold:g} V)."
        )
        ids = [low.id, det.id] + ([clip.id] if clip is not None else [])
        return score, veto, ids, argument, ("opamp_slow" if score < 0.2 else None)

    def _gain_reading(self, d: dict[str, Any], readings: list[Reading]) -> Reading | None:
        nodes = _opamp_nodes(d)
        return _find(readings, "gain_db", nodes[-1] if nodes else None, f"{self.f0:g}Hz") or _find(readings, "gain_db")

    def _kit(self, d: dict[str, Any], readings: list[Reading]):
        gain = self._gain_reading(d, readings)
        if gain is None:
            return None
        facts = d.get("kit") or {}
        err = float(facts.get("mean_rounding_error") or 0.0)
        missing = list(facts.get("not_in_kit") or [])
        n_off = int(facts.get("distinct_values_not_in_kit") or 0)
        packages = int(facts.get("opamp_packages") or 1)
        score = _clamp(1.0 - err - 0.1 * n_off - 0.2 * (packages - 1))
        veto = f"{len(missing)} part value(s) are not in the kit ({', '.join(missing[:3])})" if missing else None
        argument = (
            f"{d['label']}: {d.get('opamps')} op-amps on {packages} MCP6004 package(s), parts {err:.1%} off ideal on "
            f"average, {n_off} value(s) outside the kit; {gain.value:.1f} dB at {self.f0:g} Hz with these parts."
        )
        return score, veto, [gain.id], argument, ("value_wrong" if score < 0.9 else None)

    def _assembly(self, d: dict[str, Any], readings: list[Reading]):
        gain = self._gain_reading(d, readings)
        if gain is None:
            return None
        facts = d.get("kit") or {}
        parts = int(facts.get("parts") or 0)
        packages = int(facts.get("opamp_packages") or 1)
        score = _clamp(1.0 - 0.02 * max(0, parts - 10) - 0.1 * (packages - 1))
        argument = (
            f"{d['label']}: {parts} parts on {packages} op-amp package(s) to wire; {gain.value:.1f} dB at {self.f0:g} Hz "
            "shows the chain works as drawn."
        )
        return score, None, [gain.id], argument, None

    # -- phase 1: react ----------------------------------------------------------------------------------------

    async def react(self) -> ReactOut:
        info = self.data.get("new_information") or {}
        kind = info.get("kind", "news")
        data = info.get("data") or {}
        labels = {p["proposal_id"]: f"{p['agent']}'s {p['label']}" for p in self.data.get("proposals") or []}
        if kind == "monte_carlo":
            y, n = data.get("mc_yield"), data.get("n")
            chosen = labels.get(data.get("proposal_id"), (self.data.get("current_choice") or {}).get("label", "the choice"))
            if self.role == "robustness" and _finite(y):
                target = float(self.card.get("min_yield", 0.9))
                if y >= target:
                    return ReactOut(
                        position_change="unchanged",
                        statement=f"robustness: Monte Carlo puts {chosen} at {y:.0%} of {n} boards, at or above the "
                        f"{target:.0%} target; my position is unchanged.",
                    )
                return ReactOut(
                    position_change="softened",
                    statement=f"robustness: Monte Carlo puts {chosen} at {y:.0%} of {n} boards, short of the {target:.0%} "
                    "target; I soften my support for it and will push for more margin.",
                )
            yields = {k: v for k, v in (data.get("mc_yield_by_proposal") or {}).items() if _finite(v)}
            own = [e for e in self.data.get("own_evaluations") or [] if e.get("proposal_id") in yields]
            if self.role == "selectivity" and own:
                fav = max(own, key=lambda e: e["score"])["proposal_id"]
                others = {k: v for k, v in yields.items() if k != fav}
                if others:
                    best = max(others, key=lambda k: others[k])
                    if yields[fav] < others[best]:
                        return ReactOut(
                            position_change="softened",
                            statement=f"selectivity: my favourite, {labels.get(fav, fav)}, passes on {yields[fav]:.0%} of "
                            f"boards against {others[best]:.0%} for {labels.get(best, best)}; I soften: rejection still "
                            "matters most to me, but not at any yield.",
                        )
                    return ReactOut(
                        position_change="unchanged",
                        statement=f"selectivity: my favourite, {labels.get(fav, fav)}, also has the best yield "
                        f"({yields[fav]:.0%}); my position is unchanged.",
                    )
            return ReactOut(
                position_change="unchanged",
                statement=f"{self.role}: the Monte Carlo result ({y:.0%} of {n} boards for {chosen}) does not touch my "
                "objective; my position is unchanged." if _finite(y) else f"{self.role}: my position is unchanged.",
            )
        text = info.get("text") or kind
        return ReactOut(
            position_change="unchanged",
            statement=f"{self.role}: noted ({text}); my position is unchanged and I will re-check my numbers on the "
            "next proposals.",
        )

    # -- phase 2: hypothesize ----------------------------------------------------------------------------------

    def _stage_index(self, design: dict[str, Any]) -> dict[str, int]:
        return {s["id"]: i for i, s in enumerate(_stages(design))}

    def _first_bad(self, design: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
        """The first stage (signal order) whose output read out of band, and those mismatches."""
        mismatches = [m for m in self.data.get("mismatches") or [] if m.get("node")]
        order = self._stage_index(design)
        by_stage = sorted(mismatches, key=lambda m: order.get(str(m["node"]).removesuffix("_out"), 99))
        if not by_stage:
            return None, []
        return str(by_stage[0]["node"]).removesuffix("_out"), by_stage

    @staticmethod
    def _applicable(fault: Any, design: dict[str, Any]) -> bool:
        stages = {s["id"]: s for s in _stages(design)}

        def has(location: str) -> bool:
            if location == "supply":
                return True
            stage_id, _, part = location.partition(".")
            stage = stages.get(stage_id)
            if stage is None:
                return False
            if part in ("vref", "opamp"):
                return stage.get("template") in OPAMP_TEMPLATES
            if part == "D1":
                return stage.get("template") == "peak_det"
            return part in (stage.get("parts") or {})

        if fault.kind == "no_fault" or not has(fault.location):
            return False
        swap = fault.mutation.swap_with
        return swap is None or has(swap)

    def _preference(self, fault: Any) -> int:
        part = fault.location.partition(".")[2]
        factor = fault.mutation.factor
        if self.role == "selectivity":
            return 0 if fault.kind == "wrong_cap_decade" or part in ("R2", "R3", "C1", "C2") else 1
        if self.role == "robustness":
            return 0 if factor is not None and 0.5 <= factor <= 2.0 else 1
        if self.role == "kit":
            decade = factor is not None and (factor >= 5 or factor <= 0.2)
            return 0 if fault.kind == "wrong_cap_decade" or decade else 1
        if self.role == "headroom":
            return 0 if fault.kind == "opamp_slow" else 1
        return BIAS_KINDS["assembly"].index(fault.kind) if fault.kind in BIAS_KINDS["assembly"] else 9

    def _candidates(self, design: dict[str, Any], first_bad: str | None) -> list[Any]:
        from app.faults.library import load_faults

        kinds = BIAS_KINDS.get(self.role, ())
        taken = {(h.get("fault_kind"), h.get("location")) for h in self.data.get("existing_hypotheses") or []}
        for attempt in self.data.get("prior_attempts") or []:
            diag = attempt.get("diagnosis") or {}
            taken.add((diag.get("fault_kind"), diag.get("location")))
        order = self._stage_index(design)
        bad = order.get(first_bad, 0) if first_bad is not None else 0

        def distance(fault: Any) -> float:
            if fault.location == "supply":
                return 0.5
            i = order.get(fault.location.partition(".")[0], 99)
            return float(bad - i) if i <= bad else 10.0 + (i - bad)

        faults = [
            (distance(f), self._preference(f), idx, f)
            for idx, f in enumerate(load_faults())
            if f.kind in kinds and self._applicable(f, design) and (f.kind, f.location) not in taken
        ]
        return [f for *_, f in sorted(faults, key=lambda t: t[:3])]

    def _value(self, mismatch: dict[str, Any], prediction: dict[str, Any] | None) -> float | None:
        """What a prediction says the mismatch's reading would be (vpp, or det_v = dc above mid-rail)."""
        if not prediction:
            return None
        if mismatch.get("name") == "det_v":
            return float(prediction["dc_mean"]) - float(self.card.get("supply_v", 3.3)) / 2.0
        if mismatch.get("name") == "dc":
            return float(prediction["dc_mean"])
        return float(prediction["vpp_mean"])

    async def hypothesize(self) -> HypothesizeOut:
        design = self.data.get("design") or {}
        first_bad, mismatches = self._first_bad(design)
        candidates = self._candidates(design, first_bad)
        if not candidates:
            raise StepFailed(f"{self.role} has no new hypothesis of its kinds for this design")
        chosen: list[tuple[Any, str]] = []
        if mismatches and design.get("design_id"):
            lead = mismatches[0]
            stimulus = lead.get("stimulus")
            group = [m for m in mismatches if m.get("stimulus") == stimulus]
            nominal = await self.call("predict_probe", design_id=design["design_id"], fault_mutation=None, node=lead["node"], stimulus=stimulus)
            base = (nominal or {}).get("all_nodes") or {}
            order = self._stage_index(design)
            upstream = [f"{s['id']}_out" for s in _stages(design) if order[s["id"]] < order.get(first_bad or "", 0)]
            for fault in candidates:
                if len(chosen) >= 3 or self.calls_left <= 0 or not base:
                    break
                if fault.location != "supply" and order.get(fault.location.partition(".")[0], 99) > order.get(first_bad or "", 0):
                    continue  # downstream of the first bad stage: cannot explain it
                mutation = fault.mutation.model_dump(exclude_none=True)
                payload = await self.call("predict_probe", design_id=design["design_id"], fault_mutation=mutation, node=lead["node"], stimulus=stimulus)
                if payload is None:
                    continue
                pred = payload.get("all_nodes") or {}
                explained = []
                for m in group:
                    v_h, y, mu0 = self._value(m, pred.get(m["node"])), float(m["measured"]), float(m["predicted_mean"])
                    if v_h is not None and abs(v_h - y) < EXPLAIN_FRACTION * abs(mu0 - y):
                        explained.append((m, v_h))
                if not explained or explained[0][0] is not lead:
                    continue
                clean = True
                for node in upstream:
                    p0, ph = base.get(node), pred.get(node)
                    if not p0 or not ph:
                        continue
                    tol = max(2.0 * math.hypot(p0["vpp_sigma"], ph["vpp_sigma"]), 0.1 * abs(p0["vpp_mean"]), 0.01)
                    if abs(ph["vpp_mean"] - p0["vpp_mean"]) > tol:
                        clean = False
                        break
                if not clean:
                    continue
                m, v_h = explained[0]
                chosen.append(
                    (
                        fault,
                        f"{self.role}: {first_bad} is the first stage out of band ({m['name']} at {m['node']} measured "
                        f"{float(m['measured']):.3f} V, expected {float(m['predicted_mean']):.3f} V); {fault.kind.replace('_', ' ')} at "
                        f"{fault.location} predicts {v_h:.3f} V there and leaves the earlier stages alone.",
                    )
                )
        if not chosen:
            fault = candidates[0]
            where = f"the first stage out of band is {first_bad}" if first_bad else "no stage reads out of band yet"
            chosen.append(
                (fault, f"{self.role}: {where}; my best guess within my bias is {fault.kind.replace('_', ' ')} at {fault.location}, "
                 "though my predictions do not fully explain the readings.")
            )
        return HypothesizeOut(
            hypotheses=[
                HypothesisSpec(
                    fault_kind=f.kind,
                    location=f.location,
                    mutation=f.mutation.model_dump(exclude_none=True),
                    statement=statement,
                )
                for f, statement in chosen[:3]
            ]
        )

    # -- phase 2: bid / update / fix ---------------------------------------------------------------------------

    async def bid(self) -> BidOut:
        table = [r for r in self.data.get("eig_table") or [] if r.get("probe_key")]
        if not table:
            raise StepFailed("no probe to bid for")
        best = max(float(r.get("eig_bits", 0.0)) for r in table)
        near = [r for r in table if float(r.get("eig_bits", 0.0)) >= best * (1.0 - BID_TIE)]
        hyps = self.data.get("hypotheses") or []
        suspects = [h["location"].partition(".")[0] for h in hyps if self.role in (h.get("proposers") or [h.get("agent")])]
        if not suspects:
            beliefs = [b for b in self.data.get("beliefs") or [] if b.get("location")]
            suspects = [beliefs[0]["location"].partition(".")[0]] if beliefs else []
        pick = next((r for s in suspects for r in near if r["probe_key"].startswith(f"{s}_out@")), near[0])
        why = f"{self.role}: {pick['probe_key']} has {float(pick['eig_bits']):.2f} bits of expected information"
        if pick is not table[0] and suspects:
            why += f", within 5 % of the best, and it looks at {pick['probe_key'].split('@')[0]}, where I suspect the fault"
        return BidOut(preferred_probe=pick["probe_key"], why=why + ".")

    def _describe(self, hid: str) -> str:
        for h in self.data.get("hypotheses") or []:
            if h.get("hypothesis_id") == hid:
                return f"{h['fault_kind'].replace('_', ' ')} at {h['location']}"
        return "no modelled fault (h0)" if hid == "h0" else hid

    async def update(self) -> UpdateOut:
        after = {b["hypothesis_id"]: float(b["posterior"]) for b in self.data.get("belief_after") or []}
        mine = set(self.data.get("your_hypotheses") or [])
        active = {h["hypothesis_id"] for h in self.data.get("hypotheses") or [] if h.get("status") == "active"}
        withdraw = sorted(
            h for h in mine & active if after.get(h, 0.0) < WITHDRAW_BELOW and (self.role, h) not in self.withdrawn
        )
        self.withdrawn.update((self.role, h) for h in withdraw)
        probe = self.data.get("probe") or {}
        result = self.data.get("result") or {}
        reading = ", ".join(f"{k} {float(v):.3f} V" for k, v in result.items() if _finite(v)) or "no reading"
        lead = max(after, key=lambda h: after[h]) if after else None
        text = f"{self.role}: {probe.get('probe_key', 'the probe')} read {reading}"
        if lead is not None:
            text += f"; {self._describe(lead)} now leads at {after[lead]:.0%}"
        if withdraw:
            text += f". I withdraw {', '.join(self._describe(h) for h in withdraw)}"
        return UpdateOut(statement=text + ".", withdraw_hypothesis_ids=withdraw)

    async def fix(self) -> FixOut:
        lead = self.data.get("leading_hypothesis") or {}
        design = self.data.get("design") or {}
        kind, location = lead.get("fault_kind", ""), lead.get("location", "")
        stage_id, _, part = location.partition(".")
        stage = next((s for s in _stages(design) if s["id"] == stage_id), None)
        value = (stage or {}).get("parts", {}).get(part) if part else None
        ref = f"{part[0]}_{stage_id}_{part}" if part and part[0] in "RCD" else None
        p = next((float(b["posterior"]) for b in self.data.get("beliefs") or [] if b.get("hypothesis_id") == lead.get("hypothesis_id")), None)
        odds = f" (posterior {p:.0%})" if p is not None else ""
        if kind in ("value_wrong", "wrong_cap_decade") and ref and value:
            fix = FixSpec(
                kind="component_change",
                component_ref=ref,
                new_value=float(value),
                instruction=f"Replace {ref} ({location}) with the {_fmt_part(float(value), part[0])} part the build sheet lists.",
            )
        elif kind == "open" and ref:
            fix = FixSpec(kind="rewire", component_ref=ref, instruction=f"Re-solder {ref} at {location}: one leg is not connected.")
        elif kind == "short" and ref:
            fix = FixSpec(kind="rewire", component_ref=ref, instruction=f"Remove the solder bridge across {ref} at {location}.")
        elif kind == "swapped" and ref:
            other = (lead.get("mutation") or {}).get("swap_with", "")
            o_stage, _, o_part = str(other).partition(".")
            o_ref = f"{o_part[0]}_{o_stage}_{o_part}" if o_part else other
            fix = FixSpec(
                kind="rewire", component_ref=ref, instruction=f"Swap {ref} ({location}) and {o_ref} ({other}) back to their build-sheet places."
            )
        elif kind == "missing_vref":
            fix = FixSpec(
                kind="rewire",
                component_ref=f"X_{stage_id}",
                instruction=f"Connect the reference input of op-amp X_{stage_id} to vref, the mid-supply rail ({location}).",
            )
        elif kind == "opamp_slow":
            fix = FixSpec(
                kind="rewire",
                component_ref=f"X_{stage_id}",
                instruction=f"Replace op-amp X_{stage_id} ({location}) with an {self.card.get('opamp', 'MCP6004')} section.",
            )
        elif kind == "supply_sag":
            fix = FixSpec(
                kind="rewire",
                component_ref="vcc",
                instruction=f"Restore the supply (location supply): vcc must read {float(self.card.get('supply_v', 3.3)):g} V at the board.",
            )
        elif kind == "reversed_diode" and ref:
            fix = FixSpec(kind="rewire", component_ref=ref, instruction=f"Turn {ref} around ({location}): the detector diode is reversed.")
        else:
            fix = FixSpec(kind="accept_recalibrate", instruction="Keep the board as built and recalibrate the threshold.")
        return FixOut(
            fix=fix,
            rationale=f"{self.role}: {kind.replace('_', ' ')} at {location} leads{odds}; this puts the board back to its build sheet.",
        )


# --- canned fallback (prompts without a context block, M0 tests) ----------------------------------------------------

#: what each role suspects first in phase 2 when no context is given, as (kind, location, mutation)
_ROLE_HYPOTHESES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "selectivity": ("wrong_cap_decade", "bpf1.C1", {"op": "scale", "factor": 10}),
    "robustness": ("value_wrong", "bpf2.R2", {"op": "scale", "factor": 1.3}),
    "headroom": ("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5}),
    "kit": ("value_wrong", "bpf2.R1", {"op": "scale", "factor": 10}),
    "assembly": ("open", "bpf2.R3", {"op": "set", "value": 1e12}),
}
_ROLE_SCORES: dict[str, float] = {"selectivity": 0.8, "robustness": 0.6, "headroom": 0.7, "kit": 0.9, "assembly": 0.5}


def _propose(role: str, prompt: str) -> ProposeOut:
    return ProposeOut(
        stages=[
            StageSpec(stage_id="tia", template="tia", params={"rf": 100e3}),
            StageSpec(stage_id="bpf1", template="mfb_bpf", params={"f0": 2000.0, "Q": 3.0, "gain": 3.0}),
            StageSpec(stage_id="bpf2", template="mfb_bpf", params={"f0": 2000.0, "Q": 3.0, "gain": 3.0}),
            StageSpec(stage_id="gain", template="gain", params={"gain": 5.0}),
            StageSpec(stage_id="det", template="peak_det", params={"tau_s": 0.01}),
        ],
        rationale=f"[{role}] Two Q=3 stages reject the neighbours with kit values.",
    )


def _evaluate(role: str, prompt: str) -> EvaluateAllOut:
    return EvaluateAllOut(
        verdicts=[
            EvaluateOut(
                proposal_id="unknown",
                score=_ROLE_SCORES.get(role, 0.5),
                hard_fail=False,
                evidence_measurement_ids=["canned-measurement"],
                argument=f"[{role}] Canned evaluation from the test backend.",
            )
        ]
    )


def _react(role: str, prompt: str) -> ReactOut:
    return ReactOut(position_change="unchanged", statement=f"[{role}] Nothing in the new information changes my view.")


def _hypothesize(role: str, prompt: str) -> HypothesizeOut:
    kind, location, mutation = _ROLE_HYPOTHESES.get(role, _ROLE_HYPOTHESES["assembly"])
    spec = HypothesisSpec(
        fault_kind=kind, location=location, mutation=mutation, statement=f"[{role}] suspects {kind} at {location}."
    )
    return HypothesizeOut(hypotheses=[spec])


def _bid(role: str, prompt: str) -> BidOut:
    return BidOut(preferred_probe="bpf1_out@2000Hz/max", why=f"[{role}] It splits the leading hypotheses.")


def _update(role: str, prompt: str) -> UpdateOut:
    return UpdateOut(statement=f"[{role}] The reading is consistent with my hypothesis.")


def _fix(role: str, prompt: str) -> FixOut:
    fix = FixSpec(
        kind="component_change",
        component_ref="R_bpf2_R1",
        new_value=8200.0,
        instruction="Replace R_bpf2_R1 with the 8.2 kOhm resistor from the kit.",
    )
    return FixOut(fix=fix, rationale=f"[{role}] Restores the designed value at the diagnosed location.")


CANNED: dict[type[BaseModel], OutputBuilder] = {
    ProposeOut: _propose,
    EvaluateAllOut: _evaluate,
    ReactOut: _react,
    HypothesizeOut: _hypothesize,
    BidOut: _bid,
    UpdateOut: _update,
    FixOut: _fix,
}


class TestBackend:
    """``AgentBackend`` answering every step from the rule-based policy (or :data:`CANNED` without a context).

    ``outputs`` maps an output model to a ``(role, prompt) -> output`` builder that replaces the policy for that
    step (tests script a single step this way)."""

    name = "test"
    __test__ = False  # not a pytest test class

    def __init__(
        self,
        model_name: str = TEST_MODEL_NAME,
        outputs: dict[type[BaseModel], OutputBuilder] | None = None,
    ) -> None:
        self.model_name = model_name
        self.overrides: dict[type[BaseModel], OutputBuilder] = dict(outputs or {})
        self.outputs: dict[type[BaseModel], OutputBuilder] = {**CANNED, **self.overrides}
        self.calls: list[tuple[str, str]] = []
        self.withdrawn: set[tuple[str, str]] = set()

    async def run_step(
        self,
        role: str,
        user_prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        purpose: Purpose = "agent",
        images: list[Path] | None = None,
    ) -> StepResult[Any]:
        started = time.perf_counter()
        self.calls.append((role, output_model.__name__))
        records = getattr(tools, "records", None)
        start = len(records) if isinstance(records, list) else 0
        data = parse_context(user_prompt)
        try:
            if output_model in self.overrides or data is None:
                builder = self.outputs.get(output_model)
                if builder is None:
                    raise StepFailed(f"test backend has no canned output for {output_model.__name__}")
                output = builder(role, user_prompt)
            else:
                output = await _Policy(role, data, tools, budget, self.withdrawn).run(output_model)
        except StepFailed as exc:
            # an abstention still costs what every test step costs (nothing): say so, so its LLMCall shows $0, not
            # an unknown cost (SPEC 6.2 "every step records an LLMCallEvent")
            exc.usage = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)  # type: ignore[attr-defined]
            exc.model_name = self.model_name  # type: ignore[attr-defined]
            exc.latency_ms = max(1, int((time.perf_counter() - started) * 1000))  # type: ignore[attr-defined]
            raise
        if not isinstance(output, output_model):
            output = output_model.model_validate(output)
        calls = list(records[start:]) if isinstance(records, list) else []
        return StepResult(
            output=output,
            tool_calls=calls,
            usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
            model_name=self.model_name,
            latency_ms=int((time.perf_counter() - started) * 1000),
            backend=self.name,
        )
