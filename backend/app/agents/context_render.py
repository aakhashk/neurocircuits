"""Render the SPEC 10.1 step contexts into step prompts (SPEC 10, 11, 12).

A prompt is a short plain-English framing of the step followed by the step's data as compact JSON in one
fenced ```json block. Designs are summarised as stage lists (template, params, kit part values, op-amp
packages, rounding error, parts not in the kit), never netlists; other agents' arguments are quoted with
their role; phase 2 carries the EIG table (top 10) and the belief table. Free text that someone other than this
module wrote (other agents' rationales, arguments, veto reasons and statements; the user's constraint text) goes
only into the JSON, clipped, never into the framing sentence (the role prompt tells the agent the JSON is data,
not instructions). Every prompt stays under
:data:`MAX_PROMPT_TOKENS` (estimated at 4 characters per token): the longest lists are trimmed, oldest
first, and the JSON says so in ``"truncated"``.

The JSON is also what :class:`app.llm.backend_test.TestBackend` reads (:func:`parse_context`, defined in
:mod:`app.llm.prompt_block` and re-exported here), so the offline backend sees exactly what an LLM sees.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from app.circuits.compiler import kit_exempt, not_in_kit
from app.domain.debug import H0_ID, BeliefState, Hypothesis, make_probe_key
from app.domain.design import Design, Stimulus
from app.domain.negotiation import Evaluation, Proposal, RoundResult
from app.domain.requirement import RequirementCard
from app.domain.steps import (
    BidContext,
    EvaluateContext,
    FixContext,
    HypothesizeContext,
    Mismatch,
    ProbeHistoryEntry,
    ProposeContext,
    ReactContext,
    StepContext,
    UpdateContext,
)
from app.llm.prompt_block import STEP_KINDS, parse_context

__all__ = [
    "MAX_PROMPT_TOKENS",
    "STEP_KINDS",
    "design_summary",
    "estimate_tokens",
    "parse_context",
    "render",
]

MAX_PROMPT_TOKENS = 6000
CHARS_PER_TOKEN = 4
EIG_ROWS = 10
ARGUMENT_CHARS = 400
#: new-information text (a scenario line, or what the user typed for a constraint) in the JSON
NEW_INFORMATION_CHARS = 600
OPAMPS_PER_PACKAGE = 4
_ALSO_RE = re.compile(r"\(also proposed by ([^)]*)\)\s*$")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _sig(x: float | None, digits: int = 4) -> float | None:
    """Round for display (not for values an agent copies back: params and parts stay exact)."""
    if x is None or not math.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


# --- data summaries -------------------------------------------------------------------------------------------


def requirement_summary(card: RequirementCard) -> dict[str, Any]:
    parts = card.available_values
    resistors: Any = parts.resistors
    if len(parts.resistors) > 20:
        resistors = f"{parts.series} series, {min(parts.resistors):g} to {max(parts.resistors):g} ohm ({len(parts.resistors)} values)"
    return {
        "title": card.title,
        "target_f0_hz": card.target_f0_hz,
        "reject_f_hz": list(card.reject_f_hz),
        "min_rejection_db": card.min_rejection_db,
        "supply_v": card.supply_v,
        "max_output_v": card.max_output_v,
        "detect_threshold_v": card.detect_threshold_v,
        "amp_min_a": card.input_signal.amp_min_a,
        "amp_max_a": card.input_signal.amp_max_a,
        "opamp": card.opamp,
        "opamp_gbw_hz": card.opamp_gbw_hz,
        "tolerance_r": card.tolerance_r,
        "tolerance_c": card.tolerance_c,
        "min_yield": card.min_yield,
        "kit_capacitors_f": list(parts.capacitors),
        "kit_resistors_ohm": resistors,
    }


def _kit_facts(design: Design, card: RequirementCard) -> dict[str, Any]:
    exempt = set(kit_exempt(design))
    errors = [
        c.rounding_error
        for s in design.stages
        for c in s.components
        if c.kind in ("R", "C") and c.ref not in exempt and c.rounding_error is not None
    ]
    missing = not_in_kit(design, card.available_values)
    off_values = {round(c.value, 15) for s in design.stages for c in s.components if c.ref in missing}
    return {
        "mean_rounding_error": _sig(sum(errors) / len(errors), 3) if errors else 0.0,
        "not_in_kit": missing,
        # never checked against the kit and never a reason to veto (the TIA's compensation capacitor)
        "kit_exempt": sorted(exempt),
        "distinct_values_not_in_kit": len(off_values),
        "opamp_packages": max(1, math.ceil(design.opamp_count / OPAMPS_PER_PACKAGE)),
        "parts": sum(1 for s in design.stages for c in s.components if c.kind in ("R", "C") and c.ref not in exempt),
    }


def design_summary(design: Design, card: RequirementCard) -> dict[str, Any]:
    """A design as an agent needs it: params and part values exact (so they can be copied into a proposal),
    realised params rounded, and the kit facts Kit scores on."""
    out: dict[str, Any] = {
        "design_id": design.id,
        "label": design.topology_label,
        "opamps": design.opamp_count,
        "stages": [
            {
                "id": s.stage_id,
                "template": s.template,
                "params": dict(s.params),
                **({"actual": {k: _sig(v) for k, v in s.actual.items()}} if s.actual else {}),
                "parts": {c.role: c.value for c in s.components if c.kind in ("R", "C")},
            }
            for s in design.stages
        ],
        "kit": _kit_facts(design, card),
    }
    if design.parent_id:
        out["parent_id"] = design.parent_id
    if design.overrides:
        out["overrides"] = dict(design.overrides)
    return out


def _probe_key(node: str, stimulus: Stimulus | None, card: RequirementCard) -> str:
    sig = card.input_signal
    try:
        return make_probe_key(node, stimulus, sig.amp_min_a, sig.amp_max_a)
    except ValueError:
        return f"{node}@{stimulus.f_hz:g}Hz/{stimulus.amp_a:g}A" if stimulus is not None else f"{node}@dc"


def _clip(text: str, n: int = ARGUMENT_CHARS) -> str:
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


def proposal_summary(p: Proposal, card: RequirementCard, with_design: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "proposal_id": p.id,
        "agent": p.agent,
        "round": p.round,
        "design_id": p.design.id,
        "label": p.design.topology_label,
        "rationale": _clip(p.rationale),
    }
    if p.responding_to:
        out["responding_to"] = list(p.responding_to)
    if with_design:
        out["design"] = design_summary(p.design, card)
    return out


def evaluation_summary(e: Evaluation) -> dict[str, Any]:
    out: dict[str, Any] = {
        "agent": e.agent,
        "proposal_id": e.proposal_id,
        "score": round(e.score, 3),
        "hard_fail": e.hard_fail,
        "argument": f"{e.agent}: \"{_clip(e.argument)}\"",
    }
    if e.hard_fail_reason:
        out["hard_fail_reason"] = _clip(e.hard_fail_reason)
    return out


def round_summary(r: RoundResult) -> dict[str, Any]:
    return {
        "round": r.round,
        "chosen_id": r.chosen_id,
        "rule": r.rule_applied,
        "pareto_ids": list(r.pareto_ids),
        "dissents": [
            {"agent": d.agent, "preferred_id": d.preferred_id, "margin": round(d.margin, 3), "statement": _clip(d.statement)}
            for d in r.dissents
        ],
    }


def belief_table(beliefs: BeliefState | None, hypotheses: Sequence[Hypothesis] = ()) -> list[dict[str, Any]]:
    if beliefs is None:
        return []
    by_id = {h.id: h for h in hypotheses}
    rows = []
    for hid, p in sorted(beliefs.posteriors.items(), key=lambda kv: -kv[1]):
        h = by_id.get(hid)
        row: dict[str, Any] = {"hypothesis_id": hid, "posterior": round(p, 4)}
        if hid == H0_ID:
            row["what"] = "no modelled fault (h0)"
        elif h is not None:
            row.update({"agent": h.agent, "fault_kind": h.fault_kind, "location": h.location})
        rows.append(row)
    return rows


def proposers(h: Hypothesis) -> list[str]:
    """Every agent that proposed ``h``: its ``agent`` plus the co-proposers the protocol names in the merged
    statement ("... (also proposed by kit, robustness)")."""
    m = _ALSO_RE.search(h.statement)
    others = [a.strip() for a in m.group(1).split(",") if a.strip()] if m else []
    return [h.agent, *[a for a in others if a != h.agent]]


def hypothesis_summary(h: Hypothesis) -> dict[str, Any]:
    return {
        "hypothesis_id": h.id,
        "agent": h.agent,
        "proposers": proposers(h),
        "fault_kind": h.fault_kind,
        "location": h.location,
        "mutation": h.mutation.model_dump(exclude_none=True),
        "status": h.status,
        "prior": round(h.prior, 4),
        "statement": _clip(h.statement, 200),
    }


def mismatch_summary(m: Mismatch, card: RequirementCard) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": m.name,
        "node": m.node,
        "probe_key": _probe_key(m.node, m.stimulus, card) if m.node else None,
        "measured": m.measured,
        "predicted_mean": m.predicted_mean,
        "predicted_sigma": m.predicted_sigma,
        "unit": m.unit,
    }
    if m.stimulus is not None:
        out["stimulus"] = m.stimulus.model_dump()
    return out


def probe_entry_summary(e: ProbeHistoryEntry, card: RequirementCard) -> dict[str, Any]:
    option = e.request.option
    out: dict[str, Any] = {
        "step": e.request.step,
        "probe_key": _probe_key(option.node, option.stimulus, card),
        "vpp": e.result.vpp,
        "dc": e.result.dc,
    }
    if e.belief_after is not None:
        top = sorted(e.belief_after.posteriors.items(), key=lambda kv: -kv[1])[:3]
        out["top_after"] = {hid: round(p, 3) for hid, p in top}
    return out


# --- per step -------------------------------------------------------------------------------------------------


def _propose(role: str, ctx: ProposeContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    data: dict[str, Any] = {}
    if ctx.round == 1 or ctx.seeded_designs:
        framing = (
            f"Round {ctx.round} of the design negotiation. Propose the design that best serves your objective: pick "
            "one of the seeded designs below (copy its stages and design_id) or compile a variant with compile_design "
            "and propose that design_id. Back your rationale with one tool result."
        )
        data["seeded_designs"] = [design_summary(d, card) for d in ctx.seeded_designs]
    else:
        prev = ctx.previous_round
        chosen = next((p for p in ctx.prior_proposals if prev is not None and p.id == prev.chosen_id), None)
        if chosen is not None and prev is not None:
            # the proposal id only (protocol-made); its label (agent-chosen text) stays in the JSON's prior_proposals
            who = "a seeded design" if chosen.agent == "seed" else f"{chosen.agent}'s proposal"
            last = f"Last round the council chose {who} {chosen.id} by rule {prev.rule_applied}."
        else:
            last = "Last round nothing was chosen (every proposal was vetoed or nobody proposed)."
        framing = (
            f"Round {ctx.round} of the design negotiation. {last} Counter-propose: change the chosen design (or "
            "another proposal) toward your objective, compile it with compile_design, and propose its stages and "
            "design_id. List the proposal ids you respond to in responding_to."
        )
    if ctx.prior_proposals:
        data["prior_proposals"] = [proposal_summary(p, card) for p in ctx.prior_proposals]
    if ctx.previous_round is not None:
        data["previous_round"] = round_summary(ctx.previous_round)
    if ctx.evaluations:
        data["evaluations"] = [evaluation_summary(e) for e in ctx.evaluations]
    if ctx.reactions:
        data["reactions"] = [
            {
                "agent": r.agent,
                "round": r.round,
                "position_change": r.reaction.position_change,
                "statement": f"{r.agent}: \"{_clip(r.reaction.statement)}\"",
            }
            for r in ctx.reactions
        ]
    if ctx.hard_fail_reasons:
        data["hard_fail_reasons"] = [_clip(r) for r in ctx.hard_fail_reasons]
    return framing, data, ["evaluations", "prior_proposals", "reactions", "seeded_designs"]


def _evaluate(role: str, ctx: EvaluateContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    what = "the fixes proposed for the diagnosed fault (each one is the board's design with that fix)" if ctx.round == 0 else f"every proposal of round {ctx.round}"
    framing = (
        f"Score {what} on your own objective, 0 to 1, with your formula, and set hard_fail when your hard "
        "constraint is violated. Simulate each design by its design_id (compare covers two designs in one call). "
        "Return one verdict per proposal_id, including your own, and cite the measurement ids your tool calls "
        "returned in this step as evidence_measurement_ids."
    )
    data: dict[str, Any] = {"proposals": [proposal_summary(p, card) for p in ctx.proposals]}
    if ctx.own_proposal_id:
        data["own_proposal_id"] = ctx.own_proposal_id
    if ctx.hard_fail_reasons:
        data["hard_fail_reasons"] = [_clip(r) for r in ctx.hard_fail_reasons]
    return framing, data, []


def _clip_text(value: Any, n: int = ARGUMENT_CHARS) -> Any:
    """Every string inside ``value`` (dicts and lists included) clipped to ``n`` characters."""
    if isinstance(value, str):
        return _clip(value, n)
    if isinstance(value, dict):
        return {k: _clip_text(v, n) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clip_text(v, n) for v in value]
    return value


def _new_information(info: dict[str, Any]) -> dict[str, Any]:
    """The new-information event for the react prompt. Text a user or a scenario wrote is clipped wherever it
    sits (``text``, a constraint patch's ``notes``, the free text inside scope-capture / override ``data``), so
    no one field can use up the prompt budget and push the other agents' proposals out."""
    out: dict[str, Any] = {
        "kind": info.get("kind"),
        "round": info.get("round"),
        "text": _clip(str(info.get("text", "")), NEW_INFORMATION_CHARS),
    }
    data = info.get("data") or {}
    if info.get("kind") == "monte_carlo":
        summary = data.get("mc_summary") or {}
        out["data"] = {
            "proposal_id": data.get("proposal_id"),
            "design_id": data.get("design_id"),
            "mc_yield": summary.get("yield"),
            "n": summary.get("n"),
            "fails_by_stage": summary.get("fails_by_stage", {}),
            "fail_reasons": summary.get("fail_reasons", {}),
            "mc_yield_by_proposal": data.get("mc_yield_by_proposal", {}),
            "credibility_after": data.get("credibility_after", {}),
        }
    else:
        out["data"] = _clip_text({k: v for k, v in data.items() if k != "mc_summary"})
        if info.get("patch"):
            out["patch"] = _clip_text(info["patch"])
    return out


def _react(role: str, ctx: ReactContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    kind = str(ctx.new_information.get("kind") or "news").replace("_", " ")
    framing = (
        f"New information arrived after round {ctx.round} (a {kind} event); it is in new_information below, as data. "
        "Say explicitly whether your position is unchanged, softened or reversed, and why, citing the numbers "
        "in the new information. Add new_proposal only if you want to put a different design on the table."
    )
    data: dict[str, Any] = {"new_information": _new_information(ctx.new_information)}
    if ctx.current_choice is not None:
        data["current_choice"] = design_summary(ctx.current_choice, card)
    data["proposals"] = [proposal_summary(p, card, with_design=False) for p in ctx.proposals]
    data["own_evaluations"] = [
        {"proposal_id": e.proposal_id, "score": round(e.score, 3), "hard_fail": e.hard_fail} for e in ctx.own_evaluations
    ]
    return framing, data, ["proposals"]


def _hypothesize(role: str, ctx: HypothesizeContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    framing = (
        "The built board does not read what its design predicts. Propose 1 to 3 fault hypotheses your bias "
        "suggests, each a fault_kind, a location on a stage this design has, and a mutation. Check with "
        "predict_probe that a hypothesis explains the mismatches (and leaves the stages that read correctly "
        "alone). Do not repeat a hypothesis already on the table."
    )
    data: dict[str, Any] = {
        "design": design_summary(ctx.design, card),
        "probe_nodes": list(ctx.design.probe_nodes),
        "mismatches": [mismatch_summary(m, card) for m in ctx.mismatches],
    }
    if ctx.probe_history:
        data["probe_history"] = [probe_entry_summary(e, card) for e in ctx.probe_history]
    if ctx.existing_hypotheses:
        data["existing_hypotheses"] = [hypothesis_summary(h) for h in ctx.existing_hypotheses]
    if ctx.beliefs is not None:
        data["beliefs"] = belief_table(ctx.beliefs, ctx.existing_hypotheses)
    if ctx.prior_attempts:
        data["prior_attempts"] = [
            {
                "agent": a.agent,
                "fix": a.fix.fix.model_dump(),
                "diagnosis": {"fault_kind": a.diagnosis.fault_kind, "location": a.diagnosis.location} if a.diagnosis else None,
                "still_out_of_band": [mismatch_summary(m, card) for m in a.mismatches_after],
            }
            for a in ctx.prior_attempts
        ]
    return framing, data, ["probe_history", "existing_hypotheses", "prior_attempts"]


def _bid(role: str, ctx: BidContext) -> tuple[str, dict[str, Any], list[str]]:
    framing = (
        "Choose the probe you want measured next. The protocol takes the probe with the largest expected "
        "information gain (EIG, in bits); near-ties go to the probe most credible agents bid for. Your bid is "
        "recorded. Copy a probe_key from the table."
    )
    data: dict[str, Any] = {
        "design": {"design_id": ctx.design.id, "label": ctx.design.topology_label, "probe_nodes": list(ctx.design.probe_nodes)},
        "eig_table": [{"probe_key": r.probe_key, "eig_bits": round(r.eig_bits, 4)} for r in ctx.eig_table[:EIG_ROWS]],
        "hypotheses": [hypothesis_summary(h) for h in ctx.hypotheses],
        "beliefs": belief_table(ctx.beliefs, ctx.hypotheses),
    }
    if len(ctx.eig_table) > EIG_ROWS:
        data["eig_table_note"] = f"top {EIG_ROWS} of {len(ctx.eig_table)} probes"
    return framing, data, ["hypotheses", "beliefs"]


def _update(role: str, ctx: UpdateContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    option = ctx.probe_request.option
    key = _probe_key(option.node, option.stimulus, card)
    framing = (
        f"The bench reading for {key} came back. Say what it means for your hypotheses in one or two sentences "
        "(name the reading and the posterior), and withdraw any of yours the reading has made implausible. You may "
        "add new hypotheses."
    )
    data: dict[str, Any] = {
        "probe": {"step": ctx.probe_request.step, "probe_key": key, "node": option.node},
        "result": {"vpp": ctx.result.vpp, "dc": ctx.result.dc},
        "predictions": {
            hid: {"vpp_mean": _sig(p.vpp_mean), "dc_mean": _sig(p.dc_mean)} for hid, p in list(option.predictions.items())[:12]
        },
        "belief_before": belief_table(ctx.belief_before, ctx.hypotheses),
        "belief_after": belief_table(ctx.belief_after, ctx.hypotheses),
        "hypotheses": [hypothesis_summary(h) for h in ctx.hypotheses],
        "your_hypotheses": [h.id for h in ctx.hypotheses if role in proposers(h)],
    }
    if ctx.probe_history:
        data["probe_history"] = [probe_entry_summary(e, card) for e in ctx.probe_history]
    return framing, data, ["probe_history", "predictions", "hypotheses"]


def _fix(role: str, ctx: FixContext) -> tuple[str, dict[str, Any], list[str]]:
    card = ctx.requirement
    lead = ctx.leading_hypothesis
    framing = (
        f"The council diagnosed {lead.fault_kind} at {lead.location}. Propose one fix: a component_change "
        "(component_ref copied exactly from component_refs below, e.g. R_bpf2_R1 is part R1 of stage bpf2, and "
        "new_value in ohms or farads), a rewire (an instruction that names the location), or accept_recalibrate. "
        "The fix must bring the board back to its design."
    )
    data: dict[str, Any] = {
        "leading_hypothesis": hypothesis_summary(lead),
        "design": design_summary(ctx.design, card),
        # the build sheet's part refs ("{kind}_{stage}_{role}"): a component_change must name one of these
        "component_refs": {c.ref: c.value for s in ctx.design.stages for c in s.components if c.kind in ("R", "C")},
        "beliefs": belief_table(ctx.beliefs, [lead]),
    }
    if ctx.probe_history:
        data["probe_history"] = [probe_entry_summary(e, card) for e in ctx.probe_history]
    return framing, data, ["probe_history", "beliefs"]


_RENDERERS = {
    "propose": (ProposeContext, _propose),
    "evaluate": (EvaluateContext, _evaluate),
    "react": (ReactContext, _react),
    "hypothesize": (HypothesizeContext, _hypothesize),
    "bid": (BidContext, _bid),
    "update": (UpdateContext, _update),
    "fix": (FixContext, _fix),
}


def _round_of(ctx: StepContext) -> int:
    return int(getattr(ctx, "round", 0) or 0)


def _dump(data: dict[str, Any]) -> str:
    return json.dumps(data, separators=(",", ":"), default=str, allow_nan=False)


def _jsonable(value: Any) -> Any:
    """NaN / inf are not JSON: they become null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


def _fit(data: dict[str, Any], trimmable: Sequence[str], budget_chars: int) -> dict[str, Any]:
    """Trim the ``trimmable`` lists (oldest entries first, in that order of priority) until the JSON fits."""
    notes: list[str] = []
    for key in trimmable:
        items = data.get(key)
        if not isinstance(items, list):
            continue
        dropped = 0
        while len(_dump(data)) > budget_chars and len(items) > 1:
            items.pop(0)
            dropped += 1
        if dropped:
            notes.append(f"{dropped} oldest {key} left out")
        if len(_dump(data)) <= budget_chars:
            break
    if len(_dump(data)) > budget_chars:
        # last resort: shorten every free-text field
        def shorten(v: Any) -> Any:
            if isinstance(v, str) and len(v) > 120:
                return v[:117] + "..."
            if isinstance(v, dict):
                return {k: shorten(x) for k, x in v.items()}
            if isinstance(v, list):
                return [shorten(x) for x in v]
            return v

        data = shorten(data)
        notes.append("free text shortened")
    if notes:
        data["truncated"] = "To fit the prompt budget: " + "; ".join(notes) + "."
    return data


def render(step: str, role: str, ctx: StepContext, output_model: str | None = None, max_tokens: int = MAX_PROMPT_TOKENS) -> str:
    """The step prompt for ``role``: framing, then the data as one fenced JSON block, then the output contract."""
    try:
        ctx_type, renderer = _RENDERERS[step]
    except KeyError:
        raise ValueError(f"unknown step {step!r}; choose one of {STEP_KINDS}") from None
    if not isinstance(ctx, ctx_type):
        raise TypeError(f"step {step!r} takes a {ctx_type.__name__}, not {type(ctx).__name__}")
    framing, body, trimmable = renderer(role, ctx)  # type: ignore[arg-type]
    card = ctx.requirement  # type: ignore[attr-defined]
    data: dict[str, Any] = {
        "step": step,
        "role": role,
        "round": _round_of(ctx),
        "requirement": requirement_summary(card),
        **body,
    }
    data = _jsonable(data)
    contract = (
        f"Answer with JSON matching the {output_model} schema; fill every field."
        if output_model
        else "Answer with JSON matching the schema you are given; fill every field."
    )
    head = f"You are the {role} agent. {framing}"
    budget_chars = max_tokens * CHARS_PER_TOKEN - len(head) - len(contract) - 32
    data = _fit(data, trimmable, budget_chars)
    return f"{head}\n\n```json\n{_dump(data)}\n```\n\n{contract}"
