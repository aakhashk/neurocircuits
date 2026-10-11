"""Command line entry: ``python -m app.cli <replay|live-check|report|live>`` (SPEC 6.4, 15, 23).

- ``replay`` (the ``make smoke`` path, SPEC 15 / 24.1): runs a scenario unattended through :class:`app.engine.RunEngine`
  with the real council (:func:`app.agents.roles.build_council`) on the configured backend (``CC_LLM_BACKEND=test``
  for smoke: the rule-based :class:`app.llm.backend_test.TestBackend`, no network), the replay bench and the replay
  policy gate; prints the phase-1 round table, the decision, the build sheet, the acceptance mismatches, each probe
  step, the diagnosis, the fix and the final status. ``--report`` builds the report (a placeholder until M5).
- ``live-check`` (SPEC 6.4): one phase-1 PROPOSE + EVALUATE round with the four phase-1 agents on the configured
  backend; prints backend, model, tokens, cost, latency, tool calls and whether every evaluation carried valid
  evidence; exits 1 on failure.
- ``report --run <id> [--pdf]``: delegates to ``app.report.builder`` (M5).
- ``live --scenario <id>``: like ``replay`` but the bench readings and the human decisions come from stdin.

On the Anthropic backend (``agent_sdk``, or an ``anthropic:`` model on ``pydantic_ai``) every header says
"Circuit Council — Powered by Claude" (SPEC 6.2 branding). Rate limits (SPEC 10.4): a warning lowers the run's
concurrency to 1 and is logged as ``RateLimited`` (:func:`app.agents.base.relay_rate_limits`); a rejection
pauses the run, and on a terminal :class:`CliRunControl` prints the reset time and resumes on its own then (or
stops with exit code 1 when the reset is more than :data:`RATE_LIMIT_MAX_WAIT_S` away).
"""

from __future__ import annotations

import argparse
import asyncio
import html
import logging
import math
import sys
import time
import webbrowser
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

NOT_YET = 2
FAILED = 1
#: replay defaults (as before M3): small enough that ``make smoke`` stays inside SPEC 24.1's minute on a cold
#: simulation cache. Live runs use CC_MC_SAMPLES and SPEC 12.3's 10-sample predictions.
REPLAY_MC_SAMPLES = 12
REPLAY_PREDICT_SAMPLES = 4
LIVE_PREDICT_SAMPLES = 10
ABBR = {"selectivity": "sel", "robustness": "rob", "headroom": "head", "kit": "kit", "assembly": "asm"}
BRAND = "Circuit Council — Powered by Claude"
#: a terminal run waits for a usage-limit reset at most this long (a five-hour window fits), else it stops
RATE_LIMIT_MAX_WAIT_S = 6 * 3600.0
#: how long to wait when the CLI did not say when the window resets
RATE_LIMIT_UNKNOWN_WAIT_S = 300.0
log = logging.getLogger(__name__)


def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


# --- wiring ----------------------------------------------------------------------------------------------------


def surface_factory(
    card: Any, registry: Any, mc_samples: int, predictor: Any = None, *, predictor_for: Callable[[Any], Any] | None = None
) -> Callable[[], Any]:
    """A fresh tool surface per agent step (budgets and measurement ids per step) over the run's shared design
    registry; the agent binds it to the step's requirement card. ``predictor_for(card)`` (see
    :func:`predictors_by_card`) gives ``predict_probe`` the predictor of that bound card, so a constraint that
    amends the card (op-amp speed, supply) reaches the agents' predictions as it reaches the protocol's."""
    from app.spice.toolsurface import ToolSurface

    def make() -> ToolSurface:
        return ToolSurface(
            card, registry=registry, predictor=predictor, predictor_for=predictor_for, mc_samples=mc_samples, mc_seed=0
        )

    return make


def predictors_by_card(n_mc: int, seed: int = 0) -> Callable[[Any], Any]:
    """``card -> make_predictor(card, n_mc, seed)``, one predictor per distinct card (the engine builds its phase-2
    predictor the same way from the amended card, and both share the simulation cache)."""
    from app.spice.predict import make_predictor

    made: dict[str, Any] = {}

    def get(card: Any) -> Any:
        key = card.model_dump_json(exclude={"id", "created_at"})
        if key not in made:
            made[key] = make_predictor(card, n_mc=n_mc, seed=seed)
        return made[key]

    return get


def _budget(settings: Any) -> Any:
    from app.domain.tools import StepBudget

    return StepBudget(max_tool_calls=6, max_mc_runs=1, max_turns=settings.agent_sdk_max_turns)


def _model_text(settings: Any, backend: Any = None) -> str:
    """The model each role runs on, as configured (``CC_MODEL`` / ``CC_MODEL_AGENT_<ROLE>``). The test backend
    answers every role itself, whatever ``CC_MODEL`` says, so it is named instead."""
    from app.domain.roles import AGENT_ROLES

    def shown(role: str | None) -> str:
        name = settings.resolve_model(role, "agent")
        if settings.resolve_backend("agent", role) == "test" and not name.startswith("test"):
            return str(getattr(backend, "model_name", "") or "test")
        return name

    base = shown(None)
    overrides = {r: shown(r) for r in AGENT_ROLES}
    extra = {r: m for r, m in overrides.items() if m != base}
    return base + (" (" + ", ".join(f"{r}={m}" for r, m in extra.items()) + ")" if extra else "")


def on_claude(settings: Any) -> bool:
    """True when any role runs on Anthropic's models: the agent_sdk backend, or an ``anthropic:`` model on
    pydantic_ai (SPEC 6.2 branding)."""
    from app.domain.roles import AGENT_ROLES

    for role in (None, *AGENT_ROLES):
        backend = settings.resolve_backend("agent", role)
        if backend == "agent_sdk" or (backend == "pydantic_ai" and settings.resolve_model(role, "agent").startswith("anthropic:")):
            return True
    return False


def _settings(cmd: str) -> Any:
    """``get_settings()``, or None after a one-line message when the environment is invalid (e.g. a misspelled
    ``CC_LLM_BACKEND``)."""
    from pydantic import ValidationError

    from app.config import get_settings

    try:
        return get_settings()
    except ValidationError as exc:
        first = exc.errors()[0]
        name = ".".join(str(x) for x in first.get("loc", ())) or "settings"
        print(f"{cmd}: invalid configuration: {name}: {first['msg']} (check CC_* in the environment or .env)", file=sys.stderr)
        return None


def backends_by_role(settings: Any, default_name: str, default: Any) -> Callable[[str], Any]:
    """``role -> backend`` for :func:`app.agents.roles.build_council`: the backend each role resolves to
    (``CC_MODEL_AGENT_<ROLE>=test:...`` gives that role the test backend), one instance per backend name, and
    on the test backend one per ``test:<name>`` model, so each role's ``LLMCall`` names its own test model."""
    from app.config import TEST_MODEL_PREFIX
    from app.llm.backends import get_backend

    def key(name: str, role: str | None) -> str:
        model = settings.resolve_model(role, "agent")
        return f"{name}|{model}" if name == "test" and model.startswith(TEST_MODEL_PREFIX) else name

    made: dict[str, Any] = {key(default_name, None): default}

    def for_role(role: str) -> Any:
        name = settings.resolve_backend("agent", role)
        k = key(name, role)
        if k not in made:
            made[k] = get_backend(name, role=role, settings=settings)
        return made[k]

    return for_role


# --- printing ----------------------------------------------------------------------------------------------------


def reduced_note(live: bool, mc_samples: int, predict_samples: int, configured_mc: int) -> str:
    """The line that says a replay ran a reduced Monte Carlo (SPEC 24.1's minute), so its yields are not read as
    the ``CC_MC_SAMPLES`` result; empty for a live run or when nothing was reduced."""
    if live or (mc_samples >= configured_mc and predict_samples >= LIVE_PREDICT_SAMPLES):
        return ""
    return (
        f"replay: reduced Monte Carlo ({mc_samples} boards per design instead of CC_MC_SAMPLES={configured_mc}, "
        f"{predict_samples}-sample predictions instead of {LIVE_PREDICT_SAMPLES}); yields and bands are coarser "
        "than a live run's"
    )


def print_phase1(decision: Any, events: Sequence[Any], reduced_mc: bool = False) -> None:
    from app.domain.roles import AGENT_ROLES

    print("\nPhase 1 - design negotiation")
    labels: dict[str, str] = {}
    for r in decision.round_results:
        labels.update({p.id: f"{p.agent}'s {p.design.topology_label}" for p in r.proposals})
    infos = _new_information_blocks(events)
    for r in decision.round_results:
        by_id = {p.id: p for p in r.proposals}
        chosen = by_id.get(r.chosen_id) if r.chosen_id else None
        head = f"  Round {r.round}: "
        head += f"chosen {labels.get(chosen.id)} by rule {r.rule_applied}" if chosen else f"nothing chosen (rule {r.rule_applied})"
        if r.pareto_ids:
            head += "; Pareto: " + ", ".join(by_id[pid].design.topology_label for pid in r.pareto_ids if pid in by_id)
        print(head)
        agents = [a for a in AGENT_ROLES if any(e.agent == a for e in r.evaluations)]
        if r.proposals:
            print(f"    {'proposal (agent: design)':<36}" + "".join(f"{ABBR.get(a, a[:4]):>6}" for a in agents) + "  veto")
        for p in r.proposals:
            row = {e.agent: e for e in r.evaluations if e.proposal_id == p.id}
            cells = "".join(f"{row[a].score:>6.2f}" if a in row else f"{'-':>6}" for a in agents)
            vetoes = "; ".join(f"{e.agent}: {e.hard_fail_reason}" for e in row.values() if e.hard_fail)
            name = f"{'*' if p.id == r.chosen_id else ' '}{p.agent}: {p.design.topology_label}"
            print(f"    {_short(name, 35):<36}{cells}  {_short(vetoes, 70) or '-'}")
        for d in r.dissents:
            print(f"    dissent: {d.agent} preferred {labels.get(d.preferred_id, d.preferred_id)} by {d.margin:.2f}")
        for text, reactions in infos.get(r.round, []):
            print(f"  After round {r.round}: {_short(text, 100)}")
            if reactions:
                print("    reactions: " + ", ".join(f"{a} {pos}" for a, pos in reactions))
    mc = decision.mc_summary
    reduced = ", reduced for replay" if reduced_mc else ""
    yield_text = f", Monte Carlo yield {mc.yield_:.0%} of {mc.n} boards{reduced}" if mc is not None else ""
    print(f"  Decision: {decision.design.topology_label} (rule {decision.rule}{yield_text})")
    for d in decision.dissents:
        print(f"  Dissent: {d.agent} preferred {labels.get(d.preferred_id, d.preferred_id)} by {d.margin:.2f}: {_short(d.statement, 140)}")


def _new_information_blocks(events: Sequence[Any]) -> dict[int, list[tuple[str, list[tuple[str, str]]]]]:
    """``round -> [(text, [(agent, position_change)])]`` from ``NewInformation`` and the reactions that follow."""
    out: dict[int, list[tuple[str, list[tuple[str, str]]]]] = {}
    current: list[tuple[str, str]] | None = None
    for e in events:
        if e.kind == "NewInformation" and e.payload.get("kind") != "fix":
            current = []
            out.setdefault(int(e.payload.get("round", 0)), []).append((str(e.payload.get("text", "")), current))
        elif e.kind == "AgentReacted" and current is not None:
            current.append((e.payload["agent"], e.payload["reaction"]["position_change"]))
        elif e.kind in ("ProposalSubmitted", "PhaseStarted"):
            current = None
    return out


def print_build(result: Any) -> None:
    sheet = result.build_sheet
    if result.board_note:
        print(f"\n  Note: {result.board_note}")
    if sheet is None:
        return
    parts = [row for row in sheet.rows if row.kind in ("R", "C")]
    packages = max(1, math.ceil(sheet.opamp_count / 4))
    print(
        f"\nBuild sheet - {sheet.topology_label}: {sheet.opamp_count} op-amps ({packages} MCP6004 package"
        f"{'s' if packages > 1 else ''}), {len(parts)} resistors and capacitors, {len(sheet.expected)} acceptance probes"
        + (f"; schematic {sheet.schematic_path}" if sheet.schematic_path else "")
    )


def print_acceptance(result: Any, fault: Any) -> None:
    design = result.design
    if design is None:
        return
    with_fault = f" with fault {fault.id} ({fault.description})" if fault is not None else ""
    print(f"\nBuild and test - {design.topology_label} built{with_fault}")
    acceptance = result.acceptance
    if acceptance is None:
        return
    for m in acceptance.mismatches:
        print(f"  Mismatch: {m.name} at {m.node}: measured {m.measured:.3f} {m.unit}, expected {m.predicted_mean:.3f} +- {3 * m.predicted_sigma:.3f}")
    if acceptance.verified:
        print("  Build verified: every acceptance probe is within its band")
    elif not acceptance.mismatches:
        print(f"  The build could not be verified ({len(acceptance.unchecked)} probe(s) unchecked); no debugging")


def print_phase2(result: Any, events: Sequence[Any], fault: Any) -> None:
    if result.outcome is None:
        return
    hyps: dict[str, dict[str, Any]] = {}

    def name(hid: str) -> str:
        h = hyps.get(hid)
        return "no modelled fault (h0)" if h is None or hid == "h0" else f"{h['fault_kind']} at {h['location']} ({h['agent']})"

    def top(posteriors: dict[str, float], k: int = 3) -> str:
        best = sorted(posteriors.items(), key=lambda kv: -kv[1])[:k]
        return ", ".join(f"{name(h)} {p:.2f}" for h, p in best if p > 0.005)

    eig: dict[int, list[dict[str, Any]]] = {}
    bids: dict[int, list[tuple[str, str]]] = {}
    pending: dict[str, Any] | None = None
    sessions = 0
    amp_min = result.requirement.input_signal.amp_min_a
    for e in events:
        p = e.payload
        if e.kind == "PhaseStarted" and p.get("phase") == "debug":
            sessions += 1
            print("\nPhase 2 - debug" + (" (again, after the fix)" if sessions > 1 else ""))
        elif e.kind == "HypothesisSubmitted":
            for h in p["hypotheses"]:
                hyps[h["id"]] = h
            new = [h for h in p["hypotheses"] if h["id"] != "h0"]
            print(f"  Hypotheses ({len(new)} + h0), prior: " + ", ".join(f"{name(h['id'])} {h['prior']:.2f}" for h in new))
        elif e.kind == "BeliefUpdated" and pending is None and p["belief"]["step"] == 0 and sessions:
            print(f"  Beliefs before the first probe: {top(p['belief']['posteriors'])}")
        elif e.kind == "ProbeOptionsComputed":
            eig[p["step"]] = p["options"][:3]
            bids[p["step"]] = []
        elif e.kind == "BidSubmitted":
            bids.setdefault(p["step"], []).append((p["agent"], p["preferred_probe"]))
        elif e.kind == "ProbeRequested":
            req = p["probe_request"]
            pending = {"step": req["step"], "key": _probe_key(req["option"], amp_min), "eig": req["option"].get("expected_info_gain_bits", 0.0)}
        elif e.kind == "MeasurementRecorded" and pending is not None and p.get("result"):
            pending["result"] = p["result"]
        elif e.kind == "BeliefUpdated" and pending is not None and "result" in pending:
            step = pending["step"]
            options = ", ".join(f"{o['probe_key']} {o['eig_bits']:.2f}" for o in eig.get(step, []))
            grouped: dict[str, list[str]] = {}
            for agent, key in bids.get(step, []):
                grouped.setdefault(key, []).append(agent)
            res = pending["result"]
            reading = ", ".join(f"{k} {res[k]:.3f} V" for k in ("vpp", "dc") if res.get(k) is not None)
            print(f"  step {step}: EIG top 3: {options or '-'}")
            print("          bids: " + ("; ".join(f"{', '.join(a)} -> {k}" for k, a in grouped.items()) or "-"))
            print(f"          probe {pending['key']} ({pending['eig']:.2f} bits): {reading} -> {top(p['belief']['posteriors'], 1)}")
            pending = None
        elif e.kind == "Diagnosed":
            hid = p["hypothesis_id"]
            h = hyps.get(hid, {})
            match = ""
            if fault is not None:
                right = (h.get("fault_kind"), h.get("location")) == (fault.kind, fault.location)
                match = f" ({'matches' if right else 'does not match'} the injected {fault.id}: {fault.kind} at {fault.location})"
            print(f"  Diagnosed: {name(hid)}, posterior {p['posterior']:.2f}{match}")
        elif e.kind == "Escalated" and p.get("kind") not in ("pick_design", "accept_fix"):
            text = (p.get("payload") or {}).get("text", "")
            action = (p.get("payload") or {}).get("physical_action")
            print(f"  Escalated ({p.get('kind')}): {_short(text, 120)}" + (f" Physical check: {_short(action, 120)}." if action else ""))
        elif e.kind == "HumanDecided" and p["decision"]["kind"] in ("stop", "continue") and sessions:
            print(f"  Human (policy): {p['decision']['kind']} - {_short(p['decision'].get('note', ''), 100)}")
    outcome = result.outcome
    if outcome.status != "diagnosed":
        print(f"  Debug ended: {outcome.status} after {outcome.probes_used} probe(s)")


def _probe_key(option: dict[str, Any], amp_min: float) -> str:
    stim = option.get("stimulus")
    if not stim:
        return f"{option['node']}@dc"
    amp = "min" if stim["amp_a"] <= amp_min * (1 + 1e-6) else "max"
    return f"{option['node']}@{stim['f_hz']:g}Hz/{amp}"


def print_fix(events: Sequence[Any]) -> None:
    proposed: list[str] = []
    for e in events:
        p = e.payload
        if e.kind == "FixProposed":
            fix = p["fix"]["fix"]
            what = fix["kind"] + (f" {fix['component_ref']}" if fix.get("component_ref") else "")
            if fix.get("new_value") is not None:
                what += f" -> {fix['new_value']:g}"
            proposed.append(f"{p['agent']}: {what}")
        elif e.kind == "FixDecided":
            if proposed:
                print("\nFix - proposals: " + "; ".join(proposed))
                proposed = []
            fix = (p.get("fix") or {}).get("fix") or {}
            ok = ", ".join(f"{a} {'passes' if v else 'fails'}" for a, v in (p.get("predicted_resolution") or {}).items())
            print(f"  Chosen: {p.get('agent')}'s fix by rule {p['rule']}: {_short(fix.get('instruction', '-'), 110)}")
            if ok:
                print(f"  Predicted resolution: {ok}")
            print(f"  {'Applied' if p.get('accepted') else 'Not applied'}: {_short(p.get('note', ''), 110)}")
        elif e.kind == "Resolved":
            note = str(p.get("note", "")).removeprefix("Resolved: ")
            print(f"  Resolved: {'verified' if p.get('verified') else 'not verified'} - {_short(note, 110)}")


def notional_cost(records: Sequence[Any]) -> float | None:
    """The CLI's notional dollar figure summed over subscription-billed steps (``SdkStepResult.billing ==
    "subscription"``, ``reported_cost_usd``); None when no step ran on a subscription. Not money spent: the
    ``LLMCall`` cost of those steps stays null (SPEC 21)."""
    figures = [
        float(getattr(rec.result, "reported_cost_usd", 0.0) or 0.0)
        for rec in records
        if rec.result is not None and getattr(rec.result, "billing", None) == "subscription"
    ]
    return sum(figures) if figures else None


def cost_text(costs: Sequence[float], notional: float | None) -> str:
    """One wording for replay and live-check: dollars billed, and/or the subscription's notional figure."""
    parts = [f"${sum(costs):.4f}"] if costs else []
    if notional is not None:
        parts.append(f"subscription (notional ${notional:.4f})")
    return " + ".join(parts) if parts else "cost unknown"


def print_summary(result: Any, events: Sequence[Any], wall_s: float, members: Sequence[Any] = ()) -> None:
    kinds = [e.kind for e in events]
    llm = [e for e in events if e.kind == "LLMCall"]
    tokens = sum(e.payload.get("input_tokens", 0) + e.payload.get("output_tokens", 0) for e in llm)
    costs = [e.payload.get("cost_usd") for e in llm if e.payload.get("cost_usd") is not None]
    cost = cost_text(costs, notional_cost([rec for m in members for rec in getattr(m, "history", [])]))
    print(
        f"\nStatus: {result.status}. {len(events)} events: {len(llm)} LLM calls ({tokens} tokens, "
        f"{cost}), {kinds.count('ToolCall')} tool calls, {kinds.count('SimRun')} simulations, "
        f"{kinds.count('Error')} errors; wall time {wall_s:.1f} s"
    )


def _placeholder_report(path: Path, run_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>Circuit Council run</title></head>\n"
        f"<body><h1>Run {html.escape(run_id)}</h1><p>The report builder arrives in M5. The event log "
        "(events.jsonl) has every step of this run.</p></body></html>\n",
        encoding="utf-8",
    )


def build_report(run_id: str, runs_dir: Path, pdf: bool = False) -> tuple[Path | None, bool]:
    """``(path, built_by_the_real_builder)``: ``app.report.builder.build(run_id)`` when it exists (M5), else the
    run's ``report.html`` placeholder (written when missing)."""
    try:
        from app.report.builder import build  # type: ignore[import-not-found]
    except ImportError:
        build = None
    if build is not None:
        out = build(run_id, pdf=pdf) if pdf else build(run_id)
        path = Path(out[0] if isinstance(out, tuple | list) else out) if out else runs_dir / run_id / "report.html"
        return path, True
    path = runs_dir / run_id / "report.html"
    if not path.exists():
        _placeholder_report(path, run_id)
    return path, False


# --- replay / live ----------------------------------------------------------------------------------------------


def _parse_policy(scenario: Any, items: list[str] | None) -> Any:
    from app.domain.human import ReplayPolicy

    policy = scenario.replay_policy.model_dump()
    for item in items or []:
        key, _, value = item.partition("=")
        policy[key.strip()] = value.strip()
    return ReplayPolicy.model_validate(policy)


def _run(args: argparse.Namespace, live: bool) -> int:
    from pydantic import ValidationError

    from app.agents.base import relay_rate_limits
    from app.agents.roles import build_council
    from app.domain.roles import AGENT_ROLES
    from app.engine import RunEngine
    from app.faults.library import get_fault
    from app.llm.backends import get_backend
    from app.protocol.interfaces import ReplayPolicyGate
    from app.runs import RunManager
    from app.scenarios.loader import load_requirement, load_scenario
    from app.spice.toolsurface import DesignRegistry

    cmd = "live" if live else "replay"
    settings = _settings(cmd)
    if settings is None:
        return NOT_YET
    try:
        scenario = load_scenario(args.scenario)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        print(f"{cmd}: unknown scenario {args.scenario!r} ({exc})", file=sys.stderr)
        return NOT_YET
    backend_name = settings.resolve_backend("agent")
    try:
        backend = get_backend(settings=settings)
    except RuntimeError as exc:
        print(f"{cmd}: {exc}", file=sys.stderr)
        return NOT_YET
    fault = None
    if not live:
        fault_id = args.fault or scenario.phase2.fault
        try:
            fault = get_fault(fault_id) if fault_id else None
        except KeyError:
            print(f"replay: unknown fault {fault_id!r}", file=sys.stderr)
            return NOT_YET
        try:
            scenario.replay_policy = _parse_policy(scenario, args.policy)
        except ValidationError as exc:
            print(f"replay: bad --policy: {exc.errors()[0]['msg']} ({', '.join(args.policy)})", file=sys.stderr)
            return NOT_YET
        scenario.phase2.fault = fault.id if fault is not None else None
    else:
        scenario.mode = "live"
        scenario.phase2.fault = None
    if getattr(args, "rounds", None):
        scenario.phase1.max_rounds = args.rounds
    if getattr(args, "max_probes", None):
        scenario.phase2.max_probes = args.max_probes
    mc_samples = getattr(args, "mc_samples", None) or (settings.mc_samples if live else REPLAY_MC_SAMPLES)
    predict_samples = getattr(args, "predict_samples", None) or (LIVE_PREDICT_SAMPLES if live else REPLAY_PREDICT_SAMPLES)

    per_role = backends_by_role(settings, backend_name, backend)
    try:  # a role-specific backend (CC_MODEL_AGENT_<ROLE>) that cannot be built fails before the run exists
        for role in AGENT_ROLES:
            per_role(role)
    except (RuntimeError, ValueError) as exc:
        print(f"{cmd}: {exc}", file=sys.stderr)
        return NOT_YET

    card = load_requirement(scenario.requirement)
    runs = RunManager(settings.runs_dir, strict_payloads=True)
    run_id = runs.create_run(scenario_id=scenario.id, requirement=card, mode=scenario.mode)
    events = runs.get(run_id)
    if on_claude(settings):
        print(BRAND)
    print(
        f"run {run_id}: scenario={scenario.id} mode={scenario.mode} backend={backend_name} ({type(backend).__name__}) "
        f"model={_model_text(settings, backend)} fault={fault.id if fault else '-'} dir={settings.runs_dir / run_id}"
    )
    registry = DesignRegistry()
    factory = surface_factory(card, registry, mc_samples, predictor_for=predictors_by_card(predict_samples, seed=0))
    members = build_council(per_role, factory, _budget(settings), events, phase=2, settings=settings)
    on = sorted({type(m.backend).__name__ for m in members})
    print(f"council: CouncilAgent x {len(members)} on {', '.join(on)}; Monte Carlo {mc_samples} boards, predictions {predict_samples} samples")
    reduced = reduced_note(live, mc_samples, predict_samples, settings.mc_samples)
    if reduced:
        print(reduced)
    kwargs: dict[str, Any] = {}
    if live:
        gate: Any = StdinGate()
        kwargs["bench"] = StdinBench(card)
    else:
        gate = ReplayPolicyGate(scenario.replay_policy)
    control = CliRunControl(settings.llm_max_concurrency, events)
    engine = RunEngine(
        run_id,
        card,
        scenario,
        members,
        events,
        gate,
        settings,
        fault=fault,
        designs=registry,
        mc_samples=mc_samples,
        predict_samples=predict_samples,
        seed=0,
        control=control,
        **kwargs,
    )
    unsubscribe = relay_rate_limits([m.backend for m in members], events, control)
    started = time.perf_counter()
    try:
        result = asyncio.run(control.run(engine.run_all()))
    except KeyboardInterrupt:
        print(f"\n{cmd}: interrupted", file=sys.stderr)
        return FAILED
    except asyncio.CancelledError:
        print(f"\n{cmd}: stopped: {control.stopped_reason or 'cancelled'}", file=sys.stderr)
        return FAILED
    finally:
        unsubscribe()
    wall = time.perf_counter() - started
    log_events = events.read()
    if result.decision is not None:
        print_phase1(result.decision, log_events, reduced_mc=bool(reduced))
    if result.status == "stopped" and result.build_sheet is None:
        print("  The run was stopped; nothing to build")
    print_build(result)
    print_acceptance(result, fault)
    print_phase2(result, log_events, fault)
    print_fix(log_events)
    print_summary(result, log_events, wall, members)
    if reduced:
        print(reduced)
    if args.report or getattr(args, "open", False):
        try:
            path, real = build_report(run_id, settings.runs_dir)
        except Exception as exc:  # noqa: BLE001 - the run is done; say what went wrong with the report
            print(f"report: failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return FAILED
        print(f"report: {path}" + ("" if real else " (placeholder: the report builder arrives in M5)"))
        if getattr(args, "open", False) and path is not None:
            webbrowser.open(path.resolve().as_uri())
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    if args.list:
        from app.scenarios.loader import list_scenarios

        for sc in list_scenarios():
            print(f"{sc.id:<18} mode={sc.mode:<7} requirement={sc.requirement:<20} fault={sc.fault or '-'}")
        return 0
    return _run(args, live=False)


def cmd_live(args: argparse.Namespace) -> int:
    return _run(args, live=True)


class CliRunControl:
    """The run's :class:`~app.protocol.interfaces.RunControl` on a terminal, where there is no resume button.

    Pausable like :class:`~app.protocol.interfaces.AsyncioRunControl`. When the protocol pauses the run after a
    usage-limit rejection (SPEC 10.4: it emits ``RunPaused`` with ``reset_at`` right after ``pause()``), this
    control prints the reset time and resumes on its own a few seconds after it (``RunResumed`` is logged), so
    the run neither hangs nor spends retries inside the rejected window. A reset further away than
    ``max_wait_s`` stops the run instead: the task given to :meth:`run` is cancelled and ``stopped_reason`` says
    why (the CLI exits 1)."""

    def __init__(
        self,
        concurrency: int,
        events: Any,
        *,
        max_wait_s: float = RATE_LIMIT_MAX_WAIT_S,
        unknown_wait_s: float = RATE_LIMIT_UNKNOWN_WAIT_S,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.concurrency = concurrency
        self.events = events
        self.max_wait_s = max_wait_s
        self.unknown_wait_s = unknown_wait_s
        self._sleep = sleep
        self._now = now
        self._running = asyncio.Event()
        self._running.set()
        self._main: asyncio.Task[Any] | None = None
        self._resumer: asyncio.Task[None] | None = None
        self.stopped_reason: str | None = None

    async def run(self, coro: Awaitable[Any]) -> Any:
        """Await ``coro`` as the task a too-distant reset cancels."""
        self._main = asyncio.ensure_future(coro)
        try:
            return await self._main
        finally:
            if self._resumer is not None and not self._resumer.done():
                self._resumer.cancel()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def pause(self) -> None:
        was_paused = self.paused
        self._running.clear()
        if not was_paused:
            self._resumer = asyncio.get_running_loop().create_task(self._resume_later())

    def resume(self) -> None:
        self._running.set()

    async def wait_if_paused(self) -> None:
        await self._running.wait()

    def _reset_at(self) -> str | None:
        read = getattr(self.events, "read", None)
        for event in reversed(read() if callable(read) else []):
            if event.kind == "RunPaused":
                return event.payload.get("reset_at")
        return None

    async def _resume_later(self) -> None:
        await asyncio.sleep(0)  # report_rate_limit emits RunPaused (with reset_at) right after pause()
        reset_at = self._reset_at()
        wait = self.unknown_wait_s
        when = "in a few minutes (the reset time is unknown)"
        if reset_at:
            try:
                reset = datetime.fromisoformat(reset_at)
                wait = max(0.0, reset.timestamp() - self._now()) + 5.0
                when = f"at {reset.astimezone().strftime('%H:%M %Z')} ({reset.astimezone(UTC).isoformat()})"
            except ValueError:
                pass
        if wait > self.max_wait_s:
            self.stopped_reason = f"Claude usage limit reached; it resets {when}, too far away to wait"
            print(f"\n[paused] {self.stopped_reason}. Run again after the reset.", flush=True)
            if self._main is not None:
                self._main.cancel()
            return
        print(f"\n[paused] Claude usage limit reached; the run resumes {when}. Press Ctrl+C to stop.", flush=True)
        await self._sleep(wait)
        print("[resumed]", flush=True)
        self.events.emit("RunResumed", {})
        self.resume()


# --- live mode on a terminal ----------------------------------------------------------------------------------------


async def _ask(prompt: str) -> str | None:
    try:
        return (await asyncio.to_thread(input, prompt)).strip()
    except EOFError:
        return None


async def _ask_float(prompt: str) -> float | None:
    while True:
        text = await _ask(prompt)
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            print("  please type a number in volts, or press Enter to skip")


class StdinGate:
    """A HumanGate for terminal demos: prints the escalation and reads the answer (EOF = stop)."""

    async def ask(self, kind: str, payload: dict[str, Any]) -> Any:
        from app.domain.human import HumanDecision

        print(f"\n[decision needed: {kind}] {payload.get('text', '')}")
        if kind == "pick_design":
            ids = list(payload.get("pareto_ids") or [])
            for i, pid in enumerate(ids, start=1):
                scores = {a: round(s[pid], 2) for a, s in (payload.get("scores") or {}).items() if pid in s}
                print(f"  {i}. {pid} {scores}")
            answer = await _ask("pick a number (Enter = 1, 'stop' to stop): ")
            if answer is None or answer.lower() == "stop" or not ids:
                return HumanDecision(kind="stop", payload={"reason": "user"}, note="terminal")
            index = int(answer) - 1 if answer.isdigit() and 0 < int(answer) <= len(ids) else 0
            return HumanDecision(kind="pick_design", payload={"proposal_id": ids[index]}, note="terminal")
        if kind == "accept_fix":
            answer = await _ask("apply this fix and re-measure? [Y/n/stop]: ")
            if answer is None or answer.lower() == "stop":
                return HumanDecision(kind="stop", payload={"reason": "user"}, note="terminal")
            return HumanDecision(kind="accept_fix", payload={"accepted": not answer.lower().startswith("n")}, note="terminal")
        answer = await _ask("continue or stop? [c/S]: ")
        if answer and answer.lower().startswith("c"):
            return HumanDecision(kind="continue", payload={"escalation": kind}, note="terminal")
        return HumanDecision(kind="stop", payload={"reason": kind}, note="terminal")


class StdinBench:
    """A Bench for terminal demos: prints the probe instructions and reads Vpp / DC from stdin (confirmed by
    typing them, SPEC 18)."""

    def __init__(self, requirement: Any) -> None:
        self.requirement = requirement

    async def measure(self, request: Any) -> Any:
        from app.domain.debug import ProbeResult, make_probe_key
        from app.domain.errors import ProbeUnreachable

        option = request.option
        sig = self.requirement.input_signal
        key = make_probe_key(option.node, option.stimulus, sig.amp_min_a, sig.amp_max_a)
        print(f"\n[measure {key}]\n{request.instructions}")
        vpp = await _ask_float("  Vpp in volts (Enter to skip): ")
        dc = await _ask_float("  DC in volts (Enter to skip): ")
        if vpp is None and dc is None:
            raise ProbeUnreachable(key, "no reading entered")
        freq = option.stimulus.f_hz if option.stimulus is not None else None
        return ProbeResult(request_id=request.id, vpp=vpp, dc=dc, freq_hz=freq, source="manual", confirmed_by_user=True)

    async def acceptance(self, design: Any) -> list[Any]:
        from app.domain.design import Measurement
        from app.domain.errors import ProbeUnreachable
        from app.protocol.acceptance import acceptance_probes, checked_reading

        out = []
        vref = self.requirement.supply_v / 2.0
        for probe in acceptance_probes(design, self.requirement):
            try:
                result = await self.measure(probe)
            except ProbeUnreachable:
                continue
            option = probe.option
            if checked_reading(option, self.requirement) == "dc" and result.dc is not None:
                out.append(Measurement(name="det_v", node=option.node, stimulus=option.stimulus, value=result.dc - vref, unit="V", source="bench"))
            elif result.vpp is not None:
                out.append(Measurement(name="vpp", node=option.node, stimulus=option.stimulus, value=result.vpp, unit="V", source="bench"))
        return out


# --- live-check ---------------------------------------------------------------------------------------------------


class ListSink:
    """In-memory EventSink (live-check writes nothing under runs/)."""

    def __init__(self, run_id: str = "live-check") -> None:
        self.run_id = run_id
        self.events: list[Any] = []

    def emit(self, kind: str, payload: dict[str, Any]) -> Any:
        from app.domain.events import Event
        from app.domain.ids import utc_now

        event = Event(seq=len(self.events) + 1, ts=utc_now(), run_id=self.run_id, kind=kind, payload=payload)  # type: ignore[arg-type]
        self.events.append(event)
        return event

    def read(self) -> list[Any]:
        return list(self.events)


def cmd_live_check(args: argparse.Namespace) -> int:
    from app.agents.base import relay_rate_limits
    from app.agents.roles import build_council
    from app.circuits.compiler import design_from_specs
    from app.circuits.seeds import seeded_designs
    from app.llm.backends import get_backend
    from app.protocol.interfaces import NoopRunControl, ReplayPolicyGate
    from app.protocol.phase1 import run_phase1
    from app.scenarios.loader import load_requirement
    from app.spice.montecarlo import mc
    from app.spice.toolsurface import DesignRegistry

    settings = _settings("live-check")
    if settings is None:
        print("live-check: FAILED", file=sys.stderr)
        return FAILED
    backend_name = settings.resolve_backend("agent")
    try:
        backend = get_backend(settings=settings)
    except (RuntimeError, ValueError) as exc:
        print(f"live-check: FAILED: {exc}", file=sys.stderr)
        return FAILED
    card = load_requirement(args.requirement)
    registry = DesignRegistry()
    sink = ListSink()
    mc_samples = args.mc_samples or settings.mc_samples
    try:
        council = build_council(
            backends_by_role(settings, backend_name, backend),
            surface_factory(card, registry, mc_samples),
            _budget(settings),
            sink,
            phase=1,
            settings=settings,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"live-check: FAILED: {exc}", file=sys.stderr)
        return FAILED
    if on_claude(settings):
        print(BRAND)
    print(f"live-check: backend={backend_name} ({type(backend).__name__}) model={_model_text(settings, backend)}")
    print(f"  one phase-1 round (PROPOSE + EVALUATE) with {len(council)} agents on {card.title}")

    async def build(stages: list[Any], requirement: Any) -> Any:
        return await asyncio.to_thread(design_from_specs, stages, requirement)

    async def monte_carlo(design: Any, requirement: Any, n: int) -> Any:
        return await mc(design, requirement, n, seed=0)

    control = NoopRunControl(settings.llm_max_concurrency)  # a check fails fast: no waiting out a rejection
    unsubscribe = relay_rate_limits([m.backend for m in council], sink, control)
    started = time.perf_counter()
    try:
        decision = asyncio.run(
            run_phase1(
                card,
                council,
                seeded_designs(card),
                sink,
                ReplayPolicyGate(),
                build_design=build,
                monte_carlo=monte_carlo,
                stores=lambda role, round_: next(m.store for m in council if m.role == role),
                max_rounds=1,
                mc_samples=mc_samples,
                designs=registry,
                control=control,
            )
        )
    except Exception as exc:  # noqa: BLE001 - report, do not crash
        print(f"live-check: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return FAILED
    finally:
        unsubscribe()
    wall = time.perf_counter() - started
    events = sink.events
    llm = [e.payload for e in events if e.kind == "LLMCall"]
    tools = [e.payload for e in events if e.kind == "ToolCall"]
    # rows and totals both come from the LLMCall payloads (StepRecord.llm), so they always agree
    print(f"  {'agent':<12}{'step':<9}{'model':<26}{'in tok':>8}{'out tok':>9}{'cost $':>10}{'latency':>10}{'tools':>7}")
    for member in council:
        for rec in member.history:
            call = rec.llm
            if call is not None:
                notional = notional_cost([rec])
                cost = f"{call.cost_usd:.4f}" if call.cost_usd is not None else f"~{notional:.4f}" if notional is not None else "-"
                print(
                    f"  {member.role:<12}{rec.step:<9}{_short(call.model_name or '-', 25):<26}{call.input_tokens:>8}"
                    f"{call.output_tokens:>9}{cost:>10}{call.latency_ms / 1000:>9.1f}s{call.tool_call_count:>7}"
                )
            if not rec.ok:
                print(f"  {member.role:<12}{rec.step:<9}failed: {_short(rec.error or '', 70)} ({len(rec.tool_calls)} tool calls)")
    proposals = [e for e in events if e.kind == "ProposalSubmitted"]
    evaluations = [e.payload["evaluation"] for e in events if e.kind == "EvaluationSubmitted"]
    errors = [e.payload for e in events if e.kind == "Error"]
    expected = len(council) * len(proposals)
    valid = sum(1 for ev in evaluations if ev.get("evidence"))
    costs = [c["cost_usd"] for c in llm if c.get("cost_usd") is not None]
    notional = notional_cost([rec for m in council for rec in m.history])
    if notional is not None:
        print("  (~ = notional figure the agent CLI reports for subscription steps; no money is billed per call)")
    print(
        f"  totals: {len(llm)} LLM calls, {sum(c['input_tokens'] for c in llm)} input / {sum(c['output_tokens'] for c in llm)} "
        f"output tokens, cost {cost_text(costs, notional)}, {len(tools)} tool calls "
        f"({sum(1 for t in tools if not t.get('ok', True))} failed), wall {wall:.1f} s"
    )
    print(f"  proposals: {len(proposals)} of {len(council)}; evaluations with valid evidence: {valid} of {expected}")
    if decision is not None and not decision.stopped:
        print(f"  round result: {decision.design.topology_label} (rule {decision.rule})")
    labels = {e.payload["proposal"]["id"]: e.payload["proposal"]["design"]["topology_label"] for e in proposals}
    for e in events:
        if e.kind == "DissentRecorded":
            d = e.payload["dissent"]
            print(f"  dissent: {d['agent']} preferred {labels.get(d['preferred_id'], d['preferred_id'])} by {d['margin']:.2f}")
    for err in errors:
        print(f"  error: {err.get('where')}: {_short(err.get('message', ''), 140)}")
    ok = len(proposals) == len(council) and expected > 0 and valid == expected == len(evaluations)
    print("live-check: OK" if ok else "live-check: FAILED")
    return 0 if ok else FAILED


# --- report -------------------------------------------------------------------------------------------------------


def cmd_report(args: argparse.Namespace) -> int:
    from app.config import get_settings

    settings = get_settings()
    if not args.run:
        print("report: give --run <id>", file=sys.stderr)
        return NOT_YET
    if not (settings.runs_dir / args.run / "events.jsonl").exists():
        print(f"report: no run {args.run!r} under {settings.runs_dir}", file=sys.stderr)
        return NOT_YET
    try:
        path, real = build_report(args.run, settings.runs_dir, pdf=args.pdf)
    except Exception as exc:  # noqa: BLE001
        print(f"report: failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return FAILED
    if not real:
        print(f"report: {path} (placeholder: the report builder arrives in M5{'; no PDF yet' if args.pdf else ''})")
        return 0
    print(f"report: {path}")
    return 0


# --- parser ---------------------------------------------------------------------------------------------------------


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Circuit Council command line")
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LOG_LEVELS,
        default=None,
        help="logging level (default: CC_LOG_LEVEL, else WARNING). SPEC 21: INFO logs one line per event, DEBUG "
        "adds tool arguments",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--report", action="store_true", help="build the report at the end")
        p.add_argument("--open", action="store_true", help="open the report in a browser")
        p.add_argument("--rounds", type=int, default=None, help="phase-1 round limit (default: the scenario's)")
        p.add_argument("--max-probes", type=int, default=None, help="phase-2 probe budget (default: the scenario's)")
        p.add_argument("--mc-samples", type=int, default=None, help="Monte Carlo boards per design")
        p.add_argument("--predict-samples", type=int, default=None, help="Monte Carlo samples per phase-2 prediction")

    replay = sub.add_parser("replay", help="run a scenario unattended")
    replay.add_argument("--scenario", default="beacon-demo-01")
    replay.add_argument("--list", action="store_true", help="list available scenarios and exit")
    replay.add_argument("--fault", default=None, help="fault id injected into the replay bench (default: the scenario's)")
    replay.add_argument(
        "--policy", action="append", metavar="KIND=RULE",
        help="override the scenario's replay policy (SPEC 15), e.g. unidentifiable=continue; repeatable",
    )
    run_options(replay)
    replay.set_defaults(func=cmd_replay)

    live_check = sub.add_parser("live-check", help="one phase-1 round on the configured backend")
    live_check.add_argument("--requirement", default="beacon_2khz")
    live_check.add_argument("--mc-samples", type=int, default=None)
    live_check.set_defaults(func=cmd_live_check)

    report = sub.add_parser("report", help="build the report for a run")
    report.add_argument("--run", required=False, default="")
    report.add_argument("--pdf", action="store_true")
    report.set_defaults(func=cmd_report)

    live = sub.add_parser("live", help="run a live scenario from the terminal (readings and decisions on stdin)")
    live.add_argument("--scenario", default="beacon-live-01")
    run_options(live)
    live.set_defaults(func=cmd_live)
    return parser


def log_level(flag: str | None) -> int:
    """``--log-level``, else the ``CC_LOG_LEVEL`` environment variable, else WARNING (the per-event INFO lines
    would drown the tables); an unknown ``CC_LOG_LEVEL`` falls back to WARNING with a warning."""
    import os

    name = (flag or os.environ.get("CC_LOG_LEVEL") or "WARNING").strip().upper()
    if name not in LOG_LEVELS:
        print(f"cli: unknown CC_LOG_LEVEL {name!r} (use one of {', '.join(LOG_LEVELS)}); using WARNING", file=sys.stderr)
        name = "WARNING"
    return getattr(logging, name)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=log_level(args.log_level), format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
