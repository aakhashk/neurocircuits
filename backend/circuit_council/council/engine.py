"""The run: intake -> design rounds -> verification -> fix rounds -> report. Deterministic control flow; the
agents only ever propose, evaluate and fix. Every state change is an event on the run log.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
from collections.abc import AsyncIterator, Coroutine, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from circuit_council.agents.base import CouncilAgent, EventSink
from circuit_council.agents.roster import INTAKE_ROLE, agent_ids, is_agent
from circuit_council.agents.tools import MeasurementStore, ToolSurface
from circuit_council.config import Settings, get_settings
from circuit_council.council import bargaining as b
from circuit_council.domain.brief import Answer, Brief
from circuit_council.domain.circuit import (
    SIM_CHECK_PREFIX,
    CircuitVersion,
    PlotRef,
    Verification,
    netlist_hash,
    sim_error_result,
)
from circuit_council.domain.council import Decision, Evaluation, Proposal, RoundResult, Statement
from circuit_council.domain.errors import DeckRefused, RateLimited, StepFailed
from circuit_council.domain.state import RunState, fold
from circuit_council.domain.steps import (
    ArgumentView,
    EvaluateContext,
    FixContext,
    IntakeContext,
    ProposalView,
    ProposeContext,
)
from circuit_council.domain.tools import StepBudget
from circuit_council.fabric import telemetry
from circuit_council.fabric.envelope import MODERATOR, MessageType
from circuit_council.fabric.session import CouncilFabric, FabricError
from circuit_council.llm.backends import AgentBackend, get_backend
from circuit_council.sim import checks
from circuit_council.sim import engine as sim_engine
from circuit_council.sim.autoschematic import draw_schematic
from circuit_council.sim.deck import parse_netlist
from circuit_council.sim.plots import bode_png, scope_png
from circuit_council.sim.schematic import render_schematic

log = logging.getLogger(__name__)
#: how many earlier fixes (with why they were not kept) a fix round shows the agents
MAX_PREVIOUS_FIXES = 12

_CURRENT_SINK: contextvars.ContextVar[EventSink | None] = contextvars.ContextVar("cc_sink", default=None)


def break_tie(cands: Sequence[str], products: dict[str, float], parts: dict[str, int]) -> tuple[str, str]:
    """Settle a near tie among ``cands`` (ordered as submitted): the highest Nash product wins; when the products
    are equal the design with fewer parts does; when those are equal too, the earlier submission. Returns the
    winner and a short reason."""
    best = max(float(products[p]) for p in cands)
    top = [p for p in cands if float(products[p]) == best]
    if len(top) == 1:
        return top[0], "the highest Nash product"
    fewest = min(parts[p] for p in top)
    lean = [p for p in top if parts[p] == fewest]
    if len(lean) == 1:
        return lean[0], f"the fewer parts ({fewest}) at an equal Nash product"
    return lean[0], "the earlier submission at an equal Nash product and part count"


def _sim_event(payload: dict[str, Any]) -> None:
    sink = _CURRENT_SINK.get()
    if sink is not None:
        sink.emit("SimRun", payload)


sim_engine.set_sim_listener(_sim_event)


def _cancel_soon(task: asyncio.Task[Any]) -> None:
    """Cancel ``task`` from any thread (the API's stop endpoint runs in a worker thread)."""
    loop = task.get_loop()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        task.cancel()
    elif not loop.is_closed():
        loop.call_soon_threadsafe(task.cancel)


class RunControl:
    """The stop switch of one run. ``stop()`` may be called from any thread: it sets the flag the engine checks
    between steps and cancels the agent steps in flight, so no further model call is paid for."""

    def __init__(self) -> None:
        self.stop_requested = False
        self._tasks: set[asyncio.Task[Any]] = set()
        self._lock = threading.Lock()

    def stop(self) -> None:
        with self._lock:
            self.stop_requested = True
            tasks = list(self._tasks)
        for t in tasks:
            _cancel_soon(t)

    def track(self, tasks: Sequence[asyncio.Task[Any]]) -> None:
        with self._lock:
            self._tasks.update(tasks)
            stopped = self.stop_requested
        if stopped:
            for t in tasks:
                _cancel_soon(t)

    def untrack(self, tasks: Sequence[asyncio.Task[Any]]) -> None:
        with self._lock:
            self._tasks.difference_update(tasks)


class RunEngine:
    def __init__(
        self,
        request: str,
        sink: EventSink,
        run_dir: Path,
        *,
        settings: Settings | None = None,
        backend: AgentBackend | None = None,
        agents: int | Sequence[str] | None = None,
        models: dict[str, str] | None = None,
        gate: Any = None,
        max_rounds: int | None = None,
        max_fix_rounds: int | None = None,
        budget: StepBudget | None = None,
        control: RunControl | None = None,
        build_report: bool = True,
        pdf: bool = True,
        fabric: CouncilFabric | None = None,
    ) -> None:
        from circuit_council.council.gates import AutoGate

        self.settings = settings or get_settings()
        self.request = request.strip()
        self.sink = sink
        self.run_dir = Path(run_dir)
        self.artifacts = self.run_dir / "artifacts"
        self.backend = backend or get_backend(settings=self.settings)
        ids = list(agents) if isinstance(agents, (list, tuple)) else agent_ids(int(agents or self.settings.agents))
        bad = [a for a in ids if not is_agent(a)]
        if bad:
            raise ValueError(f"agent ids must look like agent1, agent2 ...; got {bad}")
        if len(ids) < 2:
            raise ValueError("the council needs at least two agents")
        self.agent_ids = ids
        self.models = dict(models or {})
        self.gate = gate or AutoGate()
        self.max_rounds = max_rounds or self.settings.max_rounds
        self.max_fix_rounds = self.settings.max_fix_rounds if max_fix_rounds is None else max_fix_rounds
        self.budget = budget or StepBudget(max_tool_calls=self.settings.tool_calls_per_step, max_turns=self.settings.agent_sdk_max_turns)
        self.control = control or RunControl()
        if getattr(self.gate, "control", False) is None:
            self.gate.control = self.control  # a WaitingGate built without one: never ask after a stop
        self._stop_emitted = False
        self._rate_limit: RateLimited | None = None
        self._submitted = 0
        self._fixes_adopted = 0
        #: why the design rounds ended without a decision, when the generic reasons do not say it
        self._design_note: str | None = None
        #: every fix the council already tried (and why it was not kept), shown to the next fix round
        self._tried_fixes: list[ProposalView] = []
        self._tried_hashes: set[str] = set()
        self.build_report = build_report
        self.pdf = pdf
        self.store = MeasurementStore()
        self.brief: Brief | None = None
        self.versions: dict[str, CircuitVersion] = {}
        model = getattr(self.backend, "model_name", "") or self.settings.model
        self.agents = {p: CouncilAgent(p, self.backend, self._surface, self.budget, sink, model_name=self.models.get(p, model)) for p in ids}
        self.intake_agent = CouncilAgent(INTAKE_ROLE, self.backend, self._surface, self.budget, sink, model_name=model)
        #: how the agents' messages travel (built from the settings in ``run`` when not given); opened per run
        self.fabric = fabric
        self._fabric_open = False
        self._fabric_announced = False
        self._round_msg: str | None = None
        self.run_id = str(getattr(sink, "run_id", "") or self.run_dir.name)

    # -- helpers ---------------------------------------------------------------------------------------------

    def _surface(self) -> ToolSurface:
        return ToolSurface(self.brief, self.store, self.artifacts)

    def _say(self, phase: str, round_: int, agent: str, kind: str, text: str, refs: list[str] | None = None) -> None:
        st = Statement(phase=phase, round=round_, agent=agent, kind=kind, text=text.strip(), refs=refs or [])  # type: ignore[arg-type]
        self.sink.emit("Statement", {"statement": st.model_dump(mode="json")})

    def _error(self, where: str, message: str, fatal: bool = False) -> None:
        log.warning("%s: %s", where, message)
        self.sink.emit("Error", {"where": where, "message": message[:1000], "fatal": fatal})

    def _stopped(self) -> bool:
        if self.control.stop_requested:
            if not self._stop_emitted:
                self._stop_emitted = True
                self.sink.emit("RunStopped", {"reason": "stopped by the user"})
            return True
        return False

    def _note_rate_limits(self, outs: Sequence[Any]) -> None:
        """Record a usage limit reported by any step: a ``RateLimited`` event, and (when rejected) the run ends."""
        for out in outs:
            if not isinstance(out, RateLimited):
                continue
            if self._rate_limit is not None and out.status == "rejected":
                continue  # already recorded; one event per limit
            self.sink.emit("RateLimited", {
                "status": out.status, "reset_at": out.reset_at, "reason": out.reason,
                "rate_limit_type": out.rate_limit_type, "utilization": out.utilization,
            })  # fmt: skip
            if out.status == "rejected":
                self._rate_limit = out

    def _halted(self, outs: Sequence[Any] = ()) -> bool:
        """True when the run must not take another step: the person pressed Stop or a usage limit was hit."""
        self._note_rate_limits(outs)
        return self._stopped() or self._rate_limit is not None

    def _limit_text(self, capital: bool = False) -> str:
        rl = self._rate_limit
        when = f"; it resets at {rl.reset_at}" if rl is not None and rl.reset_at else ""
        return f"{'T' if capital else 't'}he model usage limit was reached{when}"

    async def _steps(self, coros: Sequence[Coroutine[Any, Any, Any]]) -> list[Any]:
        """Run agent steps concurrently; each result is the output or the exception. Stop cancels them."""
        tasks = [asyncio.ensure_future(c) for c in coros]
        self.control.track(tasks)
        try:
            return list(await asyncio.gather(*tasks, return_exceptions=True))
        finally:
            self.control.untrack(tasks)

    async def _version_from(self, persona: str, out: Any, round_: int, kind: str, parent_id: str | None = None) -> CircuitVersion | None:
        try:
            parsed = parse_netlist(out.netlist, title=out.label)
        except DeckRefused as exc:
            self._error(f"{persona} {kind}", str(exc))
            return None
        if parsed.errors:
            self._error(f"{persona} {kind}", "netlist problems: " + "; ".join(parsed.errors))
            return None
        v = CircuitVersion(
            round=round_, agent=persona, kind=kind, parent_id=parent_id, label=out.label[:60], approach=out.approach,
            rationale=out.rationale, netlist=out.netlist, schematic_code=out.schematic_code, parts=parsed.parts,
            nodes=parsed.nodes, warnings=parsed.warnings, netlist_hash=netlist_hash(out.netlist),
        )  # fmt: skip
        path = self.artifacts / "schematics" / f"{v.id}.svg"
        inputs = self.brief.nodes_with_role("input") if self.brief else []
        outputs = self.brief.nodes_with_role("output") if self.brief else []
        auto = await asyncio.to_thread(draw_schematic, parsed.parts, path, inputs, outputs)
        if auto.ok:
            v.schematic_svg = str(path)
            v.warnings.extend(f"schematic: {w}" for w in auto.warnings)
        elif out.schematic_code:
            # the automatic layout failed: the agent's own drawing, if it gave one, through the sandbox
            res = await asyncio.to_thread(render_schematic, out.schematic_code, path)
            if res.ok:
                v.schematic_svg = str(path)
            else:
                v.warnings.append(f"schematic not rendered: {auto.error}; {res.error}")
        else:
            v.warnings.append(f"schematic not rendered: {auto.error}")
        self.versions[v.id] = v
        self.sink.emit("VersionCreated", {"version": v.model_dump(mode="json")})
        return v

    async def _checks_on(self, version: CircuitVersion) -> list[Any]:
        assert self.brief is not None
        bundle = await checks.simulate(version.netlist, self.brief, version.id)
        results, ms = checks.run_checks(bundle, self.brief, version.id)
        remap = {}
        for m in ms:
            old = m.id
            self.store.add(m)
            remap[old] = m.id
        for r in results:
            if r.measurement_id:
                r.measurement_id = remap.get(r.measurement_id, r.measurement_id)
        results.extend(sim_error_result(kind, err) for kind, err in bundle.errors.items())
        return results

    def _emit_checks(self, results: dict[str, list[Any]]) -> None:
        for pid, rows in results.items():
            self.sink.emit("ProposalChecked", {"proposal_id": pid, "results": [r.model_dump(mode="json") for r in rows]})

    def _view(self, p: Proposal, v: CircuitVersion, results: list[Any], evaluations: list[Evaluation] | None = None, chosen: str | None = None, vetoed: dict[str, list[str]] | None = None) -> ProposalView:
        args = [
            ArgumentView(agent=e.agent, score=e.score, hard_fail=e.hard_fail, hard_fail_reason=e.hard_fail_reason, argument=e.argument, suggestion=e.suggestion)
            for e in (evaluations or []) if e.proposal_id == p.id
        ]
        return ProposalView(
            id=p.id, agent=p.agent, round=p.round, label=v.label, approach=v.approach, rationale=v.rationale, netlist=v.netlist,
            expected=p.expected, changes=p.changes, responding_to=p.responding_to, checks=results, arguments=args,
            chosen=(p.id == chosen), vetoed_by=[s.split(":", 1)[0] for s in (vetoed or {}).get(p.id, [])],
        )  # fmt: skip

    # -- the fabric ------------------------------------------------------------------------------------------

    async def _tracked(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Await ``coro`` as a task that Stop cancels (like the agent steps)."""
        task = asyncio.ensure_future(coro)
        self.control.track([task])
        try:
            return await task
        finally:
            self.control.untrack([task])

    async def _open_fabric(self) -> bool:
        """Open the run's fabric (in-process bus or AGNTCY SLIM), register the agents in the AGNTCY Directory when
        ``CC_DIRECTORY_ENDPOINT`` is set, start tracing, and announce it all with ``FabricOpened``. False when the
        fabric cannot be opened (a fatal error; no model is called), when anything after the open fails (a fatal
        error; the fabric is closed again), or when the person pressed Stop meanwhile."""
        s = self.settings
        if self.fabric is None:
            self.fabric = CouncilFabric(s.fabric, settings=s)
        fabric = self.fabric
        try:
            info = await self._tracked(fabric.open(self.run_id, self.agent_ids, log_path=fabric.log_path or self.run_dir / "fabric.jsonl"))
        except FabricError as exc:
            self._error("fabric", str(exc), fatal=True)
            return False
        except asyncio.CancelledError:
            if not self.control.stop_requested:
                raise
            with contextlib.suppress(Exception):
                await asyncio.wait_for(fabric.close(), 30.0)
            self._stopped()
            return False
        self._fabric_open = True
        try:
            directory: list[dict[str, str]] | None = None
            if s.directory_endpoint:
                try:
                    directory = await self._tracked(fabric.register_directory({a: self.agents[a].model_name for a in self.agent_ids}))
                except asyncio.CancelledError:
                    if not self.control.stop_requested:
                        raise
                except Exception as exc:  # noqa: BLE001 - the Directory is optional: the run goes on without it
                    self._error("fabric", f"AGNTCY Directory at {s.directory_endpoint}: agents not registered ({type(exc).__name__}: {str(exc)[:300]})")
            if self._stopped():
                await self._close_fabric(announced=False)
                return False
            obs = telemetry.init_observability(s.observability, otlp_endpoint=s.otlp_endpoint, trace_path=self.run_dir / "traces.jsonl", run_id=self.run_id)
            self.sink.emit("FabricOpened", {**info, "directory": directory, "observability": obs})
            self._fabric_announced = True
            await self._send(MODERATOR, "control", {"event": "session_open", "roster": self.agent_ids, "channel": info.get("channel"), "public_keys": info.get("public_keys", {})}, "session", 0)
        except Exception as exc:  # noqa: BLE001 - never leave a SLIM session open or a run without an ending
            log.exception("fabric setup failed")
            self._error("fabric", f"setting up the fabric failed: {type(exc).__name__}: {exc}", fatal=True)
            await self._close_fabric(announced=self._fabric_announced)
            return False
        return True

    async def _close_fabric(self, announced: bool = True) -> None:
        """Say goodbye on the fabric, record its stats (``FabricClosed``, only after a ``FabricOpened``) and close
        every transport. Never raises and never waits long, so Stop stays prompt."""
        fabric = self.fabric
        if fabric is None or not self._fabric_open:
            return
        if announced:
            try:
                await self._send(MODERATOR, "control", {"event": "session_close", "status": self.state().status}, "session", 0)
                await asyncio.wait_for(fabric.drain_all(settle_s=0.5 if fabric.mode == "slim" else 0.0), 5.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("fabric: drain on close failed: %s", exc)
            self.sink.emit("FabricClosed", {"stats": fabric.stats()})
        try:
            await asyncio.wait_for(fabric.close(), 30.0)
        except Exception as exc:  # noqa: BLE001
            log.warning("fabric: close failed: %s", exc)
        self._fabric_open = False
        await asyncio.to_thread(telemetry.flush)
        telemetry.release_run(self.run_id)

    async def _send(self, sender: str, type_: MessageType, payload: dict[str, Any], phase: str = "", round_: int = 0, causation_id: str | None = None) -> str | None:
        """Publish one envelope as ``sender`` (the engine drives the transport on the agents' behalf). A failed
        publish is a non-fatal problem; returns the message id."""
        if self.fabric is None or not self._fabric_open:
            return None
        try:
            env = await self.fabric.publish(sender, type_, payload, phase=phase, round=round_, causation_id=causation_id)
        except Exception as exc:  # noqa: BLE001
            self._error("fabric", f"{sender} could not publish its {type_} message: {type(exc).__name__}: {exc}")
            return None
        return env.message_id

    @contextlib.asynccontextmanager
    async def _round(self, phase: str, rnd: int) -> AsyncIterator[None]:
        """One design or fix round on the fabric: the moderator opens and closes it (on every exit path)."""
        self._round_msg = await self._send(MODERATOR, "control", {"event": "round_open", "phase": phase, "round": rnd}, phase, rnd)
        try:
            with telemetry.span("council.phase", phase=phase, round=rnd, run_id=self.run_id):
                yield
        finally:
            await self._send(MODERATOR, "control", {"event": "round_close", "phase": phase, "round": rnd}, phase, rnd, causation_id=self._round_msg)

    def _proposal_payload(self, p: Proposal, v: CircuitVersion) -> dict[str, Any]:
        return {
            "proposal_id": p.id, "version_id": v.id, "netlist_hash": v.netlist_hash, "label": v.label,
            "approach": v.approach, "rationale": v.rationale, "expected": p.expected, "changes": p.changes,
            "responding_to": p.responding_to, "round": p.round, "netlist": v.netlist,
        }  # fmt: skip

    async def _publish_checks(self, phase: str, rnd: int, proposals: dict[str, Proposal], results: dict[str, list[Any]]) -> None:
        body = {pid: {"version_id": proposals[pid].version_id, "results": [r.model_dump(mode="json") for r in rows]} for pid, rows in results.items()}
        await self._send(MODERATOR, "checks", {"proposals": body}, phase, rnd, causation_id=self._round_msg)

    async def _publish_evaluations(self, phase: str, rnd: int, evaluations: list[Evaluation]) -> None:
        by_agent: dict[str, list[dict[str, Any]]] = {}
        for e in evaluations:
            by_agent.setdefault(e.agent, []).append({
                "proposal_id": e.proposal_id, "score": e.score, "hard_fail": e.hard_fail, "hard_fail_reason": e.hard_fail_reason,
                "evidence": [m.id for m in e.evidence], "argument": e.argument, "suggestion": e.suggestion,
            })  # fmt: skip
        for agent, verdicts in by_agent.items():
            await self._send(agent, "evaluation", {"verdicts": verdicts}, phase, rnd, causation_id=self._round_msg)

    def _view_from_envelope(self, agent: str, env: Any, proposals: dict[str, Proposal], results: dict[str, list[Any]]) -> ProposalView | None:
        """The proposal as ``agent`` received it on the wire, joined with the engine's own check results. An
        envelope that does not match what the engine recorded (sender, netlist hash) is not used."""
        pl = env.payload
        pid = pl.get("proposal_id")
        p = proposals.get(pid) if isinstance(pid, str) else None
        if p is None or p.agent != env.sender:
            self._error("fabric", f"{agent} got a proposal envelope from {env.sender} for an unknown proposal {pid}; ignored")
            return None
        try:
            netlist = str(pl["netlist"])
            if netlist_hash(netlist) != pl.get("netlist_hash") or pl.get("netlist_hash") != self.versions[p.version_id].netlist_hash:
                self._error("fabric", f"{agent}: the netlist of {pid} from {env.sender} does not match its hash; ignored")
                return None
            return ProposalView(
                id=p.id, agent=env.sender, round=int(pl.get("round", p.round)), label=str(pl["label"]), approach=str(pl["approach"]),
                rationale=str(pl.get("rationale") or ""), netlist=netlist, expected=list(pl.get("expected") or []),
                changes=pl.get("changes"), responding_to=list(pl.get("responding_to") or []), checks=results[p.id],
            )  # fmt: skip
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            self._error("fabric", f"{agent}: malformed proposal envelope {env.message_id} ({type(exc).__name__}); ignored")
            return None

    async def _evaluate_contexts(self, phase: str, rnd: int, proposals: dict[str, Proposal], results: dict[str, list[Any]], failing_before: list[Any] | None = None) -> dict[str, EvaluateContext | None]:
        """Each agent's evaluate context, built from the proposals that agent actually received on the fabric
        (plus its own, which a group session does not echo back). A proposal that did not arrive in time is left
        out with a non-fatal problem; an agent left with nothing to evaluate gets None (it abstains)."""
        assert self.brief is not None
        kind: MessageType = "proposal" if phase == "design" else "fix"
        own = {p.agent: p.id for p in proposals.values()}
        senders = [p.agent for p in proposals.values()]
        if self.fabric is None or not self._fabric_open:
            views = [self._view(p, self.versions[p.version_id], results[pid]) for pid, p in proposals.items()]
            return {a: EvaluateContext(brief=self.brief, round=rnd, phase=phase, proposals=views, own_proposal_id=own.get(a), failing_before=failing_before or []) for a in self.agent_ids}  # type: ignore[arg-type]
        fabric = self.fabric
        received = await self._steps([fabric.inbox(a, kind, phase=phase, round=rnd, expected_senders=senders) for a in self.agent_ids])
        ectx: dict[str, EvaluateContext | None] = {a: None for a in self.agent_ids}
        if self.control.stop_requested:
            return ectx
        for agent, envs in zip(self.agent_ids, received, strict=True):
            if isinstance(envs, BaseException):
                self._error("fabric", f"{agent}: reading its inbox failed ({type(envs).__name__}: {envs})")
                envs = []
            got: dict[str, ProposalView] = {}
            for env in envs:
                view = self._view_from_envelope(agent, env, proposals, results)
                if view is not None:
                    got[view.id] = view
            views: list[ProposalView] = []
            for pid, p in proposals.items():
                if p.agent == agent:
                    views.append(self._view(p, self.versions[p.version_id], results[pid]))
                elif pid in got:
                    views.append(got[pid])
                else:
                    self._error("fabric", f"{agent} did not receive {pid}; evaluating without it")
            if views:
                ectx[agent] = EvaluateContext(brief=self.brief, round=rnd, phase=phase, proposals=views, own_proposal_id=own.get(agent), failing_before=failing_before or [])  # type: ignore[arg-type]
        return ectx

    async def _evaluations(self, ectx: dict[str, EvaluateContext | None]) -> list[Any]:
        """Run the evaluate steps of the agents that have something to evaluate; the others abstain."""
        live = [a for a in self.agent_ids if ectx.get(a) is not None]
        outs = dict(zip(live, await self._steps([self.agents[a].evaluate(ectx[a]) for a in live]), strict=True))  # type: ignore[arg-type]
        return [outs.get(a, StepFailed("received no proposals to evaluate on the fabric")) for a in self.agent_ids]

    # -- the run ---------------------------------------------------------------------------------------------

    async def run(self) -> RunState:
        token = _CURRENT_SINK.set(self.sink)
        trace_token = telemetry.bind_run(self.run_id)  # every span of this run (and its tasks) carries its run id
        acquire, release = getattr(self.sink, "acquire", None), getattr(self.sink, "release", None)
        if callable(acquire):
            acquire()  # marks the run live for other processes (``RunManager.is_live``)
        try:
            # the fabric opens before any model call: with CC_FABRIC=slim an unreachable node ends the run here
            if not await self._open_fabric():
                return self.state()
            try:
                with telemetry.observe_session(), telemetry.span("council.run", run_id=self.run_id, agents=len(self.agent_ids), fabric=self.fabric.mode if self.fabric else None):
                    await self._run()
            except Exception as exc:  # noqa: BLE001 - the run ends with a fatal error event, never a traceback for the user
                log.exception("run failed")
                self._error("run", f"{type(exc).__name__}: {exc}", fatal=True)
            finally:
                await self._close_fabric()
            # every ending (resolved, unresolved, failed) gets its report and transcript; a stopped run does not
            if self.build_report and not self.control.stop_requested:
                try:
                    await self._report()
                except Exception as exc:  # noqa: BLE001
                    log.exception("report failed")
                    self._error("report", f"{type(exc).__name__}: {exc}")
        finally:
            _CURRENT_SINK.reset(token)
            telemetry.unbind_run(trace_token)
            if callable(release):
                release()
        return self.state()

    def state(self) -> RunState:
        read = getattr(self.sink, "read", None)
        run_id = getattr(self.sink, "run_id", self.run_dir.name)
        return fold(run_id, read() if callable(read) else [])

    async def _run(self) -> None:
        self.sink.emit("PhaseStarted", {"phase": "brief", "round": 0})
        brief = await self._intake()
        if self._stopped():
            return
        if self._rate_limit is not None:
            self.sink.emit("Unresolved", {"version_id": None, "summary": f"{self._limit_text(capital=True)}; the run stopped while writing the brief."})
            return
        if brief is None:
            return
        if not brief.feasible:
            self._say("brief", 0, "system", "system", f"This request cannot be simulated with the part library: {brief.infeasible_reason or 'out of scope'}")
            self.sink.emit("Unresolved", {"version_id": None, "summary": f"Not feasible: {brief.infeasible_reason or 'the request needs parts the simulator does not have'}"})
            return
        decision = await self._design()
        if self._stopped():
            return
        if decision is None:
            if self._rate_limit is not None:
                summary = f"{self._limit_text(capital=True)}; the run stopped during the design rounds."
            elif self._design_note:
                summary = self._design_note
            elif self._submitted == 0:
                summary = "No agent submitted a usable proposal in any round (see the problems list), so there was nothing to decide."
            else:
                summary = "Every proposal was vetoed in every round: the council could not agree on a design that passes the hard checks."
            self.sink.emit("Unresolved", {"version_id": None, "summary": summary})
            return
        version = self.versions[decision.version_id]
        self.sink.emit("PhaseStarted", {"phase": "verify", "round": 0})
        with telemetry.span("council.phase", phase="verify", round=0, run_id=self.run_id):
            ver = await self._verify(version, "design", decision.round)
        fix_round = 0
        # any failing check (soft ones too) or a failed analysis starts a fix round; a fix is only adopted when it
        # verifies no worse, so ``version`` is always the best design so far
        while not ver.all_passed and fix_round < self.max_fix_rounds and not self._halted():
            fix_round += 1
            version, ver, progress = await self._fix_round(fix_round, version, ver)
            if not progress:
                break  # nobody offered a circuit that was not already tried: another round would repeat this one
        if self._stopped():
            return
        self._finish(version, ver)

    # -- intake ----------------------------------------------------------------------------------------------

    async def _intake_step(self, ctx: IntakeContext) -> Brief | BaseException:
        """One intake call, tracked like every agent step so Stop cancels it (the result or the exception)."""
        (out,) = await self._steps([self.intake_agent.intake(ctx)])
        if isinstance(out, BaseException) and not isinstance(out, (StepFailed, asyncio.CancelledError)):
            raise out
        return out

    async def _intake(self) -> Brief | None:
        ctx = IntakeContext(request=self.request)
        brief = await self._intake_step(ctx)
        if self.control.stop_requested or isinstance(brief, asyncio.CancelledError):
            return None
        if isinstance(brief, StepFailed):
            self._note_rate_limits([brief])
            if self._rate_limit is None:
                self._error("intake", f"could not turn the request into a brief: {brief.reason}", fatal=True)
            return None
        assert isinstance(brief, Brief)
        brief = Brief.model_validate({**brief.model_dump(), "request": self.request})
        self.sink.emit("BriefDrafted", {"brief": brief.model_dump(mode="json")})
        self._say("brief", 0, "intake", "system", f"Brief drafted: {len(brief.checks)} checks ({len(brief.hard_checks)} hard), {len(brief.analyses)} analyses, {len(brief.questions)} questions.")
        answers: list[Answer] = []
        if brief.questions:
            for q in brief.questions:
                self._say("brief", 0, "intake", "question", f"{q.text} (default: {q.default})", refs=[q.id])
            decision = await self.gate.ask("answer_questions", {"questions": [q.model_dump(mode="json") for q in brief.questions]})
            answers = self._answers_from(decision, brief)
            defaults = {q.id: q.default for q in brief.questions}
            changed = [a for a in answers if a.text.strip() and a.text.strip() != defaults.get(a.question_id, "").strip()]
            for a in answers:
                self._say("brief", 0, "user" if not decision.get("auto") else "system", "answer", a.text or defaults.get(a.question_id, ""), refs=[a.question_id])
            if changed and not self._stopped():
                revised = await self._intake_step(IntakeContext(request=self.request, answers=answers, draft=brief))
                if self.control.stop_requested or isinstance(revised, asyncio.CancelledError):
                    return None
                if isinstance(revised, StepFailed):
                    self._note_rate_limits([revised])
                    self._error("intake", f"could not apply the answers, keeping the draft: {revised.reason}")
                else:
                    brief = Brief.model_validate({**revised.model_dump(), "request": self.request, "questions": []})
        brief = brief.model_copy(update={"questions": []})
        self.brief = brief
        self.sink.emit("BriefConfirmed", {"brief": brief.model_dump(mode="json"), "answers": [a.model_dump() for a in answers]})
        return brief

    def _answers_from(self, decision: dict[str, Any], brief: Brief) -> list[Answer]:
        """The well-formed answers to this brief's questions; anything else is skipped (defaults stay)."""
        raw = decision.get("answers") if isinstance(decision, dict) else None
        known = {q.id for q in brief.questions}
        answers: list[Answer] = []
        skipped = 0
        for item in raw if isinstance(raw, list) else []:
            try:
                a = Answer.model_validate(item)
            except ValidationError:
                skipped += 1
                continue
            if a.question_id in known and a.question_id not in {x.question_id for x in answers}:
                answers.append(a)
            else:
                skipped += 1
        if skipped or (raw is not None and not isinstance(raw, list)):
            self._error("intake", f"ignored {skipped or 'the'} malformed answer(s); those questions keep their defaults")
        return answers

    # -- design rounds --------------------------------------------------------------------------------------

    async def _design(self) -> Decision | None:
        assert self.brief is not None
        brief = self.brief
        previous: list[ProposalView] = []
        own_prev: dict[str, str] = {}
        vetoes: list[str] = []
        chosen_pid: str | None = None
        #: each round's choice, oldest first, and the last round in which each netlist (by hash) was vetoed
        winners: list[tuple[RoundResult, dict[str, Proposal]]] = []
        vetoed_in: dict[str, int] = {}
        last_hash: str | None = None
        for rnd in range(1, self.max_rounds + 1):
            if self._halted():
                break
            self.sink.emit("PhaseStarted", {"phase": "design", "round": rnd})
            async with self._round("design", rnd):
                ctxs = {
                    p: ProposeContext(brief=brief, round=rnd, previous=previous, own_previous_id=own_prev.get(p), last_chosen_id=chosen_pid, vetoes=vetoes)
                    for p in self.agent_ids
                }
                outs = await self._steps([self.agents[p].propose(ctxs[p]) for p in self.agent_ids])
                halted = self._halted(outs)
                if self._stopped():
                    return None
                # on a usage limit the proposals that did finish are kept (they are paid for); the rounds then end and
                # the latest choice of an earlier round is verified and reported
                proposals = await self._record_proposals(rnd, outs)
                if halted:
                    break
                if not proposals:
                    self._say("design", rnd, "system", "system", "No proposal survived this round.")
                    continue
                results = dict(zip(proposals, await asyncio.gather(*(self._checks_on(self.versions[p.version_id]) for p in proposals.values())), strict=True))
                self._emit_checks(results)
                await self._publish_checks("design", rnd, proposals, results)
                if self._stopped():
                    return None
                own = {p.agent: p.id for p in proposals.values()}
                ectx = await self._evaluate_contexts("design", rnd, proposals, results)
                if self._stopped():
                    return None
                eouts = await self._evaluations(ectx)
                halted = self._halted(eouts)
                if self._stopped():
                    return None
                evaluations = self._collect_evaluations("design", rnd, eouts, proposals)
                await self._publish_evaluations("design", rnd, evaluations)
                same = {pid: self.versions[p.version_id].netlist_hash for pid, p in proposals.items()}
                if halted:
                    # no decision on a half-evaluated round, but its vetoes still count against an earlier choice
                    for pid in b.veto(evaluations, list(proposals)).reasons:
                        vetoed_in[same[pid]] = rnd
                    break
                # the status quo is the previous round's choice, found among this round's proposals by its netlist
                result = await self._decide("design", rnd, evaluations, list(proposals), last_hash, same, proposals)
                if self._stopped():
                    return None
                for pid in result.vetoed:
                    vetoed_in[same[pid]] = rnd
                if result.chosen_id:
                    winners.append((result, proposals))
                chosen_pid = result.chosen_id
                vetoes = [r for rs in result.vetoed.values() for r in rs]
                previous = [self._view(p, self.versions[p.version_id], results[pid], evaluations, result.chosen_id, result.vetoed) for pid, p in proposals.items()]
                own_prev = own
                this_hash = same.get(result.chosen_id) if result.chosen_id else None
                # consensus needs at least two proposals that are all the same circuit (a lone proposal is not one)
                if result.chosen_id and len(proposals) >= 2 and len(set(same.values())) == 1:
                    if len(own) == len(self.agent_ids):
                        text = "Every agent now backs the same circuit; the negotiation ends."
                    else:
                        text = f"All {len(own)} agents that proposed this round put forward the same circuit; the negotiation ends."
                    self._say("design", rnd, "system", "system", text)
                    break
                if result.chosen_id and last_hash is not None and this_hash == last_hash:
                    self._say("design", rnd, "system", "system", "The same design won twice in a row; the negotiation ends.")
                    break
                last_hash = this_hash
        if self._stopped():
            return None
        decision = self._final_decision(winners, vetoed_in)
        if decision is not None:
            await self._send(MODERATOR, "decision", {"final": True, "proposal_id": decision.proposal_id, "version_id": decision.version_id, "rule": decision.rule, "round": decision.round}, "design", decision.round)
        return decision

    async def _record_proposals(self, rnd: int, outs: Sequence[Any]) -> dict[str, Proposal]:
        """This round's answers as proposals; a failed step or an unusable netlist is reported and skipped."""
        proposals: dict[str, Proposal] = {}
        for persona, out in zip(self.agent_ids, outs, strict=True):
            if isinstance(out, BaseException):
                self._error(f"{persona} propose", getattr(out, "reason", str(out)))
                self._say("design", rnd, persona, "system", f"{persona} did not submit a proposal this round ({getattr(out, 'reason', out)}).")
                continue
            v = await self._version_from(persona, out, rnd, "proposal")
            if v is None:
                continue
            p = Proposal(round=rnd, agent=persona, version_id=v.id, summary=out.approach, expected=out.expected, responding_to=out.responding_to, changes=out.changes)
            proposals[p.id] = p
            self._submitted += 1
            self.sink.emit("ProposalSubmitted", {"proposal": p.model_dump(mode="json")})
            await self._send(persona, "proposal", self._proposal_payload(p, v), "design", rnd, causation_id=self._round_msg)
            text = f"{v.label}: {v.approach} {v.rationale}"
            if out.changes:
                text += f" Changes: {out.changes}"
            self._say("design", rnd, persona, "proposal", text, refs=[p.id, v.id])
        return proposals

    def _final_decision(self, winners: list[tuple[RoundResult, dict[str, Proposal]]], vetoed_in: dict[str, int]) -> Decision | None:
        """The latest round's choice that no later round vetoed (a veto the brief's checks do not cover, such as a
        part outside its ratings, still stands). None when every choice was vetoed afterwards."""
        dropped: list[str] = []
        for result, proposals in reversed(winners):
            p = proposals[result.chosen_id]  # type: ignore[index]
            v = self.versions[p.version_id]
            later = vetoed_in.get(v.netlist_hash, 0)
            if later > result.round:
                dropped.append(f"{v.label} (chosen in round {result.round}, vetoed in round {later})")
                self._say("design", later, "system", "system", f"{v.label}, the choice of round {result.round}, was vetoed in round {later}, so it is not adopted.", refs=[p.id, v.id])
                continue
            why = v.rationale + (f" Not adopted because a later round vetoed them: {'; '.join(dropped)}." if dropped else "")
            decision = Decision(phase="design", round=result.round, proposal_id=p.id, version_id=v.id, rule=result.rule, dissents=result.dissents, why=why)
            self.sink.emit("DesignDecided", {"decision": decision.model_dump(mode="json")})
            self._say("design", result.round, "system", "decision", f"Decision: {v.label} by {p.agent} (rule: {result.rule}). {v.approach}", refs=[p.id, v.id])
            return decision
        if dropped:
            self._design_note = f"Every design the council chose was vetoed in a later round: {'; '.join(dropped)}. No design is adopted."
        return None

    def _collect_evaluations(self, phase: str, rnd: int, eouts: list[Any], proposals: dict[str, Proposal]) -> list[Evaluation]:
        evaluations: list[Evaluation] = []
        for persona, out in zip(self.agent_ids, eouts, strict=True):
            if isinstance(out, BaseException):
                self._error(f"{persona} evaluate", getattr(out, "reason", str(out)))
                self._say(phase, rnd, persona, "system", f"{persona} abstained from evaluating ({getattr(out, 'reason', out)}).")
                continue
            for verdict in out.verdicts:
                if verdict.proposal_id not in proposals:
                    continue
                evidence = self.store.resolve(verdict.evidence_measurement_ids)
                if not evidence:
                    continue
                e = Evaluation(
                    phase=phase, round=rnd, agent=persona, proposal_id=verdict.proposal_id, score=verdict.score,
                    hard_fail=verdict.hard_fail, hard_fail_reason=verdict.hard_fail_reason, evidence=evidence,
                    argument=verdict.argument, suggestion=verdict.suggestion,
                )  # type: ignore[arg-type]
                evaluations.append(e)
                self.sink.emit("EvaluationSubmitted", {"evaluation": e.model_dump(mode="json")})
                target = proposals[verdict.proposal_id]
                label = self.versions[target.version_id].label
                text = f"On {label} ({target.agent}): {verdict.argument} Score {verdict.score:.2f}."
                if verdict.hard_fail:
                    text += f" Veto: {verdict.hard_fail_reason or 'hard constraint violated'}."
                if verdict.suggestion:
                    text += f" Suggestion: {verdict.suggestion}"
                self._say(phase, rnd, persona, "veto" if verdict.hard_fail else "evaluation", text, refs=[verdict.proposal_id])
        return evaluations

    async def _decide(self, phase: str, rnd: int, evaluations: list[Evaluation], pids: list[str], status_quo_hash: str | None, same: dict[str, str], proposals: dict[str, Proposal]) -> RoundResult:
        """The round's decision (:meth:`_decide_rules`), traced and published: the moderator's ``decision`` (design)
        or ``fix_decision`` (fix) message, then each dissenting agent's ``dissent`` under its own identity."""
        with telemetry.span("council.decision", phase=phase, round=rnd, proposals=len(pids)) as sp:
            result = await self._decide_rules(phase, rnd, evaluations, pids, status_quo_hash, same, proposals)
            if sp is not None:
                sp.set_attribute("rule", result.rule or "none")
                sp.set_attribute("chosen_id", result.chosen_id or "")
        body = {
            "final": False, "chosen_id": result.chosen_id, "rule": result.rule, "vetoed": result.vetoed,
            "pareto_ids": result.pareto_ids, "nash_products": result.nash_products, "note": result.note,
        }  # fmt: skip
        mid = await self._send(MODERATOR, "decision" if phase == "design" else "fix_decision", body, phase, rnd, causation_id=self._round_msg)
        for d_ in result.dissents:
            await self._send(d_.agent, "dissent", d_.model_dump(mode="json"), phase, rnd, causation_id=mid)
        return result

    async def _decide_rules(self, phase: str, rnd: int, evaluations: list[Evaluation], pids: list[str], status_quo_hash: str | None, same: dict[str, str], proposals: dict[str, Proposal]) -> RoundResult:
        """Veto, Pareto, unique weak dominance, then the Nash product against the status quo: the proposal of this
        round whose netlist is the previous round's choice (``status_quo_hash``), when one was put forward again."""
        v = b.veto(evaluations, pids)
        result = RoundResult(phase=phase, round=rnd, proposal_ids=pids, vetoed=v.reasons)  # type: ignore[arg-type]
        if not v.survivors:
            result.note = "every proposal was vetoed"
            self.sink.emit("RoundResolved", {"result": result.model_dump(mode="json")})
            self._say(phase, rnd, "system", "system", "Every proposal was vetoed this round: " + "; ".join(f"{self.versions[proposals[pid].version_id].label}: {', '.join(rs)}" for pid, rs in v.reasons.items()))
            return result
        S = b.score_matrix(evaluations, v.survivors)
        pareto = b.pareto_front(S, v.survivors) or list(v.survivors)
        result.pareto_ids = pareto
        dom = b.unique_weak_dominant(S, pareto, v.survivors, same)
        if dom is not None:
            result.chosen_id, result.rule = dom, "dominant"
        else:
            sq = next((pid for pid in v.survivors if status_quo_hash is not None and same.get(pid) == status_quo_hash), None)
            d = b.disagreement_point(S, sq)
            chosen, products = b.nash_choice(S, pareto, d, {})
            result.nash_products = {k: round(float(x), 6) for k, x in products.items()}
            cands = b.first_per_design(pareto, same)
            if len(cands) > 1 and b.tie_within({p: products[p] for p in cands}):
                # too close to call: the council settles it itself (the person is never asked how to build the circuit)
                parts = {p: len(self.versions[proposals[p].version_id].parts) for p in cands}
                result.chosen_id, how = break_tie(cands, products, parts)
                result.rule, result.note = "nash", f"tie broken by {how}"
                labels = ", ".join(f"{self.versions[proposals[p].version_id].label} ({result.nash_products[p]:.3f})" for p in cands)
                self._say(phase, rnd, "system", "system", f"The top designs are too close to call ({labels}); {self.versions[proposals[result.chosen_id].version_id].label} is taken, tie broken by {how}.", refs=[result.chosen_id])
            else:
                result.chosen_id, result.rule = chosen, "nash"
        S_all = b.score_matrix(evaluations, v.survivors)
        result.dissents = b.dissents(S_all, result.chosen_id, evaluations)  # type: ignore[arg-type]
        self.sink.emit("RoundResolved", {"result": result.model_dump(mode="json")})
        chosen_label = self.versions[proposals[result.chosen_id].version_id].label  # type: ignore[index]
        self._say(phase, rnd, "system", "decision", f"Round {rnd}: {chosen_label} by {proposals[result.chosen_id].agent} leads (rule: {result.rule}).", refs=[result.chosen_id])  # type: ignore[index]
        for d_ in result.dissents:
            self.sink.emit("DissentRecorded", {"dissent": d_.model_dump(mode="json")})
            pref = self.versions[proposals[d_.preferred_id].version_id].label if d_.preferred_id in proposals else d_.preferred_id
            self._say(phase, rnd, d_.agent, "dissent", f"I would have picked {pref} (by {d_.margin:.2f} on my score): {d_.statement}", refs=[d_.preferred_id, d_.chosen_id])
        return result

    # -- verification ---------------------------------------------------------------------------------------

    async def _verify(self, version: CircuitVersion, phase: str, round_: int) -> Verification:
        assert self.brief is not None
        brief = self.brief
        bundle = await checks.simulate(version.netlist, brief, version.id)
        results, ms = checks.run_checks(bundle, brief, version.id)
        mids: list[str] = []
        remap: dict[str, str] = {}
        for m in ms:
            old = m.id
            self.store.add(m)
            remap[old] = m.id
            mids.append(m.id)
        for r in results:
            if r.measurement_id:
                r.measurement_id = remap.get(r.measurement_id, r.measurement_id)
        plots: list[PlotRef] = []
        tag = f"{version.id}_{phase}{round_}"
        probe = [n for n in brief.nodes_with_role("input", "output") if n in version.nodes] or version.nodes[:3]
        if "tran" in bundle.outputs:
            out = bundle.outputs["tran"]
            nodes = [n for n in probe if out.trace(n) is not None][:4]
            if nodes:
                path = self.artifacts / "plots" / f"{tag}_scope.png"
                await asyncio.to_thread(scope_png, out, nodes, path, f"{version.label}: transient", brief.analysis("tran").window_start())
                plots.append(PlotRef(kind="scope", title=f"{version.label}: oscilloscope view", path=str(path), nodes=nodes))
        if "ac" in bundle.outputs:
            out = bundle.outputs["ac"]
            spec = brief.analysis("ac")
            nodes = [n for n in brief.nodes_with_role("output") if out.trace(n) is not None] or [n for n in probe if out.trace(n) is not None][:2]
            if nodes:
                path = self.artifacts / "plots" / f"{tag}_bode.png"
                await asyncio.to_thread(bode_png, out, nodes, path, f"{version.label}: frequency response", spec.input_node)
                plots.append(PlotRef(kind="bode", title=f"{version.label}: frequency response", path=str(path), nodes=nodes))
        op: dict[str, float] = {}
        if "op" in bundle.outputs:
            o = bundle.outputs["op"]
            for n in o.top_level_nodes[:16]:
                val = o.traces.get(n)
                if val is not None and val.size:
                    op[n] = float(val.ravel()[0].real)
            for k in o.source_currents[:8]:
                val = checks.delivered_current(bundle, k[2:-1], float(o.traces[k].ravel()[0].real))
                op[k] = val
        results = [*results, *(sim_error_result(kind, err) for kind, err in bundle.errors.items())]
        ver = Verification(version_id=version.id, phase=phase, round=round_, results=results, plots=plots, sim_errors=[f"{k}: {v}" for k, v in bundle.errors.items()], op_point=op, measurement_ids=mids)  # type: ignore[arg-type]
        self.sink.emit("VerificationDone", {"verification": ver.model_dump(mode="json")})
        await self._send(MODERATOR, "verification", {
            "version_id": version.id, "phase": phase, "round": round_, "hard_passed": ver.hard_passed, "all_passed": ver.all_passed,
            "summary": ver.summary(), "results": [r.model_dump(mode="json") for r in ver.results], "measurement_ids": mids,
        }, "verify" if phase == "design" else "fix", round_)  # fmt: skip
        self._say("verify" if phase == "design" else "fix", round_, "system", "system", f"Verification of {version.label}: {ver.summary()}." + ("" if not ver.failing else " Failing: " + "; ".join(r.text() for r in ver.failing)), refs=[version.id])
        return ver

    # -- fix rounds -----------------------------------------------------------------------------------------

    async def _fix_round(self, fr: int, version: CircuitVersion, ver: Verification) -> tuple[CircuitVersion, Verification, bool]:
        """One fix round on ``version``. Returns the version to keep, its verification, and whether the round
        brought any circuit not tried before (False: another round would only repeat this one).

        A fix that is the current netlist, or one already tried, is skipped. A fix is adopted only when it verifies
        no worse than ``version`` (by :meth:`Verification.rank`): a fix never makes things worse. Every fix that is
        not kept goes into ``previous_fixes`` of the next round with the reason, so it is not proposed again."""
        self.sink.emit("PhaseStarted", {"phase": "fix", "round": fr})
        self.sink.emit("FixRoundStarted", {"round": fr, "version_id": version.id, "failing": [r.model_dump(mode="json") for r in ver.failing]})
        async with self._round("fix", fr):
            return await self._fix_round_body(fr, version, ver)

    async def _fix_round_body(self, fr: int, version: CircuitVersion, ver: Verification) -> tuple[CircuitVersion, Verification, bool]:
        assert self.brief is not None
        brief = self.brief
        view = ProposalView(id=version.id, agent=version.agent, round=version.round, label=version.label, approach=version.approach, rationale=version.rationale, netlist=version.netlist, checks=ver.results)
        ctx = FixContext(brief=brief, round=fr, version=view, failing=ver.failing, verification_summary=ver.summary(), previous_fixes=self._tried_fixes[-MAX_PREVIOUS_FIXES:])
        outs = await self._steps([self.agents[p].fix(ctx) for p in self.agent_ids])
        if self._halted(outs):
            return version, ver, True
        proposals: dict[str, Proposal] = {}
        for persona, out in zip(self.agent_ids, outs, strict=True):
            if isinstance(out, BaseException):
                self._error(f"{persona} fix", getattr(out, "reason", str(out)))
                self._say("fix", fr, persona, "system", f"{persona} did not propose a fix ({getattr(out, 'reason', out)}).")
                continue
            h = netlist_hash(out.netlist)
            if h == version.netlist_hash or h in self._tried_hashes:
                what = "the current design unchanged" if h == version.netlist_hash else "a circuit the council already tried"
                self._say("fix", fr, persona, "system", f"{persona}'s fix is {what}; it is not considered again.")
                continue
            v = await self._version_from(persona, out, fr, "fix", parent_id=version.id)
            if v is None:
                continue
            p = Proposal(phase="fix", round=fr, agent=persona, version_id=v.id, summary=out.approach, expected=out.expected, responding_to=[version.id], changes=", ".join(out.targets) or None)
            proposals[p.id] = p
            self.sink.emit("ProposalSubmitted", {"proposal": p.model_dump(mode="json")})
            await self._send(persona, "fix", {**self._proposal_payload(p, v), "targets": list(out.targets), "fixes_version_id": version.id}, "fix", fr, causation_id=self._round_msg)
            self._say("fix", fr, persona, "fix", f"{v.label}: {v.approach} {v.rationale}", refs=[p.id, v.id])
        if not proposals:
            self._say("fix", fr, "system", "system", f"No new circuit was proposed; keeping {version.label} and ending the fix rounds.", refs=[version.id])
            return version, ver, False
        if self._halted():
            return version, ver, True
        results = dict(zip(proposals, await asyncio.gather(*(self._checks_on(self.versions[p.version_id]) for p in proposals.values())), strict=True))
        self._emit_checks(results)
        await self._publish_checks("fix", fr, proposals, results)
        if self._halted():
            return version, ver, True
        ectx = await self._evaluate_contexts("fix", fr, proposals, results, failing_before=ver.failing)
        if self._halted():
            return version, ver, True
        eouts = await self._evaluations(ectx)
        if self._halted(eouts):
            return version, ver, True
        evaluations = self._collect_evaluations("fix", fr, eouts, proposals)
        await self._publish_evaluations("fix", fr, evaluations)
        same = {pid: self.versions[p.version_id].netlist_hash for pid, p in proposals.items()}
        result = await self._decide("fix", fr, evaluations, list(proposals), None, same, proposals)
        if self._halted():
            return version, ver, True

        def tried(pid: str, outcome: str) -> None:
            p_, v_ = proposals[pid], self.versions[proposals[pid].version_id]
            if v_.netlist_hash in self._tried_hashes:
                return
            tv = self._view(p_, v_, results[pid], evaluations, result.chosen_id, result.vetoed)
            self._tried_fixes.append(tv.model_copy(update={"outcome": outcome}))
            self._tried_hashes.add(v_.netlist_hash)

        for pid, reasons in result.vetoed.items():
            tried(pid, "vetoed: " + "; ".join(reasons))
        if result.chosen_id is None:
            self._say("fix", fr, "system", "system", f"Every fix was vetoed; keeping {version.label} as it is.", refs=[version.id])
            return version, ver, True
        p = proposals[result.chosen_id]
        v = self.versions[p.version_id]
        for pid in proposals:
            if pid not in result.vetoed and same[pid] != v.netlist_hash:
                tried(pid, f"not chosen: the council preferred {v.label}")
        decision = Decision(phase="fix", round=fr, proposal_id=p.id, version_id=v.id, rule=result.rule, dissents=result.dissents, why=v.rationale)
        self.sink.emit("FixDecided", {"decision": decision.model_dump(mode="json")})
        self._say("fix", fr, "system", "decision", f"Fix chosen: {v.label} by {p.agent} (rule: {result.rule}).", refs=[p.id, v.id])
        new_ver = await self._verify(v, "fix", fr)
        adopted = new_ver.rank() >= ver.rank()
        await self._send(MODERATOR, "fix_decision", {
            "final": True, "proposal_id": p.id, "version_id": v.id, "rule": result.rule, "adopted": adopted,
            "kept_version_id": v.id if adopted else version.id, "summary": new_ver.summary(),
        }, "fix", fr, causation_id=self._round_msg)  # fmt: skip
        if not adopted:
            tried(p.id, f"verified worse ({new_ver.summary()}) than the design it was meant to fix ({ver.summary()})")
            self._say("fix", fr, "system", "system", f"The fix verified worse ({new_ver.summary()}) than {version.label} ({ver.summary()}); keeping {version.label}.", refs=[version.id, v.id])
            return version, ver, True
        tried(p.id, f"adopted ({new_ver.summary()})")
        self._fixes_adopted += 1
        return v, new_ver, True

    # -- finish ----------------------------------------------------------------------------------------------

    def _finish(self, version: CircuitVersion, ver: Verification) -> None:
        limit = f" The council stopped early: {self._limit_text()}." if self._rate_limit is not None else ""
        if ver.hard_passed:
            soft = [r.name for r in ver.failing]
            fixed = f"; fixed in {self._fixes_adopted} round(s)" if self._fixes_adopted else ""
            summary = f"{version.label} passes every hard check ({ver.summary()})" + (f"; soft checks not met: {', '.join(soft)}" if soft else "") + fixed + "." + limit
            self.sink.emit("Resolved", {"version_id": version.id, "summary": summary})
        else:
            failing = [r.text() for r in ver.failing_hard if not r.check_id.startswith(SIM_CHECK_PREFIX)] + ver.sim_errors
            summary = f"{version.label} still fails: {'; '.join(failing)}" + limit
            self.sink.emit("Unresolved", {"version_id": version.id, "summary": summary})
        self._say("report", 0, "system", "system", summary, refs=[version.id])

    async def _report(self) -> None:
        from circuit_council.report.builder import build_report
        from circuit_council.report.paper import build_paper
        from circuit_council.report.transcript import write_transcript

        self.sink.emit("PhaseStarted", {"phase": "report", "round": 0})
        st = self.state()
        payload: dict[str, Any] = {"path": None, "pdf_path": None, "paper_dir": None, "tex_path": None, "debate_path": None, "transcript_path": None}
        try:
            payload["debate_path"] = str(await asyncio.to_thread(build_report, st, self.run_dir))
            payload["transcript_path"] = str(await asyncio.to_thread(write_transcript, st, self.run_dir))
        except Exception as exc:  # noqa: BLE001
            self._error("report", f"debate page: {type(exc).__name__}: {exc}")
        try:
            paper = await asyncio.to_thread(build_paper, st, None, self.pdf)
            payload.update({"path": paper["pdf"] or paper["html"], "pdf_path": paper["pdf"], "paper_dir": paper["dir"], "tex_path": paper["tex"], "html_path": paper["html"]})
        except Exception as exc:  # noqa: BLE001
            self._error("report", f"paper: {type(exc).__name__}: {exc}")
        self.sink.emit("ReportBuilt", payload)
