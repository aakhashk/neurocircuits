"""Starts runs in the background and routes the person's answers to them. Shared by the web app and the API."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from circuit_council.config import Settings, get_settings
from circuit_council.council.engine import RunControl, RunEngine
from circuit_council.council.gates import AutoGate, WaitingGate
from circuit_council.domain.state import RunState
from circuit_council.llm.backends import get_backend
from circuit_council.runs import EventLog, RunManager, RunSummary

log = logging.getLogger(__name__)
#: unanswered questions fall back to their defaults after this long, so a run never hangs forever
ANSWER_TIMEOUT_S = 15 * 60


@dataclass
class ActiveRun:
    engine: RunEngine
    gate: WaitingGate | AutoGate
    control: RunControl
    task: asyncio.Task[Any]


class RunService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.manager = RunManager(self.settings.runs_dir)
        self.active: dict[str, ActiveRun] = {}

    # -- queries ---------------------------------------------------------------------------------------------

    def list_runs(self) -> list[RunSummary]:
        return self.manager.list_runs()

    def state(self, run_id: str) -> RunState:
        return self.manager.state(run_id)

    def exists(self, run_id: str) -> bool:
        return self.manager.exists(run_id)

    def log(self, run_id: str) -> EventLog:
        return self.manager.get(run_id)

    def is_running(self, run_id: str) -> bool:
        a = self.active.get(run_id)
        return a is not None and not a.task.done()

    def run_dir(self, run_id: str) -> Path:
        return self.manager.runs_dir / run_id

    # -- commands --------------------------------------------------------------------------------------------

    def start(self, request: str, agents: int | None = None, max_rounds: int | None = None, max_fix_rounds: int | None = None, backend_name: str | None = None, auto: bool = False, models: dict[str, str] | None = None, model: str | None = None, *, report: bool = False, asic: bool = False, clock_period_ns: float | None = None, pdf: bool = True) -> str:
        from circuit_council.agents.roster import INTAKE_ROLE, agent_ids

        ids = agent_ids(agents or self.settings.agents)
        models = dict(models or {})
        if model:
            models = {**{a: model for a in ids}, INTAKE_ROLE: model, **models}
        if asic:
            from circuit_council.asic.backend import asic_backend

            backend = asic_backend(self.settings, backend_name, models)
        else:
            backend = get_backend(backend_name, settings=self.settings, models=models)
        rounds = max_rounds or self.settings.max_rounds
        fixes = self.settings.max_fix_rounds if max_fix_rounds is None else max_fix_rounds
        shown = getattr(backend, "model_name", "") or model or self.settings.model
        log_ = self.manager.create_run(request, getattr(backend, "name", ""), shown, ids, rounds, fixes)
        gate: WaitingGate | AutoGate = AutoGate() if auto else WaitingGate(log_, timeout_s=ANSWER_TIMEOUT_S)
        control = RunControl()
        kwargs = dict(settings=self.settings, backend=backend, agents=ids, models=models, gate=gate, max_rounds=rounds, max_fix_rounds=fixes, control=control, build_report=report, pdf=pdf)
        if asic:
            from circuit_council.asic.engine import AsicEngine

            engine = AsicEngine(request, log_, log_.run_dir, clock_period_ns=clock_period_ns, **kwargs)
        else:
            engine = RunEngine(request, log_, log_.run_dir, **kwargs)
        task = asyncio.get_running_loop().create_task(engine.run(), name=f"run-{log_.run_id}")
        self.active[log_.run_id] = ActiveRun(engine=engine, gate=gate, control=control, task=task)
        task.add_done_callback(lambda t: self._finished(log_.run_id, t))
        return log_.run_id

    def _finished(self, run_id: str, task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error("run %s crashed: %s", run_id, exc)

    def answer(self, run_id: str, ask_id: str, decision: dict[str, Any]) -> bool:
        a = self.active.get(run_id)
        return a is not None and isinstance(a.gate, WaitingGate) and a.gate.resolve(ask_id, decision)

    def stop(self, run_id: str) -> bool:
        a = self.active.get(run_id)
        if a is None or a.task.done():
            return False
        a.control.stop()
        if isinstance(a.gate, WaitingGate):
            a.gate.stop_pending()  # answers any open question with the stopped decision (no validation to fail)
        return True
