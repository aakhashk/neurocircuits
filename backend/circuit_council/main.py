"""The web app: a FastAPI app with a small JSON API and the NiceGUI pages mounted on it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from circuit_council.agents.roster import MAX_AGENTS, MIN_AGENTS
from circuit_council.config import Settings, get_settings
from circuit_council.service import RunService

log = logging.getLogger(__name__)


class StartRun(BaseModel):
    request: str = Field(min_length=5, max_length=4000)
    agents: int | None = Field(default=None, ge=MIN_AGENTS, le=MAX_AGENTS)
    model: str | None = Field(default=None, max_length=120, description="model for every agent; default CC_MODEL")
    max_rounds: int | None = Field(default=None, ge=1, le=4)
    max_fix_rounds: int | None = Field(default=None, ge=0, le=4)
    auto: bool = Field(default=False, description="answer the brief's questions with their defaults")
    report: bool = Field(default=False, description="generate reports after the run; disabled by default")
    asic: bool = Field(default=False, description="digital ASIC design with Docker/LibreLane")
    clock_period_ns: float | None = Field(default=None, gt=0, le=100000)


class Answer(BaseModel):
    ask_id: str
    decision: dict[str, Any]


def create_app(settings: Settings | None = None, with_ui: bool = True) -> FastAPI:
    settings = settings or get_settings()
    service = RunService(settings)
    app = FastAPI(title="Circuit Council", version="2.0.0")
    app.state.settings = settings
    app.state.service = service
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=str(settings.runs_dir)), name="files")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "ngspice": settings.ngspice(), "backend": settings.llm_backend, "model": settings.model, "agents": settings.agents, "min_agents": MIN_AGENTS, "max_agents": MAX_AGENTS}

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in service.list_runs()]

    @app.post("/api/runs")
    async def start(body: StartRun) -> dict[str, str]:
        try:
            run_id = service.start(body.request, body.agents, body.max_rounds, body.max_fix_rounds, auto=body.auto, model=body.model, report=body.report, asic=body.asic, clock_period_ns=body.clock_period_ns)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}")
    def state(run_id: str) -> dict[str, Any]:
        if not service.exists(run_id):
            raise HTTPException(404, "no such run")
        return service.state(run_id).model_dump(mode="json")

    @app.post("/api/runs/{run_id}/answer")
    def answer(run_id: str, body: Answer) -> dict[str, bool]:
        return {"ok": service.answer(run_id, body.ask_id, body.decision)}

    @app.post("/api/runs/{run_id}/stop")
    def stop(run_id: str) -> dict[str, bool]:
        return {"ok": service.stop(run_id)}

    @app.get("/api/runs/{run_id}/report")
    def report(run_id: str) -> FileResponse:
        st = service.state(run_id) if service.exists(run_id) else None
        path = Path(st.report_path) if st and st.report_path else None
        if path is None or not path.exists():
            raise HTTPException(404, "no report yet")
        media = "application/pdf" if path.suffix == ".pdf" else "text/html"
        return FileResponse(str(path), media_type=media)

    @app.get("/api/runs/{run_id}/debate")
    def debate(run_id: str) -> FileResponse:
        path = service.run_dir(run_id) / "report.html"
        if not path.exists():
            raise HTTPException(404, "no debate page yet")
        return FileResponse(str(path), media_type="text/html")

    if with_ui:
        from nicegui import ui

        from circuit_council.ui.pages import register

        register(service)
        ui.run_with(app, title="Circuit Council", favicon=None, show_welcome_message=False, storage_secret=None)
    return app


def app_factory() -> FastAPI:
    return create_app()


def run_dir_of(settings: Settings, run_id: str) -> Path:
    return settings.runs_dir / run_id
