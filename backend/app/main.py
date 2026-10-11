"""FastAPI app (SPEC 16). M0 ships /health, /faults, /scenarios; the run routes and WebSocket land in M4.

The application object is built lazily: ``app.main:app`` (uvicorn, Makefile) resolves through the module
``__getattr__`` below, so importing this module never reads the environment. Tests call ``create_app`` with
their own ``Settings``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.faults.library import load_faults
from app.runs import RunManager
from app.scenarios.loader import list_scenarios

log = logging.getLogger(__name__)
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.runs = RunManager(settings.runs_dir)
        log.info("backend=%s model=%s runs_dir=%s", settings.llm_backend, settings.model, settings.runs_dir)
        yield

    app = FastAPI(title="Circuit Council", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    api = APIRouter(prefix="/api")

    @api.get("/health")
    def health() -> dict:
        return {
            "ok": True,
            "ngspice": settings.ngspice(),
            "backend": settings.llm_backend,
            "model": settings.model,
        }

    @api.get("/faults")
    def faults() -> list[dict]:
        return [f.model_dump(mode="json") for f in load_faults()]

    @api.get("/scenarios")
    def scenarios() -> list[dict]:
        return [s.model_dump(mode="json") for s in list_scenarios()]

    # ------------------------------------------------------------------------------------------------
    # M4 routes (SPEC 16) go here: POST /runs, GET /runs/{id}, POST /runs/{id}/requirement/confirm,
    # /start-phase1, /chat, /constraint, /override, /decision, /measurements, /measurements/screenshot,
    # /report, GET /runs/{id}/report.html, GET /runs/{id}/artifacts/{name}, and WebSocket /ws/runs/{id}
    # streaming EventLog.subscribe() with replay from ?since_seq=.
    # ------------------------------------------------------------------------------------------------

    app.include_router(api)
    app.add_api_route("/health", health, methods=["GET"])  # bare alias for probes and `make dev`
    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """``app.main:app`` for uvicorn, created on first access (PEP 562) rather than at import."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
