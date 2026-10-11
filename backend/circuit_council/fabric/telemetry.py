"""Observability through the AGNTCY Observe SDK (``ioa_observe``, OpenTelemetry underneath).

* ``off`` (the default): nothing is imported and every helper is a no-op.
* ``otlp``: ``Observe.init`` exports spans to an OTLP/HTTP collector (``CC_OTLP_ENDPOINT``; a bare ``host:port``
  gets ``http://``). The mode is ``otlp`` only after an empty export to ``<endpoint>/v1/traces`` was accepted;
  otherwise spans fall back to the file exporter and the mode says ``file``.
* ``file``: spans go to ``runs/<id>/traces.jsonl`` through a small exporter (no collector needed).

Spans: ``council.run``, ``council.phase``, ``council.step``, ``council.tool``, ``council.decision``. Every span
carries the ``run_id`` bound for the current asyncio context (:func:`bind_run`), and the file exporter writes each
span to its own run's file, so concurrent runs never share a trace file. Trace context is injected into every
envelope's own ``trace`` field. The Observe SDK's SLIM instrumentation is never enabled (it rewrites payloads,
which would break the envelope signatures), and the SDK's auto-instrumentation of model clients is blocked.
``Observe.init`` is process-global, so the first mode chosen in a process stays.
"""

from __future__ import annotations

import contextlib
import contextvars
import io
import json
import logging
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)
APP_NAME = "circuit_council"
_STATE: dict[str, Any] = {"initialised": False, "mode": "disabled"}
_LOCK = threading.Lock()
#: run id -> that run's traces.jsonl (file mode); filled by init_observability
_PATHS: dict[str, str] = {}
#: trace id -> run id, learnt from spans that carry a run_id, for SDK spans that do not
_TRACE_RUN: dict[int, str] = {}
_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("cc_trace_run_id", default=None)
DEFAULT_OTLP = "http://localhost:4318"


def normalise_endpoint(endpoint: str | None) -> str:
    """``host:port`` -> ``http://host:port`` (the OTLP/HTTP exporter is chosen only for an http(s) URL)."""
    ep = (endpoint or DEFAULT_OTLP).strip().rstrip("/")
    return ep if "://" in ep else f"http://{ep}"


def _collector_reachable(endpoint: str | None, timeout: float = 1.0) -> bool:
    if not endpoint:
        return False
    try:
        u = urlparse(normalise_endpoint(endpoint))
        with socket.create_connection((u.hostname or "localhost", u.port or 4318), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


def _otlp_http_accepts(endpoint: str, timeout: float = 2.0) -> bool:
    """One empty OTLP/HTTP export (JSON) to ``<endpoint>/v1/traces``: True only when the collector accepts it."""
    req = Request(
        f"{endpoint}/v1/traces", data=b'{"resourceSpans":[]}', method="POST",
        headers={"Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - the configured collector URL
            return 200 <= resp.status < 300
    except Exception as exc:  # noqa: BLE001
        log.warning("OTLP/HTTP probe export to %s/v1/traces failed: %s", endpoint, exc)
        return False


def bind_run(run_id: str) -> contextvars.Token[str | None]:
    """Tag every span started in this asyncio context (and the tasks it creates) with ``run_id``."""
    return _RUN_ID.set(run_id)


def unbind_run(token: contextvars.Token[str | None]) -> None:
    with contextlib.suppress(ValueError):
        _RUN_ID.reset(token)


def _path_for(span: Any) -> str | None:
    attrs = dict(span.attributes or {})
    trace_id = span.get_span_context().trace_id
    rid = attrs.get("run_id")
    if isinstance(rid, str) and rid:
        _TRACE_RUN[trace_id] = rid
    else:
        rid = _TRACE_RUN.get(trace_id)
    if rid and rid in _PATHS:
        return _PATHS[rid]
    if len(_PATHS) == 1:  # one run so far in this process: an untagged SDK span can only be its own
        return next(iter(_PATHS.values()))
    return None


def _jsonl_exporter() -> Any:
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class JsonlSpanExporter(SpanExporter):
        """Writes each finished span to its own run's ``traces.jsonl`` (by the span's ``run_id``)."""

        def export(self, spans: Any) -> Any:
            for s in spans:
                path = _path_for(s)
                if not path:
                    continue
                p = Path(path)
                p.parent.mkdir(parents=True, exist_ok=True)
                ctx = s.get_span_context()
                with p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "name": s.name, "trace_id": format(ctx.trace_id, "032x"), "span_id": format(ctx.span_id, "016x"),
                        "parent_id": format(s.parent.span_id, "016x") if s.parent else None, "start": s.start_time,
                        "end": s.end_time, "attributes": dict(s.attributes or {}), "status": str(s.status.status_code),
                    }, default=str) + "\n")  # fmt: skip
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    return JsonlSpanExporter()


def init_observability(mode: str = "off", *, otlp_endpoint: str | None = None, trace_path: Path | None = None, run_id: str | None = None) -> str:
    """Initialise once per process; returns the mode in effect: ``otlp``, ``file`` or ``disabled``. Every call
    registers ``trace_path`` as ``run_id``'s file (the file exporter routes each span by its ``run_id``)."""
    with _LOCK:
        if trace_path is not None:
            _PATHS[run_id or _RUN_ID.get() or ""] = str(trace_path)
        if _STATE["initialised"]:
            return str(_STATE["mode"])
        if mode == "off":
            return "disabled"
        try:
            from ioa_observe.sdk import Observe
            from ioa_observe.sdk.instruments import Instruments
        except ImportError:
            log.warning("CC_OBSERVABILITY=%s but ioa-observe-sdk is not installed (make install-agntcy)", mode)
            return "disabled"
        endpoint = normalise_endpoint(otlp_endpoint)
        if mode == "otlp" and urlparse(endpoint).scheme == "http" and endpoint.endswith(":4317"):
            log.warning("CC_OTLP_ENDPOINT=%s: 4317 is the OTLP/gRPC port; OTLP/HTTP is usually 4318", endpoint)
        # the mode is otlp only when the collector accepted an export, so the label never claims traces it lost
        use_otlp = mode == "otlp" and _collector_reachable(endpoint) and _otlp_http_accepts(endpoint)
        # at interpreter exit the SDK's log processor warns that it is already shut down: harmless noise
        logging.getLogger("opentelemetry.sdk._logs._internal.export").setLevel(logging.ERROR)
        # the SDK prints banners on stdout/stderr; keep the terminal quiet
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            if use_otlp:
                Observe.init(
                    APP_NAME, api_endpoint=endpoint, telemetry_enabled=False, block_instruments=set(Instruments),
                    resource_attributes={"deployment.environment": "development"},
                )  # fmt: skip
                chosen = "otlp"
            else:
                if mode == "otlp":
                    log.warning("OTLP collector at %s did not accept an OTLP/HTTP export; writing spans to traces.jsonl", endpoint)
                Observe.init(
                    APP_NAME, api_endpoint=endpoint, exporter=_jsonl_exporter(), disable_batch=True,
                    telemetry_enabled=False, realtime_observability_enabled=False, block_instruments=set(Instruments),
                    resource_attributes={"deployment.environment": "development"},
                )  # fmt: skip
                chosen = "file"
        _STATE.update(initialised=True, mode=chosen)
        log.info("observability mode=%s", chosen)
        return chosen


def release_run(run_id: str) -> None:
    """Forget a finished run's trace file (after its spans were flushed)."""
    with _LOCK:
        _PATHS.pop(run_id, None)
        for tid in [t for t, r in _TRACE_RUN.items() if r == run_id]:
            _TRACE_RUN.pop(tid, None)


def observability_mode() -> str:
    return str(_STATE["mode"])


def enabled() -> bool:
    return bool(_STATE["initialised"]) and _STATE["mode"] != "disabled"


def _attr(v: Any) -> Any:
    return v if isinstance(v, str | bool | int | float) else json.dumps(v, default=str)


@contextlib.contextmanager
def span(name: str, **attrs: Any) -> Iterator[Any]:
    """A span named ``name`` with ``attrs`` (None values skipped); a no-op when observability is off."""
    if not enabled():
        yield None
        return
    from opentelemetry import trace

    if attrs.get("run_id") is None and (rid := _RUN_ID.get()):
        attrs["run_id"] = rid
    with trace.get_tracer(APP_NAME).start_as_current_span(name) as sp:
        for k, v in attrs.items():
            if v is not None:
                sp.set_attribute(k, _attr(v))
        yield sp


def inject_trace() -> dict[str, str]:
    """The current W3C trace context (``traceparent``), for an envelope's ``trace`` field."""
    if not enabled():
        return {}
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    carrier: dict[str, str] = {}
    TraceContextTextMapPropagator().inject(carrier)
    return carrier


def extract_trace(carrier: dict[str, str]) -> Any:
    if not carrier or not enabled():
        return None
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    return TraceContextTextMapPropagator().extract(carrier)


class observe_session:  # noqa: N801 - used like a function
    """AGNTCY Observe session boundary (adds the session id to every span inside); never breaks the run."""

    def __init__(self) -> None:
        self._cm: Any = None
        self.session_id: str | None = None

    def __enter__(self) -> str | None:
        if not enabled():
            return None
        try:
            from ioa_observe.sdk.tracing import session_start

            self._cm = session_start()
            meta = self._cm.__enter__()
            self.session_id = meta.get("executionID") if isinstance(meta, dict) else None
        except Exception:  # noqa: BLE001
            self._cm = None
        return self.session_id

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._cm is not None:
            with contextlib.suppress(Exception):
                self._cm.__exit__(exc_type, exc, tb)


def flush() -> None:
    if not enabled():
        return
    with contextlib.suppress(Exception):
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        force = getattr(provider, "force_flush", None)
        if callable(force):
            force(5000)
