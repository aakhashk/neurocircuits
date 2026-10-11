"""The SPEC 9.5 tool surface as an in-process MCP server for the ``agent_sdk`` backend (SPEC 6.2).

``build_mcp_server(surface)`` wraps the six :class:`~app.spice.toolsurface.ToolSurface` methods with
``claude_agent_sdk.tool`` and ``create_sdk_mcp_server(name="spice")``. The input schema of each tool is the
JSON schema of the surface's Pydantic argument model (local ``$ref``s inlined, so every client sees a flat
schema). The surface does the real work: it validates arguments, enforces the step budget, records a
``ToolCallRecord`` and answers every failure as an ``{"error", "error_kind"}`` payload, which this adapter
marks ``is_error``. ``BudgetExhausted`` / ``SimError`` raised by a surface (fakes) become error results too.

Each ``query()`` is a separate CLI process but the MCP server lives in this Python process, so a server is
built per agent step (cheap: six closures and one ``mcp.server.Server``) around that step's surface.
Tool handlers run in tasks the SDK spawns while the step's ``query()`` is being iterated; those tasks copy the
caller's ``contextvars``, so they see the surface step state set by ``ToolSurface.begin_step``.

Read-only tools may run concurrently (Claude batches them), so a handler cannot take "every record appended
since I started": that would also catch a sibling call's record. The surface appends exactly one record per
call, synchronously, just before the method returns, so the handler's own record is the last one appended at
the moment its ``await`` resumes (no suspension point in between); a per-server ``claimed`` set guards against
reporting any record twice.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import McpSdkServerConfig, SdkMcpTool, ToolAnnotations, create_sdk_mcp_server, tool
from pydantic import BaseModel

from app.domain.errors import BudgetExhausted, SimError
from app.domain.tools import ToolCallRecord
from app.spice.toolsurface import TOOL_NAMES, ToolSurface

__all__ = [
    "ALLOWED_TOOLS",
    "SERVER_NAME",
    "TOOL_NAMES",
    "ToolTrace",
    "build_mcp_server",
    "build_tools",
    "inline_refs",
    "qualified_tool_names",
    "tool_input_schema",
]

log = logging.getLogger(__name__)

SERVER_NAME = "spice"
#: Claude Code keeps a tool result inline up to this many characters (a larger one is written to a file the
#: council agents cannot read). The biggest payload, ``compare``, is ~16k characters.
MAX_RESULT_CHARS = 200_000
#: tools that only compute (no new registry entry): Claude may batch them in one turn
_READ_ONLY = frozenset({"solve_template", "simulate", "monte_carlo", "compare", "predict_probe"})


def qualified_tool_names(server: str = SERVER_NAME) -> list[str]:
    """Wire names of the six tools, ``mcp__spice__simulate`` etc."""
    return [f"mcp__{server}__{name}" for name in TOOL_NAMES]


#: the server-wide allow rule (verified in docs/library-notes.md: wildcards per server work)
ALLOWED_TOOLS: list[str] = [f"mcp__{SERVER_NAME}__*"]


@dataclass
class ToolTrace:
    """One tool call as the adapter saw it (the backend keeps these for the retry prompt and the transcript)."""

    tool: str
    args: dict[str, Any]
    result_text: str
    is_error: bool
    latency_ms: int = 0
    records: list[ToolCallRecord] = field(default_factory=list)


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local ``#/$defs/...`` references in a Pydantic JSON schema (a recursive ref is left as is)."""
    defs: dict[str, Any] = schema.get("$defs", {})

    def walk(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.removeprefix("#/$defs/")
                if name in defs and name not in seen:
                    resolved = walk(copy.deepcopy(defs[name]), (*seen, name))
                    siblings = {k: walk(v, seen) for k, v in node.items() if k != "$ref"}
                    return {**resolved, **siblings}
                return node
            return {k: walk(v, seen) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v, seen) for v in node]
        return node

    out = walk(schema, ())
    if _has_ref(out):  # recursive model: keep the definitions the remaining refs point at
        out["$defs"] = defs
    return out


def _has_ref(node: Any) -> bool:
    if isinstance(node, dict):
        return "$ref" in node or any(_has_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_ref(v) for v in node)
    return False


def tool_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema sent for a tool: the argument model's schema, flat, always with ``properties``."""
    schema = inline_refs(model.model_json_schema())
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})  # the SDK passes a dict schema through only with "type" + "properties"
    return schema


def _tool_specs(surface: Any) -> dict[str, tuple[type[BaseModel], str]]:
    specs = getattr(type(surface), "tool_specs", None)
    return specs() if callable(specs) else ToolSurface.tool_specs()


def _same_scope(rec: ToolCallRecord, scope: Any) -> bool:
    if scope is None:
        return rec.agent == "direct"
    return (rec.agent, rec.phase, rec.round, rec.step) == (scope.agent, scope.phase, scope.round, scope.step)


def _result(payload: Any, is_error: bool) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    return {"content": [{"type": "text", "text": text}], "is_error": is_error}


def _own_record(records: list[ToolCallRecord] | None, before: int, claimed: set[str]) -> list[ToolCallRecord]:
    """The record this call appended: the newest one, if it is new and nobody reported it yet."""
    if not isinstance(records, list) or len(records) <= before:
        return []
    rec = records[-1]
    if rec.id in claimed:
        return []
    claimed.add(rec.id)
    return [rec]


def _make_tool(
    surface: Any,
    name: str,
    model: type[BaseModel],
    description: str,
    on_call: Callable[[ToolTrace], None] | None,
    claimed: set[str] | None = None,
) -> SdkMcpTool[Any]:
    claimed = claimed if claimed is not None else set()
    annotations = ToolAnnotations(readOnlyHint=name in _READ_ONLY, maxResultSizeChars=MAX_RESULT_CHARS)

    @tool(name, description, tool_input_schema(model), annotations=annotations)
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        method = getattr(surface, name)
        records_list: list[ToolCallRecord] | None = getattr(surface, "records", None)
        before = len(records_list) if isinstance(records_list, list) else 0
        scope = getattr(surface, "scope", None)
        t0 = time.perf_counter()
        own: list[ToolCallRecord] = []
        try:
            payload = await method(**args)
            # no await since the surface appended this call's record: it is still the newest one
            own = _own_record(records_list, before, claimed)
            is_error = isinstance(payload, dict) and "error" in payload
            out = _result(payload, is_error)
        except (BudgetExhausted, SimError) as exc:  # raised (fakes): no record of ours to report
            kind = "budget_exhausted" if isinstance(exc, BudgetExhausted) else "sim_error"
            out = _result({"error": str(exc), "error_kind": kind}, True)
        except Exception as exc:  # noqa: BLE001 - a tool failure is the agent's information, not a crash
            log.exception("tool %s failed", name)
            out = _result({"error": f"{name} failed: {exc}", "error_kind": "internal"}, True)
        if on_call is not None:
            on_call(
                ToolTrace(
                    tool=name,
                    args=dict(args),
                    result_text=out["content"][0]["text"],
                    is_error=bool(out["is_error"]),
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    records=[r for r in own if _same_scope(r, scope)],
                )
            )
        return out

    return handler


def build_tools(surface: Any, on_call: Callable[[ToolTrace], None] | None = None) -> list[SdkMcpTool[Any]]:
    """The six ``@tool`` wrappers around ``surface`` (in ``TOOL_NAMES`` order), sharing one ``claimed`` set."""
    claimed: set[str] = set()
    return [
        _make_tool(surface, name, model, desc, on_call, claimed) for name, (model, desc) in _tool_specs(surface).items()
    ]


def build_mcp_server(
    surface: Any,
    on_call: Callable[[ToolTrace], None] | None = None,
    name: str = SERVER_NAME,
) -> McpSdkServerConfig:
    """An in-process MCP server exposing the surface's six tools. ``on_call`` sees every call's trace."""
    return create_sdk_mcp_server(name=name, version="1.0.0", tools=build_tools(surface, on_call))
