"""Budgeted ASIC MCP tools. The host drives containers; models receive evidence only."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from circuit_council.agents.tools import MeasurementStore, ToolSurface
from circuit_council.asic.models import AsicBrief, ToolEvidence
from circuit_council.asic.runner import DockerAsicRunner


class VerifyRtlArgs(BaseModel):
    rtl: str = Field(min_length=10, max_length=100000)


class FlowInfoArgs(BaseModel):
    pass


class AsicTools(ToolSurface):
    mcp_server_name = "asic"

    def __init__(self, runner: DockerAsicRunner, brief: AsicBrief | None):
        super().__init__(None, MeasurementStore(), runner.root)
        self.runner = runner
        self.asic_brief = brief
        self.evidence: dict[str, ToolEvidence] = {}

    @staticmethod
    def tool_specs():
        return {
            "verify_rtl": (VerifyRtlArgs, "Compile and simulate RTL against the immutable reference testbench; synthesize and check it with Yosys. Returns measured evidence IDs and real diagnostics."),
            "flow_info": (FlowInfoArgs, "The agreed module interface, reference testbench, clock target and physical toolchain. No arbitrary file or shell access."),
        }

    async def verify_rtl(self, **kwargs: Any) -> dict[str, Any]:
        started = time.perf_counter()
        if (b := self._budget("verify_rtl", kwargs, started)) is not None:
            return b
        try:
            args = VerifyRtlArgs(**kwargs)
            if self.asic_brief is None:
                return self._error("verify_rtl", kwargs, started, "no_brief", "The intake step has not established a reference testbench.")
            proof = await self.runner.verify(self.asic_brief, args.rtl)
        except (ValidationError, ValueError) as exc:
            return self._error("verify_rtl", kwargs, started, "bad_arguments", str(exc))
        self.evidence[proof.id] = proof
        self._record("verify_rtl", {"rtl_hash": proof.rtl_hash}, started, proof.passed, "RTL simulation and synthesis " + ("passed" if proof.passed else "failed"), [proof.id])
        return proof.model_dump(mode="json")

    async def flow_info(self, **kwargs: Any) -> dict[str, Any]:
        started = time.perf_counter()
        if (b := self._budget("flow_info", kwargs, started)) is not None:
            return b
        self._record("flow_info", {}, started, True, "ASIC interface and toolchain")
        return {"brief": self.asic_brief.model_dump(mode="json") if self.asic_brief else None,
                "source_only": self.runner.source_only,
                "image": self.runner.settings.asic_image, "pdk": self.runner.settings.asic_pdk,
                "tools": ["Icarus Verilog", "Yosys", "LibreLane Classic", "OpenROAD", "Magic", "KLayout", "Netgen"]}
