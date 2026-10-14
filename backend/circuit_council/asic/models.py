"""ASIC step contracts; tool results are kept separate from model claims."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field

from circuit_council.domain.brief import Question
from circuit_council.domain.ids import new_id

Identifier = str


class Port(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    direction: Literal["input", "output", "inout"]
    width: int = Field(default=1, ge=1, le=1024)
    purpose: str


class AsicBrief(BaseModel):
    title: str
    specification: str
    top: str = Field(default="cc_top", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    clock_port: str = Field(default="clk", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    clock_period_ns: float = Field(default=10.0, gt=0, le=100000)
    ports: list[Port] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    testbench: str = Field(default="", max_length=100000, description="Self-checking SystemVerilog module tb; $fatal on mismatch, CC_ASIC_PASS only after all assertions pass; test reset, boundary and normal operation.")
    questions: list[Question] = Field(default_factory=list, max_length=2)
    feasible: bool = True
    infeasible_reason: str = ""


class AsicProposal(BaseModel):
    id: str = Field(default_factory=new_id, pattern=r"^[A-Za-z0-9_-]{1,80}$")
    label: str
    rationale: str
    rtl: str = Field(min_length=10, max_length=100000)
    changes: str = ""
    # Only bounded implementation parameters; agents cannot disable verification/signoff.
    core_utilization: float = Field(default=35, ge=10, le=70)
    placement_density: float = Field(default=50, ge=20, le=80)

    @property
    def rtl_hash(self) -> str:
        return hashlib.sha256(self.rtl.encode()).hexdigest()


class AsicVerdict(BaseModel):
    proposal_id: str
    score: float = Field(ge=0, le=1)
    hard_fail: bool = False
    evidence_ids: list[str] = Field(min_length=1)
    argument: str
    suggestion: str = ""


class AsicReview(BaseModel):
    verdicts: list[AsicVerdict]


class ToolEvidence(BaseModel):
    id: str = Field(default_factory=lambda: f"eda_{new_id()}")
    rtl_hash: str
    passed: bool = False
    stage: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    directory: str = ""
    log_path: str = ""
    gds_path: str | None = None


class AsicState(BaseModel):
    source_only: bool = False
    brief: AsicBrief | None = None
    pdk: str = "sky130A"
    image: str = ""
    proposals: dict[str, AsicProposal] = Field(default_factory=dict)
    authors: dict[str, str] = Field(default_factory=dict)
    evidence: dict[str, ToolEvidence] = Field(default_factory=dict)
    reviews: list[dict[str, Any]] = Field(default_factory=list)
    decisions: list[dict[str, Any]] = Field(default_factory=list)
    final_proposal_id: str | None = None
    final_evidence_id: str | None = None
