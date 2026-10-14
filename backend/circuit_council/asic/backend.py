"""Use the existing model providers with ASIC-specific contracts and restricted tools."""

from __future__ import annotations

import json
import re

from circuit_council.asic.models import AsicBrief, AsicProposal, AsicReview, AsicVerdict, Port
from circuit_council.config import Settings
from circuit_council.domain.errors import StepFailed
from circuit_council.llm.backends import StepResult, get_backend

ASIC_PROMPT = """You are an independent digital ASIC designer in Neuro Circuits. Work only through the provided
ASIC tools. Do not propose SPICE circuits or schemdraw. No file, shell, network or other MCP access is available.
For intake, establish a synthesizable digital specification, a fixed module interface and clock, and an independent
self-checking SystemVerilog testbench (module tb). Test reset, normal operation and boundary/wrap/overflow cases.
Use $fatal on every mismatch and print CC_ASIC_PASS only when ALL checks passed. Include a simulation timeout.
The agreed testbench is immutable for the design/fix rounds. Do not weaken checks or change the interface.
If the goal is ambiguous, ask at most two questions with defaults; if it needs analog/custom cells, mark infeasible.
For propose/fix, implement the agreed module and use verify_rtl to check your design. Fix the actual diagnostics.
For review, independently assess every received proposal, the testbench's coverage, and the actual measurements.
Scores must cite the provided evidence IDs for that proposal; never invent an ID or a measurement. Functional
failures veto a design. A low cell count is a synthesis proxy, NOT silicon area or power. Physical timing/area/DRC/LVS
only come from LibreLane. Reject designs that do not meet the brief even if a weak testbench passes.
Only bounded utilization/density settings are allowed; you cannot disable signoff or choose a different testbench.
Return exactly the requested structured output. Prefer small, understandable, synchronous RTL.
When source_only is true, Docker is unavailable. Generate RTL and the reference testbench, but do not
claim simulation, synthesis, physical signoff, or measured correctness. No verified winner can be selected.
"""


def asic_backend(settings: Settings, name: str | None = None, models: dict[str, str] | None = None):
    name = name or settings.resolve_backend()
    if name == "test":
        return AsicTestBackend((models or {}).get("intake", settings.model))
    prompts = {a: ASIC_PROMPT + f"\nYour identity is {a}." for a in ["intake", *(f"agent{i}" for i in range(1, 7))]}
    if name == "agent_sdk":
        return get_backend(name, settings=settings, models=models or {}, system_prompts=prompts)
    return get_backend(name, settings=settings, models=models or {}, prompts=prompts)


class AsicTestBackend:
    """Canned counter agents; they still use real EDA tools (no fabricated passing measurements)."""
    name = "test"

    def __init__(self, model_name: str = "test:asic"):
        self.model_name = model_name

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        data = json.loads(user_prompt)
        step = data["step"]
        if step == "intake":
            request = data["request"]
            if "counter" not in request.lower():
                raise StepFailed("The ASIC test backend supports counter demonstrations only; use a real model for another design.")
            match = re.search(r"(\d+)\s*[- ]?bit", request.lower())
            width = int(match.group(1)) if match else 8
            if not 1 <= width <= 10:
                raise StepFailed("The canned ASIC counter demo supports 1 to 10 bits; use a real model for wider counters.")
            bench = f'''`timescale 1ns/1ps
module tb;
reg clk=0, rst=1, en=0;
wire [{width-1}:0] count;
reg [{width-1}:0] expected=0;
integer i;
cc_top dut(.clk(clk), .rst(rst), .en(en), .count(count));
always #5 clk=~clk;
initial begin #100000; $fatal(1, "test timeout"); end
initial begin
  repeat(2) @(negedge clk);
  if(count !== 0) $fatal(1,"reset");
  rst=0;
  for(i=0; i<{(1 << width) * 2 + 50}; i=i+1) begin
    en=(i%5 != 0);
    @(posedge clk); if(en) expected=expected+1;
    @(negedge clk); if(count !== expected) $fatal(1,"count/enable/wrap");
  end
  rst=1; @(negedge clk); if(count !== 0) $fatal(1,"reset after operation");
  $display("CC_ASIC_PASS"); $finish;
end
endmodule
'''
            out = AsicBrief(title=f"{width}-bit synchronous counter", specification="Unsigned counter; rising-edge clock; active-high synchronous reset; enable holds/increments; wraps modulo 2^width.",
                            ports=[Port(name="clk", direction="input", purpose="clock"), Port(name="rst", direction="input", purpose="synchronous reset"),
                                   Port(name="en", direction="input", purpose="count enable"), Port(name="count", direction="output", width=width, purpose="counter value")],
                            checks=["reset clears count", "enable increments", "disabled holds", "unsigned wraparound"], testbench=bench)
        elif step in ("propose", "fix"):
            brief = AsicBrief.model_validate(data["brief"])
            width = next(p.width for p in brief.ports if p.name == "count")
            flawed = "flawed" in self.model_name and step != "fix"
            inc = "2" if flawed else "1"
            out = AsicProposal(label=f"Counter by {role}", rationale="Synchronous reset and gated increment; checked against the independent bench.",
                               rtl=f"// {role}\nmodule {brief.top}(input clk,rst,en,output reg [{width-1}:0] count);\nalways @(posedge clk) if(rst) count<=0; else if(en) count<=count+{width}'d{inc};\nendmodule\n",
                               changes="Correct the increment after functional diagnostics." if step == "fix" else "")
            await tools.verify_rtl(rtl=out.rtl)
        elif step == "review":
            verdicts = []
            for p in data["proposals"]:
                proof = p["evidence"]
                verdicts.append(AsicVerdict(proposal_id=p["proposal"]["id"], score=0.9 if proof["passed"] else 0,
                                            hard_fail=not proof["passed"], evidence_ids=[proof["id"]], argument="Measured RTL checks and synthesis " + ("pass." if proof["passed"] else "fail."),
                                            suggestion="Fix the logged functional failure." if not proof["passed"] else ""))
            out = AsicReview(verdicts=verdicts)
        else:
            raise StepFailed(f"unsupported ASIC step: {step}")
        return StepResult(output=output_model.model_validate(out.model_dump()), model_name=self.model_name, backend=self.name)
