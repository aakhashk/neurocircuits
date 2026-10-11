"""``CouncilAgent`` with scripted fake backends (CLAUDE.md: fakes, not mocks). No ngspice, no LLM.

The fake tool surface is a real :class:`ToolSurface` whose ``simulate`` returns a canned measurement through the
surface's own call path, so budgets, ``ToolCallRecord`` s and the measurement registry behave as in a real step.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.agents.base import EVIDENCE_ERROR, CouncilAgent, RateLimitRelay, relay_rate_limits
from app.domain.design import Measurement, Stimulus
from app.domain.errors import RateLimited, StepFailed
from app.domain.events import validate_payload
from app.domain.negotiation import Proposal
from app.domain.steps import (
    EvaluateAllOut,
    EvaluateContext,
    EvaluateOut,
    ProposeContext,
    ProposeOut,
    StageSpec,
)
from app.domain.tools import StepBudget, ToolCallRecord, Usage
from app.llm.backends import StepResult
from app.protocol.common import run_members
from app.protocol.interfaces import AsyncioRunControl, NoopRunControl
from app.scenarios.loader import load_requirement
from app.spice.toolsurface import DesignRegistry, SimulateArgs, ToolSurface
from conftest import make_design


class FakeSimSurface(ToolSurface):
    """``simulate`` answers one gain_db measurement per call, recorded like a real tool call (no ngspice)."""

    async def simulate(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: SimulateArgs) -> tuple[dict[str, Any], list[Measurement]]:
            self.registry.get(a.design_id)  # unknown ids are a tool error, as on the real surface
            m = Measurement(name="gain_db", node="gain_out", stimulus=Stimulus(f_hz=2000, amp_a=0.0), value=12.5, unit="dB", source="sim")
            return {"design_id": a.design_id, "summary": "gain_db 12.5 dB"}, [m]

        return await self._call("simulate", kwargs, SimulateArgs, impl)


class ListSink:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, kind: str, payload: dict[str, Any]) -> Any:
        validate_payload(kind, payload)  # the strict event log would reject a bad payload
        self.events.append((kind, payload))
        return None

    def kinds(self) -> list[str]:
        return [k for k, _ in self.events]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [p for k, p in self.events if k == kind]


class ScriptedBackend:
    """An ``AgentBackend`` whose step is a script ``(role, prompt, model, tools, budget) -> output``."""

    def __init__(self, script) -> None:
        self.script = script
        self.prompts: list[str] = []

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None) -> StepResult[Any]:
        self.prompts.append(user_prompt)
        out = await self.script(role, user_prompt, output_model, tools, budget)
        return StepResult(output=out, usage=Usage(input_tokens=120, output_tokens=30), model_name="fake-model", latency_ms=7, backend="fake")


@pytest.fixture
def setup():
    card = load_requirement("beacon_2khz")
    registry = DesignRegistry()
    surfaces: list[ToolSurface] = []

    def factory() -> ToolSurface:
        surfaces.append(FakeSimSurface(card, registry=registry))
        return surfaces[-1]

    props = [Proposal(round=1, agent=a, design=make_design(f"D{i}"), rationale="r") for i, a in enumerate(("selectivity", "kit"))]
    ctx = EvaluateContext(requirement=card, round=1, proposals=props)
    return card, registry, surfaces, factory, props, ctx


def _verdict(pid: str, ids: list[str], score: float = 0.6) -> EvaluateOut:
    return EvaluateOut(proposal_id=pid, score=score, hard_fail=False, evidence_measurement_ids=ids, argument="12.5 dB at 2 kHz")


async def test_evaluate_keeps_evidence_from_this_steps_tools_and_logs_the_step(setup):
    card, registry, surfaces, factory, props, ctx = setup

    async def script(role, prompt, model, tools, budget):
        assert model is EvaluateAllOut and isinstance(tools, ToolSurface) and budget == StepBudget(max_tool_calls=3)
        assert tools.scope is not None and (tools.scope.agent, tools.scope.phase, tools.scope.round) == ("kit", "design", 1)
        ids = [(await tools.simulate(design_id=p.design.id, analysis="ac"))["measurement_ids"][0] for p in props]
        return EvaluateAllOut(verdicts=[_verdict(p.id, [mid]) for p, mid in zip(props, ids, strict=True)])

    sink = ListSink()
    agent = CouncilAgent("kit", ScriptedBackend(script), factory, StepBudget(max_tool_calls=3), sink, model_name="configured-model")
    out = await agent.evaluate(ctx)
    assert [v.proposal_id for v in out.verdicts] == [p.id for p in props]
    # the protocol resolves the cited ids through the agent's store (RunEngine reads member.store)
    for v in out.verdicts:
        assert agent.store.get(v.evidence_measurement_ids[0]).value == 12.5
    # every design the context names was registered on the step's surface; its card is the context's
    assert all(p.design.id in registry for p in props) and surfaces[0].requirement is card
    calls = sink.of("ToolCall")
    assert len(calls) == 2 and all((c["agent"], c["phase"], c["round"], c["tool"]) == ("kit", "design", 1, "simulate") for c in calls)
    (llm,) = sink.of("LLMCall")
    assert llm == {
        "agent": "kit", "phase": "design", "round": 1, "step": None, "backend": "fake", "model_name": "fake-model",
        "input_tokens": 120, "output_tokens": 30, "cost_usd": None, "latency_ms": 7, "tool_call_count": 2,
    }
    assert sink.kinds() == ["ToolCall", "ToolCall", "LLMCall"]
    record = agent.history[-1]
    assert record.ok and record.result is not None and len(record.tool_calls) == 2


async def test_unknown_evidence_ids_make_the_step_fail(setup):
    *_, factory, props, ctx = setup

    async def script(role, prompt, model, tools, budget):
        return EvaluateAllOut(verdicts=[_verdict(p.id, ["made-up-id"]) for p in props])

    sink = ListSink()
    agent = CouncilAgent("selectivity", ScriptedBackend(script), factory, sink=sink)
    with pytest.raises(StepFailed) as exc:
        await agent.evaluate(ctx)
    assert exc.value.reason == EVIDENCE_ERROR
    errors = sink.of("Error")
    assert len(errors) == 2 and all("did not return in this step (made-up-id)" in e["message"] for e in errors)
    assert sink.of("LLMCall"), "the call happened and is accounted for even though its output was rejected"
    assert len(agent.store) == 0
    # the step is recorded as failed (live-check prints it as a failure, not as a normal row)
    assert not agent.history[-1].ok and agent.history[-1].error == EVIDENCE_ERROR


async def test_a_verdict_citing_any_unknown_id_is_dropped_whole(setup):
    """SPEC 26 / the prompt's output contract: one made-up id discards the verdict, even next to a real id."""
    *_, factory, props, ctx = setup

    async def script(role, prompt, model, tools, budget):
        mid0 = (await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0]
        mid1 = (await tools.simulate(design_id=props[1].design.id, analysis="ac"))["measurement_ids"][0]
        return EvaluateAllOut(
            verdicts=[_verdict(props[0].id, [mid0, "made-up-id-1", "made-up-id-2"]), _verdict(props[1].id, [mid1])]
        )

    sink = ListSink()
    agent = CouncilAgent("headroom", ScriptedBackend(script), factory, sink=sink)
    out = await agent.evaluate(ctx)
    assert [v.proposal_id for v in out.verdicts] == [props[1].id]
    (err,) = sink.of("Error")
    assert err["proposal_id"] == props[0].id and "made-up-id-1, made-up-id-2" in err["message"]
    assert len(agent.store) == 1, "only the kept verdict's evidence is recorded"


async def test_a_reused_surface_does_not_lend_an_earlier_steps_ids(setup):
    """The evidence check uses this step's records only, even when the factory hands out the same surface."""
    card, registry, _surfaces, _factory, props, ctx = setup
    shared = FakeSimSurface(card, registry=registry)
    remembered: list[str] = []

    async def script(role, prompt, model, tools, budget):
        assert tools is shared
        if not remembered:
            remembered.append((await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0])
        return EvaluateAllOut(verdicts=[_verdict(props[0].id, list(remembered))])

    agent = CouncilAgent("kit", ScriptedBackend(script), lambda: shared)
    assert (await agent.evaluate(ctx)).verdicts[0].evidence_measurement_ids == remembered
    with pytest.raises(StepFailed, match="evidence ids"):
        await agent.evaluate(ctx)


async def test_backend_reported_records_of_an_earlier_step_are_neither_evidence_nor_logged(setup):
    """Review fix: on a reused surface, a backend that reports every record it can see (an earlier step's
    included) must not make that step's ids pass as evidence, nor get its ToolCall logged again."""
    card, registry, _surfaces, _factory, props, ctx = setup
    shared = FakeSimSurface(card, registry=registry)
    remembered: list[str] = []

    class ReportsEverything(ScriptedBackend):
        async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
            res = await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)
            return res.model_copy(update={"tool_calls": list(tools.records)})

    async def script(role, prompt, model, tools, budget):
        if not remembered:
            remembered.append((await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0])
        else:
            await tools.simulate(design_id=props[1].design.id, analysis="ac")  # this step's own call
        return EvaluateAllOut(verdicts=[_verdict(props[0].id, list(remembered))])

    sink = ListSink()
    agent = CouncilAgent("kit", ReportsEverything(script), lambda: shared, sink=sink)
    await agent.evaluate(ctx)
    first = [c["id"] for c in sink.of("ToolCall")]
    with pytest.raises(StepFailed, match="evidence ids"):
        await agent.evaluate(ctx)
    ids = [c["id"] for c in sink.of("ToolCall")]
    assert len(ids) == 2 and len(set(ids)) == 2 and ids[0] == first[0], "step 1's record is not logged again"
    assert sink.of("LLMCall")[-1]["tool_call_count"] == 1


async def test_evidence_from_an_earlier_step_is_not_evidence(setup):
    """SPEC 26: ids must come from tools called in THIS step; every step gets a fresh surface."""
    *_, factory, props, ctx = setup
    remembered: list[str] = []

    async def script(role, prompt, model, tools, budget):
        if not remembered:
            remembered.append((await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0])
        return EvaluateAllOut(verdicts=[_verdict(props[0].id, list(remembered))])

    agent = CouncilAgent("robustness", ScriptedBackend(script), factory)
    assert (await agent.evaluate(ctx)).verdicts[0].evidence_measurement_ids == remembered
    with pytest.raises(StepFailed, match="evidence ids"):
        await agent.evaluate(ctx)


async def test_step_failed_propagates_and_is_an_abstention(setup):
    *_, factory, props, ctx = setup

    async def failing(role, prompt, model, tools, budget):
        await tools.simulate(design_id=props[0].design.id, analysis="ac")
        raise StepFailed("schema retries exhausted")

    async def fine(role, prompt, model, tools, budget):
        mid = (await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0]
        return EvaluateAllOut(verdicts=[_verdict(props[0].id, [mid])])

    sink = ListSink()
    bad = CouncilAgent("selectivity", ScriptedBackend(failing), factory, sink=sink)
    good = CouncilAgent("kit", ScriptedBackend(fine), factory, sink=sink)
    with pytest.raises(StepFailed, match="schema retries exhausted"):
        await bad.evaluate(ctx)
    assert sink.of("ToolCall")[0]["agent"] == "selectivity", "tool calls made before the failure are still logged"
    # SPEC 6.2 "every step records an LLMCallEvent": no usage attached -> zero tokens and an unknown (null) cost
    (llm,) = [p for p in sink.of("LLMCall") if p["agent"] == "selectivity"]
    assert (llm["input_tokens"], llm["output_tokens"], llm["cost_usd"], llm["tool_call_count"]) == (0, 0, None, 1)
    assert bad.history[-1].llm is not None and not bad.history[-1].ok
    # through the protocol's runner: the failing agent abstains, the other one's verdict stands
    outs = await run_members([bad, good], lambda m: m.evaluate(ctx), sink=sink, control=NoopRunControl(), where="phase1.evaluate", round=1)
    assert set(outs) == {"kit"}
    assert any("selectivity abstained: schema retries exhausted" in e["message"] for e in sink.of("Error"))


async def test_rate_limits_pass_through_unchanged(setup):
    *_, factory, _props, ctx = setup
    limited = RateLimited("allowed_warning", reason="slow down")

    async def script(role, prompt, model, tools, budget):
        raise limited

    with pytest.raises(RateLimited) as exc:
        await CouncilAgent("kit", ScriptedBackend(script), factory).evaluate(ctx)
    assert exc.value is limited


async def test_other_exceptions_become_an_error_and_step_failed(setup):
    *_, factory, _props, ctx = setup

    async def script(role, prompt, model, tools, budget):
        raise RuntimeError("socket closed")

    sink = ListSink()
    agent = CouncilAgent("kit", ScriptedBackend(script), factory, sink=sink)
    with pytest.raises(StepFailed, match="RuntimeError: socket closed"):
        await agent.evaluate(ctx)
    assert sink.of("Error") == [], "the agent leaves the Error event to the protocol"
    assert not agent.history[-1].ok
    (llm,) = sink.of("LLMCall")
    assert llm["agent"] == "kit" and llm["input_tokens"] == 0 and llm["cost_usd"] is None and llm["tool_call_count"] == 0
    # through the protocol: exactly one Error for the abstention, with the details
    await run_members([agent], lambda m: m.evaluate(ctx), sink=sink, control=NoopRunControl(), where="phase1.evaluate", round=1)
    (err,) = sink.of("Error")
    assert err["where"] == "phase1.evaluate" and "kit abstained: RuntimeError: socket closed" in err["message"]


async def test_records_are_tagged_with_agent_phase_and_round(setup):
    """A backend that reports its own tool calls without the step's tags still gets them."""
    card, *_ = setup
    *_, factory, props, _ctx = setup

    async def script(role, prompt, model, tools, budget):
        return ProposeOut(stages=[StageSpec(stage_id="tia", template="tia", params={"rf": 1e4})], rationale="r", design_id="abc")

    class ReportingBackend(ScriptedBackend):
        async def run_step(self, *args, **kwargs):
            res = await super().run_step(*args, **kwargs)
            return res.model_copy(update={"tool_calls": [ToolCallRecord(agent="direct", phase="direct", tool="solve_template")]})

    sink = ListSink()
    agent = CouncilAgent("selectivity", ReportingBackend(script), factory, sink=sink)
    out = await agent.propose(ProposeContext(requirement=card, round=3, prior_proposals=props))
    assert out.stages[0].params == {"rf": 1e4} and out.design_id == "abc", "stage specs pass through to the protocol"
    (call,) = sink.of("ToolCall")
    assert (call["agent"], call["phase"], call["round"]) == ("selectivity", "design", 3)
    assert sink.of("LLMCall")[0]["tool_call_count"] == 1


async def test_phase_2_steps_are_debug_or_fix(setup):
    from app.domain.debug import BeliefState, Hypothesis
    from app.domain.steps import BidContext, BidOut, EigRow, FixContext, FixOut

    card, *_ = setup
    *_, factory, props, _ctx = setup
    design = props[0].design
    hyp = Hypothesis(agent="kit", fault_kind="open", location="bpf2.R1", mutation={"op": "set", "value": 1e12}, statement="s")
    beliefs = BeliefState(posteriors={hyp.id: 0.9, "h0": 0.1}, entropy_bits=0.5, step=2)
    seen: list[tuple[str, int | None]] = []

    async def script(role, prompt, model, tools, budget):
        seen.append((tools.scope.phase, tools.scope.step))
        if model is BidOut:
            return BidOut(preferred_probe="bpf1_out@2000Hz/max", why="w")
        return FixOut(fix={"kind": "rewire", "component_ref": "R_bpf2_R1", "instruction": "resolder bpf2.R1"}, rationale="r")

    agent = CouncilAgent("kit", ScriptedBackend(script), factory)
    await agent.bid(BidContext(requirement=card, design=design, eig_table=[EigRow(probe_key="bpf1_out@2000Hz/max", eig_bits=1.0)], hypotheses=[hyp], beliefs=beliefs))
    await agent.propose_fix(FixContext(requirement=card, leading_hypothesis=hyp, design=design, beliefs=beliefs))
    assert seen == [("debug", 3), ("fix", None)]


async def test_a_failed_step_that_reports_its_usage_is_accounted(setup):
    """The agent_sdk backend attaches usage / model_name / latency_ms / tool_calls to the StepFailed it raises."""
    *_, factory, _props, ctx = setup

    async def script(role, prompt, model, tools, budget):
        exc = StepFailed("structured output retries exhausted")
        exc.usage = Usage(input_tokens=900, output_tokens=50, cost_usd=0.01)  # type: ignore[attr-defined]
        exc.model_name = "claude-sonnet-5-5"  # type: ignore[attr-defined]
        exc.latency_ms = 4200  # type: ignore[attr-defined]
        exc.tool_calls = [ToolCallRecord(agent="direct", phase="direct", tool="simulate")]  # type: ignore[attr-defined]
        raise exc

    sink = ListSink()
    with pytest.raises(StepFailed):
        await CouncilAgent("kit", ScriptedBackend(script), factory, sink=sink).evaluate(ctx)
    (llm,) = sink.of("LLMCall")
    assert (llm["model_name"], llm["input_tokens"], llm["cost_usd"], llm["latency_ms"], llm["tool_call_count"]) == (
        "claude-sonnet-5-5", 900, 0.01, 4200, 1,
    )
    assert sink.of("ToolCall")[0]["agent"] == "kit"


async def test_robustness_evaluate_may_run_one_monte_carlo_per_proposal(setup):
    """Robustness's score is each proposal's Monte Carlo yield (SPEC 10), so its evaluate budget holds one Monte
    Carlo per proposal design; every other step and role keeps SPEC 10.3's single Monte Carlo."""
    card, *_ = setup
    *_, factory, props, ctx = setup
    budgets: list[tuple[str, StepBudget]] = []

    async def script(role, prompt, model, tools, budget):
        budgets.append((role, budget))
        assert tools.scope.budget == budget
        if model is ProposeOut:
            return ProposeOut(stages=[StageSpec(stage_id="tia", template="tia", params={"rf": 1e4})], rationale="r")
        mids = [(await tools.simulate(design_id=p.design.id, analysis="ac"))["measurement_ids"][0] for p in props]
        return EvaluateAllOut(verdicts=[_verdict(p.id, [m]) for p, m in zip(props, mids, strict=True)])

    base = StepBudget()
    rob = CouncilAgent("robustness", ScriptedBackend(script), factory, base)
    kit = CouncilAgent("kit", ScriptedBackend(script), factory, base)
    await rob.evaluate(ctx)
    await kit.evaluate(ctx)
    await rob.propose(ProposeContext(requirement=card, round=1, seeded_designs=[]))
    assert budgets[0] == ("robustness", base.model_copy(update={"max_mc_runs": 2}))
    assert budgets[1] == ("kit", base) and budgets[2] == ("robustness", base)


async def test_subscription_steps_log_no_cost_even_for_a_priced_model(setup):
    """agent_sdk on a subscription reports cost None with billing="subscription": no table estimate is made up."""
    *_, factory, props, ctx = setup

    class Billed(StepResult[Any]):
        billing: str = "subscription"

    class SubscriptionBackend(ScriptedBackend):
        async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
            mid = (await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0]
            out = EvaluateAllOut(verdicts=[_verdict(props[0].id, [mid])])
            return Billed(output=out, usage=Usage(input_tokens=19289, output_tokens=687), model_name="claude-sonnet-5-5", backend="agent_sdk")

    sink = ListSink()
    agent = CouncilAgent("kit", SubscriptionBackend(None), factory, sink=sink)
    await agent.evaluate(ctx)
    (llm,) = sink.of("LLMCall")
    assert llm["cost_usd"] is None and llm["input_tokens"] == 19289
    assert agent.history[-1].llm is not None and agent.history[-1].llm.cost_usd is None


async def test_a_tool_call_reported_twice_is_logged_once(setup):
    *_, factory, props, ctx = setup

    class Doubling(ScriptedBackend):
        """Reports every record of the step twice (what concurrent MCP handlers used to do)."""

        async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
            res = await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)
            return res.model_copy(update={"tool_calls": list(tools.records) * 2})

    async def script(role, prompt, model, tools, budget):
        mid = (await tools.simulate(design_id=props[0].design.id, analysis="ac"))["measurement_ids"][0]
        return EvaluateAllOut(verdicts=[_verdict(props[0].id, [mid])])

    sink = ListSink()
    agent = CouncilAgent("kit", Doubling(script), factory, sink=sink)
    await agent.evaluate(ctx)
    calls = sink.of("ToolCall")
    assert len(calls) == 1 and sink.of("LLMCall")[0]["tool_call_count"] == 1


def test_step_result_refuses_a_raw_dict():
    with pytest.raises(ValueError, match="validated Pydantic model instance"):
        StepResult(output={"verdicts": []})


def test_rate_limit_relay_reports_a_warning_once_per_spell():
    sink = ListSink()
    control = AsyncioRunControl(concurrency=4)
    relay = RateLimitRelay(sink, control)
    relay("allowed", 1_791_617_400)
    assert sink.events == []
    relay("allowed_warning", 1_791_617_400)
    relay("allowed_warning", 1_791_617_400)
    (event,) = sink.of("RateLimited")
    assert event["status"] == "allowed_warning" and event["reset_at"] == "2026-10-10T07:30:00+00:00"
    assert control.concurrency == 1 and not control.paused
    relay("rejected", 1_791_617_400)  # the failing step's RateLimited exception reports this one
    assert len(sink.of("RateLimited")) == 1 and not control.paused
    relay("allowed", None)
    relay("allowed_warning", None)
    assert len(sink.of("RateLimited")) == 2, "a new warning after an allowed spell is reported again"


def test_relay_subscribes_each_rate_limit_backend_once():
    class Reporting:
        def __init__(self) -> None:
            self.listeners: list[Any] = []

        def subscribe_rate_limit(self, listener):
            self.listeners.append(listener)
            return lambda: self.listeners.remove(listener)

    sdk, plain = Reporting(), ScriptedBackend(None)
    sink = ListSink()
    control = NoopRunControl(4)
    unsubscribe = relay_rate_limits([sdk, sdk, plain], sink, control)
    assert len(sdk.listeners) == 1
    sdk.listeners[0]("allowed_warning", None)
    assert control.concurrency == 1 and len(sink.of("RateLimited")) == 1
    unsubscribe()
    assert sdk.listeners == []
