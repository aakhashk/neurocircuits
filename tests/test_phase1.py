"""phase1.py against fake agents (SPEC 11, 24.3, 24.6)."""

from __future__ import annotations

import asyncio

import pytest
from app.domain import HumanDecision, RateLimited
from app.domain.steps import StageSpec
from app.protocol.interfaces import AsyncioRunControl, QueueInbox
from app.protocol.phase1 import run_phase1
from app.scenarios.loader import ScheduledEvent, load_requirement
from fakes import (
    BUILT_WITH,
    MC_WITH,
    FakeGate,
    FakeSink,
    fake_build_design,
    fake_monte_carlo,
    make_members,
    make_seeds,
    make_stores,
    stage_specs,
)


async def run(
    members=None, *, events=(), gate=None, credibility=None, max_rounds=4, control=None, inbox=None, seeds=None, sink=None,
    build_design=None, designs=None,
):
    members = members if members is not None else make_members()
    seeds = seeds if seeds is not None else await make_seeds()
    sink = sink if sink is not None else FakeSink()
    decision = await run_phase1(
        load_requirement("beacon_2khz"),
        members,
        seeds,
        sink,
        gate or FakeGate(),
        build_design=build_design or fake_build_design,
        designs=designs,
        monte_carlo=fake_monte_carlo,
        stores=make_stores(members),
        scheduled_events=list(events),
        credibility=credibility,
        max_rounds=max_rounds,
        control=control,
        inbox=inbox,
    )
    return decision, sink, members


async def test_phase1_reaches_a_decision_with_dissent():
    decision, sink, members = await run()
    assert decision.design.topology_label == "2xMFB-Q3" and decision.rule == "nash"
    assert len(decision.round_results) == 2, "same choice and same Pareto set in round 2 -> converged"
    # dissent counts buildable alternatives only: kit's favourite (1xMFB-Q8+gain) was vetoed for yield
    dissenters = {d.agent for d in decision.dissents}
    assert dissenters == {"selectivity"}
    sel = next(d for d in decision.dissents if d.agent == "selectivity")
    assert sel.margin == pytest.approx(1.0 - 2 / 3) and "3xMFB-Q5" in sel.statement and sel.risk_kind == "value_wrong"
    assert sink.count("DissentRecorded") == 2 and sink.kinds[0] == "PhaseStarted" and sink.kinds[-1] == "DesignDecided"
    assert decision.requirement is not None and not decision.stopped
    r1 = decision.round_results[0]
    assert len(r1.proposals) == 4 and len(r1.evaluations) == 16 and set(r1.pareto_ids) and r1.chosen_id
    vetoed = [e for e in r1.evaluations if e.hard_fail]
    assert vetoed and all(e.agent == "robustness" for e in vetoed) and "yield" in vetoed[0].hard_fail_reason
    assert decision.mc_summary is not None and decision.mc_summary.yield_ == pytest.approx(0.9)
    # the veto reasons were broadcast to round 2
    ctx2 = members[0].contexts["propose"][1]
    assert ctx2.round == 2 and ctx2.hard_fail_reasons and ctx2.previous_round is not None and ctx2.seeded_designs == []
    assert members[0].contexts["evaluate"][0].own_proposal_id == r1.proposals[0].id
    round_kinds = sink.kinds[1 : sink.kinds.index("RoundResolved") + 1]
    assert round_kinds[:4] == ["ProposalSubmitted"] * 4 and round_kinds.count("EvaluationSubmitted") == 16
    assert sink.of("RoundResolved")[0]["credibility"] == {r: 1.0 for r in ("selectivity", "robustness", "headroom", "kit")}
    assert all(e.evidence for e in r1.evaluations) and all(m.source == "sim" for e in r1.evaluations for m in e.evidence)


async def test_monte_carlo_event_updates_credibility_by_spearman():
    cred = {"selectivity": 1.0, "robustness": 1.0, "headroom": 1.0, "kit": 1.0}
    decision, sink, members = await run(events=[ScheduledEvent(after_round=1, kind="monte_carlo")], credibility=cred)
    # every round-1 proposal, the vetoed 1xMFB-Q8+gain included (SPEC 11.3: the proposals each agent scored):
    # yields 3xMFB .55, stagger .95, 2xMFB-Q3 .90, 1xMFB-Q8 .70 -> yield ranks (1, 4, 3, 2).
    # selectivity (1.0, .597, .667, .333) ranks (4, 2, 3, 1): sum d^2 = 9+4+0+1 = 14, rho = 1 - 84/60 = -0.4 -> 0.8
    # robustness  (.6, .95, .9, .7)       ranks (1, 4, 3, 2): rho = +1                              -> 1.5
    # headroom    (.5, .78, .8, .75)      ranks (1, 3, 4, 2): sum d^2 = 2,  rho = 0.8               -> 1.4
    # kit         (.4, .5, .6, .8)        ranks (1, 2, 3, 4): sum d^2 = 8,  rho = 0.2               -> 1.1
    assert cred["selectivity"] == pytest.approx(0.8)
    assert cred["robustness"] == pytest.approx(1.5)
    assert cred["headroom"] == pytest.approx(1.4)
    assert cred["kit"] == pytest.approx(1.1)
    news = sink.of("NewInformation")
    assert len(news) == 1 and news[0]["kind"] == "monte_carlo" and news[0]["round"] == 1
    data = news[0]["data"]
    assert data["mc_summary"]["yield"] == pytest.approx(0.9) and len(data["mc_yield_by_proposal"]) == 4
    assert data["credibility_after"]["robustness"] == pytest.approx(1.5)
    assert sink.count("AgentReacted") == 4
    assert len(members[0].contexts["propose"][1].reactions) == 4
    assert members[0].contexts["react"][0].current_choice.topology_label == "2xMFB-Q3"
    assert decision.mc_summary.yield_ == pytest.approx(0.9)
    assert sink.of("RoundResolved")[1]["credibility"]["robustness"] == pytest.approx(1.5)


async def test_constraint_event_reenters_a_round_and_patches_the_card():
    events = [
        ScheduledEvent(after_round=2, kind="constraint", payload={"available_capacitors_f": [1e-8]}, text="Only 10 nF."),
        ScheduledEvent(after_round=3, kind="part_limit", payload={"opamp_gbw_hz": 5e5}),
        ScheduledEvent(after_round=3, kind="scope_capture", payload={"node": "bpf1_out", "vpp": 0.5}),
        ScheduledEvent(after_round=3, kind="constraint", payload={"nonsense": 1}),
        ScheduledEvent(after_round=3, kind="constraint", payload={}),
    ]
    decision, sink, members = await run(events=events)
    assert len(decision.round_results) == 4, "the council had converged in round 2; the events kept it going"
    news = sink.of("NewInformation")
    assert [n["kind"] for n in news] == ["constraint", "part_limit", "scope_capture"]
    assert news[0]["requirement"]["available_values"]["capacitors"] == [1e-8] and news[0]["text"] == "Only 10 nF."
    assert news[0]["patch"]["available_capacitors_f"] == [1e-8]
    assert news[1]["requirement"]["opamp_gbw_hz"] == 5e5 and "opamp_gbw_hz" in news[1]["text"]
    assert sink.count("AgentReacted") == 12
    errors = [e["message"] for e in sink.of("Error")]
    assert any("invalid constraint patch" in m for m in errors) and any("empty constraint patch" in m for m in errors)
    ctx3 = members[0].contexts["propose"][2]
    assert ctx3.requirement.available_values.capacitors == [1e-8]
    assert members[0].contexts["propose"][3].requirement.opamp_gbw_hz == 5e5


async def test_scripted_override_and_unknown_event_kind():
    events = [
        ScheduledEvent(after_round=1, kind="human_override", payload={"agent": "selectivity"}, text="Judge insists."),
        ScheduledEvent(after_round=1, kind="monte_carlo"),
    ]
    events[1].kind = "teleport"  # type: ignore[assignment]  # an unknown kind must not crash the run
    decision, sink, _ = await run(events=events, max_rounds=2)
    assert decision.rule == "human" and decision.design.topology_label == "3xMFB-Q5"
    assert sink.of("HumanDecided")[0]["decision"]["kind"] == "override"
    assert any("unknown scheduled event kind" in e["message"] for e in sink.of("Error"))
    assert decision.round_results[1].rule_applied == "human" and decision.round_results[0].rule_applied == "nash"
    # a human choice is final (review fix): the negotiation ends with the overriding round, it does not drift
    # back to Nash and silently undo the user's choice
    decision, sink, _ = await run(events=events[:1], max_rounds=4)
    assert [r.rule_applied for r in decision.round_results] == ["nash", "human"]
    assert decision.rule == "human" and decision.design.topology_label == "3xMFB-Q5"
    assert sink.of("DesignDecided")[0]["decision"]["rule"] == "human"


async def test_step_failed_is_an_abstention():
    members = make_members(selectivity={"fail": {"propose"}}, kit={"fail": {"evaluate"}})
    decision, sink, _ = await run(members)
    r1 = decision.round_results[0]
    assert len(r1.proposals) == 3 and {p.agent for p in r1.proposals} == {"robustness", "headroom", "kit"}
    assert {e.agent for e in r1.evaluations} == {"selectivity", "robustness", "headroom"}
    errors = sink.of("Error")
    assert {(e["where"], e["agent"]) for e in errors} >= {("phase1.propose", "selectivity"), ("phase1.evaluate", "kit")}
    assert all("abstained" in e["message"] for e in errors)
    assert decision.design.topology_label == "2xMFB-Q3"


async def test_evidence_must_resolve_to_known_measurements():
    members = make_members(headroom={"evidence": "unknown"}, kit={"evidence": "mixed"})
    decision, sink, _ = await run(members)
    r1 = decision.round_results[0]
    assert "headroom" not in {e.agent for e in r1.evaluations}
    # SPEC 26 / review fix: one unknown id rejects the whole verdict (it is not kept with the bad id filtered out),
    # for any CouncilMember, not only CouncilAgent
    assert "kit" not in {e.agent for e in r1.evaluations}
    for agent, what in (("headroom", "not from its own tool calls (not-a-measurement)"), ("kit", "not-a-measurement")):
        rejected = [e for e in sink.of("Error") if e["where"] == "phase1.evaluate" and e["agent"] == agent and e["round"] == 1]
        assert len(rejected) == 4 and "abstention" in rejected[0]["message"] and rejected[0]["proposal_id"]
        assert what in rejected[0]["message"]


async def test_unknown_proposal_in_verdict_is_dropped():
    members = make_members()
    real_evaluate = members[2].evaluate

    async def evaluate(ctx):
        out = await real_evaluate(ctx)
        out.verdicts[0].proposal_id = "ghost"
        return out

    members[2].evaluate = evaluate  # type: ignore[method-assign]
    decision, sink, _ = await run(members)
    assert any("unknown proposal 'ghost'" in e["message"] for e in sink.of("Error"))
    assert len([e for e in decision.round_results[0].evaluations if e.agent == "headroom"]) == 3


async def test_build_failure_is_the_proposers_abstention():
    bad = [StageSpec(stage_id="tia", template="warp_drive")]
    members = make_members(kit={"propose_fn": lambda ctx: bad})
    decision, sink, _ = await run(members)
    assert "kit" not in {p.agent for p in decision.round_results[0].proposals}
    assert any(e["where"] == "phase1.build_design" and e["agent"] == "kit" for e in sink.of("Error"))


async def test_pause_and_resume_between_steps():
    control = AsyncioRunControl()
    control.pause()
    members = make_members()
    sink = FakeSink()
    seeds = await make_seeds()
    task = asyncio.create_task(
        run_phase1(
            load_requirement("beacon_2khz"), members, seeds, sink, FakeGate(),
            build_design=fake_build_design, monte_carlo=fake_monte_carlo, stores=make_stores(members), control=control,
        )
    )
    await asyncio.sleep(0.05)
    assert sink.kinds == ["PhaseStarted"] and control.paused and not task.done()
    control.resume()
    decision = await asyncio.wait_for(task, 5)
    assert decision.design.topology_label == "2xMFB-Q3" and not control.paused


async def test_inbox_constraint_override_and_stop():
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="add_constraint", payload={"patch": {"available_capacitors_f": [1e-8]}, "text": "10 nF only"}))
    inbox.push(HumanDecision(kind="override", payload={"agent": "kit"}, note="I like the single stage"))
    inbox.push(HumanDecision(kind="accept_fix", payload={}))  # nothing pending: ignored with an Error
    members = make_members()
    decision, sink, _ = await run(members, inbox=inbox)
    human = sink.of("HumanDecided")
    assert [h["decision"]["kind"] for h in human] == ["add_constraint", "override"]
    news = sink.of("NewInformation")
    assert news[0]["kind"] == "constraint" and news[0]["text"] == "10 nF only"
    assert sink.kinds.index("AgentReacted") < sink.kinds.index("ProposalSubmitted"), "the council reacts first"
    # the override is the human's choice: final, the negotiation ends with that round (review fix)
    assert not decision.stopped and decision.rule == "human" and decision.design.topology_label == "1xMFB-Q8+gain"
    assert len(decision.round_results) == 1 and sink.of("DesignDecided")[0]["decision"]["rule"] == "human"
    assert any("no escalation is pending" in e["message"] for e in sink.of("Error"))
    assert members[0].contexts["propose"][0].requirement.available_values.capacitors == [1e-8]
    assert decision.requirement.available_values.capacitors == [1e-8]

    # stop from the inbox while round 2 is being proposed: the run stops, nothing is decided
    inbox = QueueInbox()
    members = make_members()

    def propose_round2_then_stop(ctx):
        if ctx.round == 2:
            inbox.push(HumanDecision(kind="stop", payload={}))
        return stage_specs("2xMFB-Q3")

    members[1].propose_fn = propose_round2_then_stop
    decision, sink, _ = await run(members, inbox=inbox)
    assert [h["decision"]["kind"] for h in sink.of("HumanDecided")] == ["stop"]
    assert decision.stopped and decision.rule == "nash" and not sink.of("DesignDecided"), "stop ends the run"
    assert len(decision.round_results) == 1, "stopped at the boundary after round-2 proposals"


async def test_override_naming_nothing_is_ignored():
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="pick_design", payload={"proposal_id": "nope"}))
    decision, sink, _ = await run(inbox=inbox)
    assert decision.rule == "nash" and any("override names no proposal" in e["message"] for e in sink.of("Error"))


async def test_rate_limit_warning_lowers_concurrency_and_rejection_pauses():
    control = AsyncioRunControl(concurrency=4)
    members = make_members(selectivity={"fail": {"propose"}, "raise_": RateLimited("allowed_warning")})
    decision, sink, _ = await run(members, control=control)
    assert control.concurrency == 1
    limited = sink.of("RateLimited")
    assert limited and limited[0]["status"] == "allowed_warning" and limited[0]["agent"] == "selectivity"
    assert not sink.of("RunPaused")

    control = AsyncioRunControl()
    members = make_members(kit={"fail": {"evaluate"}, "raise_": RateLimited("rejected", reset_at="2026-10-09T12:00:00+00:00")})
    seeds = await make_seeds()
    sink = FakeSink()
    task = asyncio.create_task(
        run_phase1(
            load_requirement("beacon_2khz"), members, seeds, sink, FakeGate(),
            build_design=fake_build_design, monte_carlo=fake_monte_carlo, stores=make_stores(members), control=control,
        )
    )
    await asyncio.sleep(0.05)
    assert control.paused and sink.of("RunPaused") == [{"reason": "rate_limit", "reset_at": "2026-10-09T12:00:00+00:00"}]
    assert not task.done()
    members[3].fail = set()  # the window reset
    control.resume()
    decision = await asyncio.wait_for(task, 5)
    assert decision.design is not None
    # the rejected step was retried after the resume: kit's verdicts (and vetoes) are not lost
    assert {e.agent for e in decision.round_results[0].evaluations} == {"selectivity", "robustness", "headroom", "kit"}
    assert members[3].calls.count("evaluate") >= 2


PHASE1 = ("selectivity", "robustness", "headroom", "kit")


async def test_a_round_where_every_agent_abstains_offers_the_seeds_again():
    """Review fix: seeds used to be offered in round 1 only, so an outage in round 1 left every later round with
    nothing to propose or counter, and the run silently built the first seed."""
    from app.domain.errors import StepFailed
    from fakes import stage_specs_of

    def propose(ctx):
        if ctx.round == 1:
            raise StepFailed("the agent CLI is not logged in")
        return stage_specs_of(ctx.seeded_designs[-1]) if ctx.seeded_designs else stage_specs("2xMFB-Q3")

    members = make_members(**{r: {"propose_fn": propose} for r in PHASE1})
    seeds = await make_seeds()
    decision, sink, members = await run(members, max_rounds=3, seeds=seeds)
    r1, r2 = decision.round_results[:2]
    assert r1.proposals == [] and r1.rule_applied == "none" and len(r2.proposals) == 4
    ctxs = members[0].contexts["propose"]
    assert [d.id for d in ctxs[1].seeded_designs] == [d.id for d in seeds], "round 2 gets the seeds again"
    assert all(c.seeded_designs == [] for c in ctxs[2:]), "after a round with proposals, agents counter-propose"
    assert decision.rule != "none" and not sink.of("Escalated")
    assert not [e for e in sink.of("Error") if e["where"] == "phase1.decide"]


async def test_every_agent_abstaining_in_the_final_round_escalates_over_the_seeds():
    """SPEC 11 step 3 "if none survive ... if r == R_MAX -> ESCALATE", also when nobody proposed at all."""
    members = make_members(**{r: {"fail": {"propose"}} for r in PHASE1})
    decision, sink, members = await run(members, max_rounds=2)
    (esc,) = sink.of("Escalated")
    assert esc["kind"] == "pick_design" and "abstained" in esc["payload"]["text"]
    seeds = [p["proposal"] for p in sink.of("ProposalSubmitted")]
    assert [p["agent"] for p in seeds] == ["seed"] * 4 and all(p["round"] == 2 for p in seeds)
    assert esc["payload"]["pareto_ids"] == [p["id"] for p in seeds]
    assert decision.rule == "human" and decision.design.topology_label == seeds[0]["design"]["topology_label"]
    r2 = decision.round_results[1]
    assert r2.rule_applied == "human" and r2.chosen_id == seeds[0]["id"] and len(r2.proposals) == 4
    assert members[0].contexts["propose"][1].seeded_designs, "round 2 offered the seeds to the agents again"
    assert not [e for e in sink.of("Error") if e["where"] == "phase1.decide"], "no silent seed fallback"
    assert sink.kinds[-1] == "DesignDecided"

    # the human stops instead: nothing is decided
    members = make_members(**{r: {"fail": {"propose"}} for r in PHASE1})
    decision, sink, _ = await run(members, max_rounds=1, gate=FakeGate(HumanDecision(kind="stop", payload={})))
    assert decision.stopped and not sink.of("DesignDecided")

    # a constraint re-enters one more round, which gets the seeds again (and abstains again -> second card)
    members = make_members(**{r: {"fail": {"propose"}} for r in PHASE1})
    gate = FakeGate(HumanDecision(kind="add_constraint", payload={"min_rejection_db": 15}))
    decision, sink, members = await run(members, max_rounds=1, gate=gate)
    assert len(decision.round_results) == 2 and len(sink.of("Escalated")) == 2 and decision.rule == "human"
    assert members[0].contexts["propose"][1].seeded_designs


async def test_all_vetoed_in_the_final_round_escalates():
    veto_all = {"veto_fn": lambda d: "I veto everything"}
    members = make_members(selectivity=veto_all)
    decision, sink, _ = await run(members, max_rounds=1)
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "pick_design" and "vetoed" in esc[0]["payload"]["text"]
    assert len(esc[0]["payload"]["pareto_ids"]) == 4 and decision.rule == "human"
    assert decision.round_results[0].pareto_ids == []

    # the human says stop: the run stops, nothing is decided (no DesignDecided)
    members = make_members(selectivity=veto_all)
    decision, sink, _ = await run(members, max_rounds=1, gate=FakeGate(HumanDecision(kind="stop", payload={})))
    assert decision.stopped and decision.rule == "none" and not sink.of("DesignDecided")
    assert sink.kinds[-1] == "RoundResolved"

    # nobody stops, nothing survives and nothing is picked: the seed fallback says so, vetoed included
    members = make_members(selectivity=veto_all)
    decision, sink, _ = await run(members, max_rounds=1, gate=FakeGate(HumanDecision(kind="pick_design", payload={"proposal_id": "zz"})))
    assert decision.rule == "none" and decision.design.topology_label == "3xMFB-Q5" and not decision.stopped
    fallback = [e["message"] for e in sink.of("Error") if e["where"] == "phase1.decide"]
    assert fallback and "falling back to the first seeded design" in fallback[0] and "vetoed it" in fallback[0]

    # add_constraint re-enters one more round, after which the default pick applies
    members = make_members(selectivity=veto_all)
    gate = FakeGate(HumanDecision(kind="add_constraint", payload={"min_rejection_db": 15}))
    decision, sink, _ = await run(members, max_rounds=1, gate=gate)
    assert len(decision.round_results) == 2 and decision.rule == "human"
    assert sink.of("NewInformation")[0]["requirement"]["min_rejection_db"] == 15


async def test_no_proposals_at_all():
    members = make_members(**{r: {"fail": {"propose"}} for r in ("selectivity", "robustness", "headroom", "kit")})
    decision, sink, _ = await run(members, max_rounds=2)
    # review fix: the final round asks the human to pick a seed instead of falling back to the first one silently
    assert decision.round_results[0].rule_applied == "none" and decision.round_results[0].proposals == []
    assert decision.rule == "human" and decision.design.topology_label == "3xMFB-Q5"
    assert all(e["where"] == "phase1.propose" for e in sink.of("Error"))


async def test_status_quo_not_reproposed_uses_last_rounds_scores():
    members = make_members()

    first = {"selectivity": "3xMFB-Q5", "robustness": "2xMFB-Q3", "headroom": "2xMFB-stagger", "kit": "1xMFB-Q8+gain"}
    later = {"selectivity": "3xMFB-Q5", "robustness": "2xMFB-stagger", "headroom": "1xMFB-Q8+gain", "kit": "1xMFB-Q8+gain"}

    def wander(role):
        return lambda ctx: stage_specs((first if ctx.round == 1 else later)[role])

    for m in members:
        m.propose_fn = wander(m.role)
    decision, sink, _ = await run(members, max_rounds=4)
    labels = [next(p.design.topology_label for p in r.proposals if p.id == r.chosen_id) for r in decision.round_results]
    assert labels == ["2xMFB-Q3", "2xMFB-stagger", "2xMFB-stagger"], "round 2: the status quo was not re-proposed"
    assert [r.rule_applied for r in decision.round_results] == ["nash", "nash", "nash"]
    assert decision.design.topology_label == "2xMFB-stagger"


async def test_phase1_without_seeds_and_without_survivors_raises():
    from app.domain import ProtocolError

    members = make_members(selectivity={"veto_fn": lambda d: "no", "propose_fn": lambda ctx: stage_specs("2xMFB-Q3")})
    with pytest.raises(ProtocolError):
        await run(members, max_rounds=1, seeds=[], gate=FakeGate(HumanDecision(kind="stop", payload={})))


# --- review fixes ---------------------------------------------------------------------------------------------


async def test_builds_and_monte_carlo_use_the_amended_card():
    BUILT_WITH.clear()
    MC_WITH.clear()
    events = [
        ScheduledEvent(after_round=1, kind="constraint", payload={"available_capacitors_f": [1e-8]}, text="10 nF only"),
        ScheduledEvent(after_round=2, kind="monte_carlo"),
    ]
    decision, sink, _ = await run(events=events, max_rounds=3)
    round1 = BUILT_WITH[:4]
    later = BUILT_WITH[4:]
    assert all(c.available_values.capacitors != [1e-8] for c in round1)
    assert later and all(c.available_values.capacitors == [1e-8] for c in later)
    assert MC_WITH and all(c.available_values.capacitors == [1e-8] for c in MC_WITH)
    assert decision.requirement.available_values.capacitors == [1e-8]
    assert sink.of("DesignDecided")[0]["decision"]["requirement"]["available_values"]["capacitors"] == [1e-8]


class PushOnResolve(FakeSink):
    """A sink that lets a test act when a round resolves (the UI user reacting to RoundResolved)."""

    def __init__(self, on_resolve):
        super().__init__()
        self.on_resolve = on_resolve

    def emit(self, kind, payload):
        event = super().emit(kind, payload)
        if kind == "RoundResolved":
            self.on_resolve(event.payload["round_result"])
        return event


async def test_override_by_proposal_id_of_an_earlier_round():
    """Review case: the user overrules with the id of a round-1 proposal after seeing RoundResolved(1)."""
    inbox = QueueInbox()

    def overrule(result):
        if result["round"] == 1:
            kit = next(p for p in result["proposals"] if p["agent"] == "kit" and p["id"] != result["chosen_id"])
            inbox.push(HumanDecision(kind="override", payload={"proposal_id": kit["id"]}, note="build kit's"))

    decision, sink, _ = await run(inbox=inbox, sink=PushOnResolve(overrule), max_rounds=2)
    assert [r.rule_applied for r in decision.round_results] == ["nash", "human"]
    assert decision.design.topology_label == "1xMFB-Q8+gain" and decision.rule == "human"
    assert not any("names no proposal" in e["message"] for e in sink.of("Error"))

    # after the final round the override decides the outcome directly
    inbox = QueueInbox()
    decision, sink, _ = await run(inbox=inbox, sink=PushOnResolve(overrule), max_rounds=1)
    assert decision.rule == "human" and decision.design.topology_label == "1xMFB-Q8+gain"
    assert sink.of("HumanDecided")[0]["decision"]["kind"] == "override"
    assert sink.of("DesignDecided")[0]["decision"]["rule"] == "human"


async def test_inbox_constraint_after_the_final_proposals_adds_a_round_and_reactions():
    """Review case: max_rounds=1 and a constraint arrives while the round is being evaluated."""
    inbox = QueueInbox()
    members = make_members()
    real = members[0].evaluate

    async def evaluate_then_constrain(ctx):
        inbox.push(HumanDecision(kind="add_constraint", payload={"min_rejection_db": 15}))
        return await real(ctx)

    members[0].evaluate = evaluate_then_constrain  # type: ignore[method-assign]
    decision, sink, _ = await run(members, inbox=inbox, max_rounds=1)
    assert len(decision.round_results) == 2, "the round scored under the old card gets a successor"
    assert sink.count("AgentReacted") >= 4
    assert decision.requirement.min_rejection_db == 15


async def test_constraint_pushed_when_the_last_round_resolves_is_applied():
    inbox = QueueInbox()

    def constrain(result):
        if result["round"] == 1:
            inbox.push(HumanDecision(kind="add_constraint", payload={"min_rejection_db": 12}))

    decision, sink, _ = await run(inbox=inbox, sink=PushOnResolve(constrain), max_rounds=1)
    assert len(inbox) == 0 and len(decision.round_results) == 2
    assert sink.of("NewInformation")[0]["requirement"]["min_rejection_db"] == 12


async def test_add_constraint_on_an_early_tie_does_not_exceed_r_max():
    """Review case: a tie in round 1 answered with add_constraint must not grow the round budget past R_MAX
    (the next round exists already); only a constraint in the final round adds one."""
    from app.protocol.interfaces import NoopInbox, NoopRunControl
    from app.protocol.phase1 import Phase1
    from test_escalations import symmetric_council

    constraint = HumanDecision(kind="add_constraint", payload={"patch": {"min_rejection_db": 15}})
    members = symmetric_council()
    sink = FakeSink()
    phase = Phase1(
        load_requirement("beacon_2khz"), members, await make_seeds(), sink, FakeGate(constraint),
        build_design=fake_build_design, monte_carlo=fake_monte_carlo, stores=make_stores(members),
        scheduled_events=[], credibility={}, max_rounds=4, mc_samples=10, control=NoopRunControl(), inbox=NoopInbox(),
    )
    decision = await phase.run()
    assert phase.rounds_allowed == 4 and not phase.extended and len(decision.round_results) <= 4
    assert len(decision.round_results) >= 2 and sink.count("AgentReacted") >= 4


async def test_scripted_override_gets_reactions():
    events = [ScheduledEvent(after_round=1, kind="human_override", payload={"agent": "selectivity"}, text="Judge insists.")]
    decision, sink, _ = await run(events=events, max_rounds=2)
    news = sink.of("NewInformation")
    assert news[0]["kind"] == "human_override" and sink.count("AgentReacted") == 4


async def test_dominant_choices():
    """SPEC 11.5a: a single Pareto proposal, and a proposal that weakly dominates all others."""
    picks = {"selectivity": "3xMFB-Q5", "robustness": "2xMFB-Q3", "headroom": "2xMFB-stagger", "kit": "1xMFB-Q8+gain"}

    def council(score_fn):
        return make_members(
            **{
                role: {"score_fn": score_fn, "veto_fn": lambda d: None, "propose_fn": (lambda t: lambda ctx: stage_specs(t))(topo)}
                for role, topo in picks.items()
            }
        )

    decision, _, _ = await run(council(lambda d: 0.9 if d.topology_label == "2xMFB-Q3" else 0.3), max_rounds=1)
    r1 = decision.round_results[0]
    assert decision.rule == "dominant" and decision.design.topology_label == "2xMFB-Q3"
    assert r1.pareto_ids == [r1.chosen_id] and len(r1.proposals) == 4

    # identical score vectors on four different designs: each weakly dominates the others, which is a tie,
    # not a dominant design (review fix): Nash ties too and the human is asked
    gate = FakeGate()
    decision, sink, _ = await run(council(lambda d: 0.5), max_rounds=1, gate=gate)
    r1 = decision.round_results[0]
    assert [k for k, _ in gate.asks] == ["pick_design"] and len(gate.asks[0][1]["pareto_ids"]) == 4
    assert decision.rule == "human" and len(r1.pareto_ids) == 4 and r1.chosen_id == gate.asks[0][1]["pareto_ids"][0]

    # ... but the same design proposed twice with the same scores is one design: dominant, first in order
    same = {"selectivity": "2xMFB-Q3", "robustness": "2xMFB-Q3", "headroom": "2xMFB-stagger", "kit": "1xMFB-Q8+gain"}
    members = make_members(
        **{
            role: {
                "score_fn": lambda d: 0.9 if d.topology_label == "2xMFB-Q3" else 0.3,
                "veto_fn": lambda d: None,
                "propose_fn": (lambda t: lambda ctx: stage_specs(t))(topo),
            }
            for role, topo in same.items()
        }
    )
    gate = FakeGate()
    decision, _, _ = await run(members, max_rounds=1, gate=gate)
    r1 = decision.round_results[0]
    assert decision.rule == "dominant" and not gate.asks and len(r1.pareto_ids) == 2
    assert r1.chosen_id == r1.proposals[0].id


async def test_bad_credibility_is_clamped():
    cred = {"selectivity": -3.0, "robustness": float("nan"), "headroom": 9.0}
    await run(credibility=cred, max_rounds=1)
    assert cred["selectivity"] == 0.5 and cred["robustness"] == 1.0 and cred["headroom"] == 2.0 and cred["kit"] == 1.0


# --- review round 2 ------------------------------------------------------------------------------------------


async def test_unknown_template_with_the_real_compiler_is_an_abstention():
    """Review case: app.circuits.compiler.design_from_specs raises KeyError for a template that does not exist;
    phase 1 used to crash on it instead of logging the proposer's abstention."""
    from app.circuits.compiler import design_from_specs
    from app.circuits.seeds import seed_specs, seeded_designs

    req = load_requirement("beacon_2khz")

    async def real_build(stages, requirement):
        return await asyncio.to_thread(design_from_specs, stages, requirement)

    bad = [
        StageSpec(stage_id="tia", template="tia", params={"rf": 1e5}),
        StageSpec(stage_id="bpf1", template="sallen_key_bpf", params={"f0": 2000.0, "Q": 5.0, "gain": 2.0}),
    ]
    def seed_of(label):
        return lambda ctx: seed_specs(ctx.requirement, label)

    picks = {"selectivity": "3xMFB-Q5", "robustness": "2xMFB-stagger", "headroom": "2xMFB-Q3"}
    members = make_members(kit={"propose_fn": lambda ctx: bad}, **{role: {"propose_fn": seed_of(t)} for role, t in picks.items()})
    decision, sink, _ = await run(members, seeds=seeded_designs(req), build_design=real_build, max_rounds=1)
    errors = [e for e in sink.of("Error") if e["where"] == "phase1.build_design"]
    assert len(errors) == 1 and errors[0]["agent"] == "kit" and "sallen_key_bpf" in errors[0]["message"]
    assert "kit" not in {p.agent for p in decision.round_results[0].proposals} and len(decision.round_results[0].proposals) == 3
    assert sink.of("DesignDecided")


async def test_propose_out_design_id_is_the_proposal_and_built_designs_are_registered():
    """Review case: ProposeOut.design_id (the compiled design the agent simulated) was never read; every
    proposal was rebuilt under a new id the tool surface did not know."""
    from app.domain.steps import ProposeOut
    from app.spice.toolsurface import DesignRegistry
    from fakes import stage_specs_of

    registry = DesignRegistry()
    compiled = await fake_build_design(stage_specs("3xMFB-Q5"))
    registry.register(compiled)
    elsewhere = await fake_build_design(stage_specs("2xMFB-Q3"))
    registry.register(elsewhere)
    members = make_members()

    async def own_design(ctx):
        return ProposeOut(stages=stage_specs_of(compiled), rationale="the one I simulated", design_id=compiled.id)

    async def wrong_design(ctx):  # names a design that is not what it proposes
        return ProposeOut(stages=stage_specs("2xMFB-stagger"), rationale="mixed up", design_id=elsewhere.id)

    async def ghost_design(ctx):
        return ProposeOut(stages=stage_specs("2xMFB-Q3"), rationale="never compiled", design_id="nope")

    members[0].propose, members[1].propose, members[2].propose = own_design, wrong_design, ghost_design  # type: ignore[method-assign]
    seeds = await make_seeds()
    decision, sink, _ = await run(members, seeds=seeds, designs=registry, max_rounds=1)
    by_agent = {p.agent: p for p in decision.round_results[0].proposals}
    assert by_agent["selectivity"].design.id == compiled.id, "the agent's compiled design is the proposal"
    assert by_agent["robustness"].design.id != elsewhere.id and by_agent["robustness"].design.topology_label == "2xMFB-stagger"
    assert by_agent["headroom"].design.id != "nope"
    for proposal in by_agent.values():
        assert proposal.design.id in registry, "evaluators can simulate every proposal by its id"
    assert all(seed.id in registry for seed in seeds)
    messages = [e["message"] for e in sink.of("Error") if e["where"] == "phase1.design_id"]
    assert any("does not match its proposed stages" in m for m in messages) and any("unknown design 'nope'" in m for m in messages)
