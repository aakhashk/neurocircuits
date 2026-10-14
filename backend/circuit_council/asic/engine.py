"""The ASIC council: parallel proposals/reviews, deterministic negotiation and real signoff."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

from circuit_council.agents.roster import agent_ids
from circuit_council.agents.tools import StepScope
from circuit_council.asic.backend import asic_backend
from circuit_council.asic.models import AsicBrief, AsicProposal, AsicReview, AsicState, ToolEvidence
from circuit_council.asic.runner import DOCKER_REQUIRED_MESSAGE, DockerAsicRunner, DockerUnavailable
from circuit_council.asic.tools import AsicTools
from circuit_council.config import Settings, get_settings
from circuit_council.council.bargaining import disagreement_point, nash_choice, pareto_front
from circuit_council.council.engine import RunControl
from circuit_council.council.gates import AutoGate
from circuit_council.domain.ids import new_id
from circuit_council.domain.state import RunState, fold
from circuit_council.domain.tools import StepBudget
from circuit_council.fabric import MODERATOR, CouncilFabric


class AsicEngine:
    def __init__(self, request: str, sink: Any, run_dir: Path, *, settings: Settings | None = None,
                 backend=None, agents: int | list[str] | None = None, models: dict[str, str] | None = None,
                 gate=None, control: RunControl | None = None, max_rounds: int | None = None,
                 max_fix_rounds: int | None = None, build_report: bool = False, pdf: bool = True,
                 clock_period_ns: float | None = None, runner=None):
        self.settings = settings or get_settings()
        self.request, self.sink, self.run_dir = request, sink, Path(run_dir)
        self.run_id = sink.run_id
        self.agent_ids = agents if isinstance(agents, list) else agent_ids(agents or self.settings.agents)
        self.models = dict(models or {})
        self.backend = backend or asic_backend(self.settings, models=self.models)
        self.gate, self.control = gate or AutoGate(), control or RunControl()
        if getattr(self.gate, "control", False) is None:
            self.gate.control = self.control
        self.max_rounds = max_rounds or self.settings.max_rounds
        self.max_fix_rounds = self.settings.max_fix_rounds if max_fix_rounds is None else max_fix_rounds
        self.build_report, self.pdf = build_report, pdf
        self.clock_period_ns = clock_period_ns
        self.fabric = CouncilFabric(settings=self.settings)
        self.runner = runner or DockerAsicRunner(self.settings, self.run_dir / "artifacts" / "asic", self._progress)
        self.data = AsicState(pdk=self.settings.asic_pdk, image=self.settings.asic_image)
        self._llm = asyncio.Semaphore(self.settings.llm_max_concurrency)
        self._tried: set[tuple[str, float, float]] = set()

    def state(self) -> RunState:
        return fold(self.run_id, self.sink.read())

    def _save(self):
        self.sink.emit("AsicUpdated", {"asic": self.data.model_dump(mode="json")})

    def _progress(self, line: str):
        self.sink.emit("AsicProgress", {"text": line})

    def _say(self, agent: str, kind: str, text: str, phase="design", rnd=0):
        self.sink.emit("Statement", {"statement": {"phase": phase, "round": rnd, "agent": agent, "kind": kind, "text": text}})

    async def _tracked(self, coro):
        task = asyncio.create_task(coro)
        self.control.track([task])
        try:
            return await task
        finally:
            self.control.untrack([task])

    async def _step(self, agent: str, step: str, model, context: dict[str, Any], phase: str, rnd: int):
        tools = AsicTools(self.runner, self.data.brief)
        budget = StepBudget(max_tool_calls=self.settings.tool_calls_per_step, max_turns=self.settings.agent_sdk_max_turns)
        tools.begin_step(StepScope(agent=agent, phase=phase, round=rnd, budget=budget))
        self.sink.emit("StepStarted", {"agent": agent, "step": step, "phase": phase, "round": rnd})
        try:
            async with self._llm:
                result = await asyncio.wait_for(self.backend.run_step(agent, json.dumps({"step": step, "source_only": self.data.source_only, **context}), model, tools, budget,
                                                                     purpose="intake" if step == "intake" else "agent"), self.settings.step_timeout_s)
            self.sink.emit("LLMCall", {"agent": agent, "phase": phase, "round": rnd, "backend": result.backend or self.backend.name,
                                       "model_name": result.model_name, **result.usage.model_dump(), "latency_ms": result.latency_ms,
                                       "tool_call_count": len(tools.records)})
            return model.model_validate(result.output.model_dump())
        except Exception as exc:
            self.sink.emit("LLMCall", {"agent": agent, "phase": phase, "round": rnd, "failed": True, "backend": self.backend.name, "model_name": self.models.get(agent, self.settings.model)})
            self.sink.emit("Error", {"where": f"{agent} {step}", "message": f"{type(exc).__name__}: {exc}", "fatal": False})
            return None
        finally:
            tools.end_step()
            self.data.evidence.update(tools.evidence)
            for rec in tools.records:
                self.sink.emit("ToolCall", rec.model_dump(mode="json"))

    async def _parallel(self, coros):
        tasks = [asyncio.create_task(c) for c in coros]
        self.control.track(tasks)
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            if self.control.stop_requested:
                raise asyncio.CancelledError
            return results
        finally:
            self.control.untrack(tasks)

    async def run(self) -> RunState:
        self.sink.acquire()
        opened = False
        try:
            self._save()
            self.sink.emit("PhaseStarted", {"phase": "brief", "round": 0})
            try:
                await self._tracked(self.runner.prepare())
            except DockerUnavailable as exc:
                self.runner.source_only = self.data.source_only = True
                self._progress(DOCKER_REQUIRED_MESSAGE)
                self._say("moderator", "system", DOCKER_REQUIRED_MESSAGE, "brief")
                self._say("moderator", "system", str(exc), "brief")
                self._save()
            info = await self._tracked(self.fabric.open(self.run_id, self.agent_ids, self.run_dir / "fabric.jsonl"))
            opened = True
            self.sink.emit("FabricOpened", info)
            brief = await self._tracked(self._step("intake", "intake", AsicBrief, {"request": self.request, "default_clock_period_ns": self.settings.asic_clock_period_ns}, "brief", 0))
            if brief is None:
                raise RuntimeError("No ASIC brief was produced")
            if brief.questions:
                answers = await self._tracked(self.gate.ask("answer_questions", {"questions": [q.model_dump(mode="json") for q in brief.questions]}))
                revised = await self._tracked(self._step("intake", "intake", AsicBrief, {"request": self.request, "draft": brief.model_dump(mode="json"), "answers": answers}, "brief", 0))
                if revised is None:
                    raise RuntimeError("The ASIC brief could not apply the answers")
                brief = revised.model_copy(update={"questions": []})
            if self.clock_period_ns is not None:
                brief = brief.model_copy(update={"clock_period_ns": self.clock_period_ns})
            self.data.brief = brief
            self._save()
            await self.fabric.publish(MODERATOR, "control", {"brief": brief.model_dump(mode="json")}, phase="brief")
            if not brief.feasible:
                self.sink.emit("Unresolved", {"summary": brief.infeasible_reason or "The digital ASIC flow cannot implement this request."})
            elif self.data.source_only:
                await self._generate_sources()
            else:
                await self._design()
        except asyncio.CancelledError:
            self.sink.emit("RunStopped", {"summary": "ASIC run stopped; active tool containers were cancelled."})
        except Exception as exc:
            self.sink.emit("Error", {"where": "asic", "message": f"{type(exc).__name__}: {exc}", "fatal": True})
        finally:
            if opened:
                with contextlib.suppress(Exception):
                    await self.fabric.publish(MODERATOR, "control", {"event": "session_close"}, phase="session")
                    await self.fabric.drain_all()
                self.sink.emit("FabricClosed", {"stats": self.fabric.stats()})
            await self.fabric.close()
            self._save()
            try:
                if self.build_report and not self.control.stop_requested:
                    from circuit_council.asic.report import build_asic_report
                    payload = await asyncio.to_thread(build_asic_report, self.state(), self.run_dir, self.pdf)
                    self.sink.emit("ReportBuilt", payload)
            except Exception as exc:
                self.sink.emit("Error", {"where": "report", "message": str(exc), "fatal": False})
            finally:
                self.sink.release()
        return self.state()

    async def _generate_sources(self):
        brief = self.data.brief
        assert brief is not None
        self.sink.emit("PhaseStarted", {"phase": "design", "round": 1})
        context = {"request": self.request, "brief": brief.model_dump(mode="json"), "feedback": [], "previous_decisions": [], "previous_proposals": []}
        outputs = await self._parallel([self._step(a, "propose", AsicProposal, context, "design", 1) for a in self.agent_ids])
        generated = 0
        for agent, out in zip(self.agent_ids, outputs, strict=True):
            if not isinstance(out, AsicProposal):
                continue
            proposal = out.model_copy(update={"id": new_id()})
            self.data.proposals[proposal.id], self.data.authors[proposal.id] = proposal, agent
            proof = await self._tracked(self.runner.verify(brief, proposal.rtl))
            self.data.evidence[proof.id] = proof
            if proof.stage == "source":
                generated += 1
                self._say(agent, "propose", f"{proposal.label}: unverified design.sv and tb.sv saved in {proof.directory}", "design", 1)
            await self.fabric.publish(agent, "proposal", {"proposal": proposal.model_dump(mode="json"), "evidence": proof.model_dump(mode="json")}, phase="design", round=1)
        self._save()
        self.sink.emit("Unresolved", {"summary": f"Generated {generated} unverified RTL candidate(s). {DOCKER_REQUIRED_MESSAGE} Sources: {self.runner.root}"})

    async def _design(self):
        brief = self.data.brief
        assert brief is not None
        feedback: list[dict[str, Any]] = []
        for index in range(self.max_rounds + self.max_fix_rounds):
            phase = "design" if index < self.max_rounds else "fix"
            rnd = index + 1 if phase == "design" else index - self.max_rounds + 1
            self.sink.emit("PhaseStarted", {"phase": phase, "round": rnd})
            step = "propose" if phase == "design" else "fix"
            context = {"request": self.request, "brief": brief.model_dump(mode="json"), "feedback": feedback, "previous_decisions": self.data.decisions,
                       "previous_proposals": [p.model_dump(mode="json") for p in self.data.proposals.values()]}
            outs = await self._parallel([self._step(a, step, AsicProposal, context, phase, rnd) for a in self.agent_ids])
            proposals: dict[str, AsicProposal] = {}
            for agent, out in zip(self.agent_ids, outs, strict=True):
                if isinstance(out, AsicProposal):
                    # IDs and paths always belong to the engine, not a model's supplied identifier.
                    out = out.model_copy(update={"id": new_id()})
                    proposals[agent] = out
                    self.data.proposals[out.id], self.data.authors[out.id] = out, agent
                    self._say(agent, step, f"{out.label}: {out.rationale}" + (f" Changes: {out.changes}" if out.changes else ""), phase, rnd)
            if not proposals:
                feedback.append({"error": "All designers abstained; no RTL proposal was produced."})
                continue
            checked = await self._parallel([self.runner.verify(brief, p.rtl) for p in proposals.values()])
            views = {}
            for (agent, proposal), proof in zip(proposals.items(), checked, strict=True):
                if not isinstance(proof, ToolEvidence):
                    proof = ToolEvidence(rtl_hash=proposal.rtl_hash, stage="rtl", errors=[str(proof)])
                self.data.evidence[proof.id] = proof
                views[agent] = {"proposal": proposal.model_dump(mode="json"), "evidence": proof.model_dump(mode="json")}
                await self.fabric.publish(agent, "proposal" if phase == "design" else "fix", views[agent], phase=phase, round=rnd)
            self._save()
            senders = list(views)
            inboxes = await self._parallel([self.fabric.inbox(a, "proposal" if phase == "design" else "fix", phase=phase, round=rnd, expected_senders=senders) for a in self.agent_ids])
            contexts = []
            for agent, inbox in zip(self.agent_ids, inboxes, strict=True):
                received = [e.payload for e in inbox] if isinstance(inbox, list) else []
                if agent in views:
                    received += [views[agent]]
                contexts.append({"brief": brief.model_dump(mode="json"), "proposals": received})
            reviews = await self._parallel([self._step(a, "review", AsicReview, ctx, phase, rnd) for a, ctx in zip(self.agent_ids, contexts, strict=True)])
            scores, vetoed = {}, set()
            by_id = {p.id: p for p in proposals.values()}
            for agent, review, ctx in zip(self.agent_ids, reviews, contexts, strict=True):
                if not isinstance(review, AsicReview):
                    continue
                allowed = {p["proposal"]["id"]: p["evidence"]["id"] for p in ctx["proposals"]}
                accepted = []
                seen = set()
                for verdict in review.verdicts:
                    pid = verdict.proposal_id
                    if pid not in allowed or pid in seen or allowed[pid] not in verdict.evidence_ids or not set(verdict.evidence_ids) <= self.data.evidence.keys():
                        self._say(agent, "system", f"Ignored unsupported or duplicate verdict for {pid}.", phase, rnd)
                        continue
                    seen.add(pid)
                    scores.setdefault(agent, {})[pid] = verdict.score
                    if verdict.hard_fail:
                        vetoed.add(pid)
                    accepted.append(verdict.model_dump(mode="json"))
                    self._say(agent, "evaluate", f"{by_id[pid].label}: {verdict.argument}" + (f" Suggested fix: {verdict.suggestion}" if verdict.suggestion else ""), phase, rnd)
                self.data.reviews.append({"agent": agent, "phase": phase, "round": rnd, "verdicts": accepted})
                await self.fabric.publish(agent, "evaluation", {"verdicts": accepted}, phase=phase, round=rnd)
            survivors = [p.id for a, p in proposals.items() if views[a]["evidence"]["passed"] and p.id not in vetoed and
                         sum(p.id in row for row in scores.values()) >= 2 and (p.rtl_hash, p.core_utilization, p.placement_density) not in self._tried]
            feedback = [{"proposal": v["proposal"], "diagnostics": v["evidence"]["errors"]} for v in views.values() if not v["evidence"]["passed"]]
            if not survivors:
                feedback.append({"error": "No new RTL implementation survived measured checks and at least two evidence-backed reviews.", "reviews": self.data.reviews[-len(self.agent_ids):]})
                self._save()
                continue
            front = pareto_front(scores, survivors)
            chosen, products = nash_choice(scores, front, disagreement_point(scores, None), {a: 1.0 for a in scores})
            decision = {"phase": phase, "round": rnd, "chosen_id": chosen, "pareto_ids": front, "nash_products": products, "rule": "nash", "vetoed": sorted(vetoed)}
            self.data.decisions.append(decision)
            await self.fabric.publish(MODERATOR, "decision", decision, phase=phase, round=rnd)
            for agent, row in scores.items():
                preferred = max(survivors, key=lambda pid: row.get(pid, 0))
                if row.get(preferred, 0) > row.get(chosen, 0) + 0.1:
                    text = f"I prefer {by_id[preferred].label}; its measured evidence supports a higher score than the selected design."
                    await self.fabric.publish(agent, "dissent", {"preferred_id": preferred, "chosen_id": chosen, "text": text}, phase=phase, round=rnd)
                    self._say(agent, "dissent", text, phase, rnd)
            self._say("moderator", "decision", f"Nash bargaining selected {by_id[chosen].label}; starting physical verification.", phase, rnd)
            self._save()
            proposal = by_id[chosen]
            self._tried.add((proposal.rtl_hash, proposal.core_utilization, proposal.placement_density))
            self.sink.emit("PhaseStarted", {"phase": "verify", "round": rnd})
            physical = await self._tracked(self.runner.harden(brief, proposal))
            self.data.evidence[physical.id] = physical
            self.data.final_proposal_id, self.data.final_evidence_id = chosen, physical.id
            await self.fabric.publish(MODERATOR, "verification", physical.model_dump(mode="json"), phase="verify", round=rnd)
            self._save()
            if physical.passed:
                self.sink.emit("Resolved", {"summary": f"{proposal.label}: RTL verification and LibreLane signoff passed. GDS: {physical.gds_path}"})
                return
            feedback.append({"physical_verification": physical.model_dump(mode="json"), "chosen_proposal": proposal.model_dump(mode="json")})
        self.sink.emit("Unresolved", {"summary": "ASIC checks remain unresolved after the design/fix budget. Diagnostics and candidate RTL are preserved in the run folder."})
