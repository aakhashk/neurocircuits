"""The web pages (NiceGUI). Deliberately plain: grey borders, a few badges, no decoration."""

from __future__ import annotations

import html as html_lib
from pathlib import Path
from typing import Any

from nicegui import ui

from circuit_council.agents.roster import MAX_AGENTS, MIN_AGENTS, display_name
from circuit_council.agents.roster import color as agent_color
from circuit_council.domain.brief import fmt_si
from circuit_council.domain.state import RunState
from circuit_council.report.svgsafe import read_safe_svg
from circuit_council.service import RunService

EXAMPLES = [
    "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal",
    "Blink an LED at 2 Hz from a 9 V supply",
    "Audio amplifier with gain 10 for a 100 mVpp 1 kHz signal",
    "High-pass filter at 100 Hz for a 1 Vpp signal",
]
PHASES = [("brief", "Brief"), ("design", "Design"), ("verify", "Verify"), ("fix", "Fix"), ("report", "Report")]
STATUS_TEXT = {
    "created": "starting", "intake": "writing the brief", "awaiting_human": "waiting for you", "designing": "council designing",
    "verifying": "verifying on the simulator", "fixing": "fixing", "resolved": "resolved", "unresolved": "unresolved",
    "failed": "failed", "stopped": "stopped", "interrupted": "interrupted (its process ended)",
}  # fmt: skip

_service: RunService | None = None


def svc() -> RunService:
    assert _service is not None
    return _service


def register(service: RunService) -> None:
    global _service
    _service = service


# --- small helpers ----------------------------------------------------------------------------------------


def header(title: str, subtitle: str = "") -> None:
    with ui.row().classes("w-full items-baseline justify-between border-b pb-2 mb-3"):
        with ui.row().classes("items-baseline gap-3"):
            ui.link("Circuit Council", "/").classes("text-xl font-semibold text-black no-underline")
            if subtitle:
                ui.label(subtitle).classes("text-sm text-gray-600")
        ui.label(title).classes("text-sm text-gray-600")


def badge(text: str, kind: str = "") -> None:
    colors = {"pass": "bg-green-100 text-green-900 border-green-300", "fail": "bg-red-100 text-red-900 border-red-300", "": "bg-gray-100 text-gray-800 border-gray-300"}
    ui.label(text).classes(f"text-xs px-2 py-0.5 border rounded {colors.get(kind, colors[''])}")


def check_table(rows: list[Any]) -> None:
    cols = [
        {"name": "name", "label": "Check", "field": "name", "align": "left"},
        {"name": "where", "label": "Where", "field": "where", "align": "left"},
        {"name": "measured", "label": "Measured", "field": "measured", "align": "left"},
        {"name": "target", "label": "Target", "field": "target", "align": "left"},
        {"name": "result", "label": "Result", "field": "result", "align": "left"},
    ]
    data = [
        {
            "name": r.name + ("" if r.hard else " (soft)"), "where": r.where, "measured": r.measured_text(),
            "target": r.target, "result": "pass" if r.passed else ("FAIL" if r.passed is False else f"not measured: {r.detail}"),
        }
        for r in rows
    ]  # fmt: skip
    ui.table(columns=cols, rows=data).props("dense flat bordered").classes("w-full text-sm")


def svg_box(path: str | None, max_width: str = "420px") -> None:
    svg = read_safe_svg(path)  # model-written code drew it: only plain drawing elements survive
    if svg:
        ui.html(f'<div style="max-width:{max_width};overflow:auto">{svg}</div>', sanitize=False)
        return
    ui.label("no schematic").classes("text-xs text-gray-500")


def persona_chip(agent: str) -> None:
    name = display_name(agent)
    color = agent_color(agent)
    with ui.row().classes("items-center gap-1"):
        ui.html(f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{color}"></span>', sanitize=False)
        ui.label(name).classes("text-sm font-medium")


def pre(text: str) -> None:
    ui.html(f'<pre style="font-size:12px;background:#f7f7f7;border:1px solid #e3e3e3;padding:8px;overflow:auto;white-space:pre">{html_lib.escape(text)}</pre>', sanitize=False)


# --- pages ----------------------------------------------------------------------------------------------------


@ui.page("/")
def home_page() -> None:
    s = svc()
    settings = s.settings
    powered = "Powered by Claude" if settings.llm_backend == "agent_sdk" else f"backend: {settings.llm_backend}"
    header("design and debug circuits with a council of agents", powered)
    with ui.column().classes("w-full max-w-5xl mx-auto gap-4"):
        with ui.card().props("flat bordered").classes("w-full"):
            ui.label("Describe the circuit you want").classes("font-medium")
            request = ui.textarea(placeholder="e.g. a 1 kHz low-pass filter for a 1 Vpp audio signal, 9 V supply").props("outlined autogrow").classes("w-full")
            with ui.row().classes("gap-2 flex-wrap"):
                ui.label("Examples:").classes("text-sm text-gray-600")
                for ex in EXAMPLES:
                    ui.button(ex, on_click=lambda e, ex=ex: request.set_value(ex)).props("flat dense no-caps size=sm")
            with ui.row().classes("items-end gap-6 flex-wrap"):
                agents = ui.number("Agents", value=settings.agents, min=MIN_AGENTS, max=MAX_AGENTS, step=1).props("outlined dense").classes("w-28")
                model = ui.input("Model", value=settings.model, placeholder="sonnet, opus, haiku ...").props("outlined dense").classes("w-56")
                rounds = ui.number("Design rounds", value=settings.max_rounds, min=1, max=4, step=1).props("outlined dense").classes("w-32")
                fixes = ui.number("Fix rounds", value=settings.max_fix_rounds, min=0, max=4, step=1).props("outlined dense").classes("w-32")
            with ui.row().classes("items-center gap-3"):

                def start() -> None:
                    text = (request.value or "").strip()
                    if len(text) < 5:
                        ui.notify("Describe the circuit first.", type="warning")
                        return
                    run_id = s.start(text, int(agents.value or 3), int(rounds.value or 2), int(fixes.value or 0), model=(model.value or "").strip() or None)
                    ui.navigate.to(f"/run/{run_id}")

                ui.button("Start the council", on_click=start).props("no-caps unelevated color=black")
                ui.label(f"backend {settings.llm_backend}, model {settings.model}, ngspice {'found' if settings.ngspice() else 'MISSING'}").classes("text-xs text-gray-500")
        with ui.card().props("flat bordered").classes("w-full"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Past runs").classes("font-medium")
                ui.button("Refresh", on_click=lambda: runs_table.refresh()).props("flat dense no-caps size=sm")

            @ui.refreshable
            def runs_table() -> None:
                rows = s.list_runs()
                if not rows:
                    ui.label("No runs yet.").classes("text-sm text-gray-500")
                    return
                cols = [
                    {"name": "when", "label": "When", "field": "when", "align": "left"},
                    {"name": "title", "label": "Circuit", "field": "title", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "model", "label": "Model", "field": "model", "align": "left"},
                ]
                data = [{"id": r.run_id, "when": (r.created_at or "")[:16].replace("T", " "), "title": r.title, "status": STATUS_TEXT.get(r.status, r.status), "model": r.model} for r in rows[:30]]
                t = ui.table(columns=cols, rows=data, row_key="id").props("dense flat bordered").classes("w-full text-sm cursor-pointer")
                t.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))

            runs_table()


@ui.page("/run/{run_id}")
def run_page(run_id: str) -> None:
    s = svc()
    if not s.exists(run_id):
        header("unknown run")
        ui.label("No such run.")
        return
    st0 = s.state(run_id)
    header(f"run {run_id[-6:]}", "Powered by Claude" if st0.backend == "agent_sdk" else f"backend: {st0.backend}")
    seen = {"seq": -1}

    @ui.refreshable
    def body() -> None:
        st = s.state(run_id)
        seen["seq"] = st.last_seq
        with ui.column().classes("w-full max-w-5xl mx-auto gap-3"):
            top_bar(st, s)
            brief_section(st, s)
            rounds_section(st, "design", "The council designs")
            verification_section(st)
            rounds_section(st, "fix", "Fix rounds")
            final_section(st)
            transcript_section(st)

    def tick() -> None:
        if s.state(run_id).last_seq != seen["seq"]:
            body.refresh()

    body()
    ui.timer(1.0, tick)


def top_bar(st: RunState, s: RunService) -> None:
    with ui.card().props("flat bordered").classes("w-full"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label(st.brief.title if st.brief else st.request[:80]).classes("text-lg font-medium")
                ui.label(st.request).classes("text-sm text-gray-600")
            with ui.row().classes("items-center gap-2"):
                kind = "pass" if st.status == "resolved" else ("fail" if st.status in ("unresolved", "failed") else "")
                badge(STATUS_TEXT.get(st.status, st.status), kind)
                if st.report_path:
                    ui.button("Open report", on_click=lambda: ui.navigate.to(f"/api/runs/{st.run_id}/report", new_tab=True)).props("outline no-caps dense")
                    ui.button("Debate page", on_click=lambda: ui.navigate.to(f"/api/runs/{st.run_id}/debate", new_tab=True)).props("flat no-caps dense")
                if s.is_running(st.run_id):
                    ui.button("Stop", on_click=lambda: (s.stop(st.run_id), ui.notify("Stopping after the current step."))).props("outline no-caps dense color=red")
        with ui.row().classes("gap-1 items-center mt-2"):
            for i, (pid, label) in enumerate(PHASES):
                cls = "text-sm px-2 py-0.5 border rounded " + ("bg-black text-white border-black" if st.phase == pid else "text-gray-600 border-gray-300")
                ui.label(f"{i + 1}. {label}").classes(cls)
            if st.round and st.phase in ("design", "fix"):
                ui.label(f"round {st.round}").classes("text-sm text-gray-600 ml-2")
        if st.outcome:
            ui.label(st.outcome).classes("text-sm mt-1")
        if st.paper_dir:
            ui.label(f"Report folder: {st.paper_dir}").classes("text-xs text-gray-600")
        if st.active and not st.done:
            with ui.row().classes("gap-1 mt-1 flex-wrap"):
                for agent, step in st.active.items():
                    badge(f"{display_name(agent)}: {step}...")
        ui.label(f"{st.llm.calls} model calls, {st.sims.runs} simulations ({st.sims.cached} cached)" + (f", {len(st.errors)} problems" if st.errors else "")).classes("text-xs text-gray-500")
        if st.fabric is not None:
            f = st.fabric
            where = f"AGNTCY SLIM group session {f.channel}" if f.is_slim else "in-process bus"
            extra = f", {f.messages} signed messages" if f.stats else ""
            if f.directory:
                extra += f", {len(f.directory)} AGNTCY Directory records"
            ui.label(f"Transport: {where}{extra}").classes("text-xs text-gray-500")
        if st.pending:
            pending_box(st, s)


def pending_box(st: RunState, s: RunService) -> None:
    ask = st.pending
    assert ask is not None
    with ui.card().props("flat bordered").classes("w-full border-black mt-2"):
        if ask.kind == "answer_questions":
            ui.label("The council has questions before it starts").classes("font-medium")
            inputs = {}
            for q in ask.payload.get("questions", []):
                ui.label(q["text"]).classes("text-sm")
                if q.get("why"):
                    ui.label(q["why"]).classes("text-xs text-gray-500")
                inputs[q["id"]] = ui.input(value=q["default"]).props("outlined dense").classes("w-full")
            with ui.row().classes("gap-2"):

                def send() -> None:
                    answers = [{"question_id": qid, "text": (inp.value or "").strip()} for qid, inp in inputs.items()]
                    s.answer(st.run_id, ask.id, {"answers": answers})

                def defaults() -> None:
                    answers = [{"question_id": q["id"], "text": q["default"]} for q in ask.payload.get("questions", [])]
                    s.answer(st.run_id, ask.id, {"answers": answers, "auto": True})

                ui.button("Send answers", on_click=send).props("unelevated no-caps color=black")
                ui.button("Use the defaults", on_click=defaults).props("outline no-caps")
        else:  # the council settles its own ties; the only question a run asks is about the goal
            ui.label(f"Waiting for: {ask.kind}")


def brief_section(st: RunState, s: RunService) -> None:
    if not st.brief:
        if st.status in ("intake", "created"):
            with ui.card().props("flat bordered").classes("w-full"):
                ui.label("Writing the brief from your request...").classes("text-sm")
        return
    b = st.brief
    with ui.expansion(f"Brief: {b.title}", value=not st.brief_confirmed or st.phase == "brief").props("dense").classes("w-full border rounded"):
        ui.label(b.purpose).classes("text-sm")
        with ui.row().classes("gap-8 flex-wrap"):
            with ui.column().classes("gap-0"):
                ui.label("Ports").classes("text-sm font-medium")
                for n in b.nodes:
                    ui.label(f"{n.name} ({n.role}) {n.description}").classes("text-sm")
                ui.label(f"Supply: {b.supply}").classes("text-sm mt-1")
            with ui.column().classes("gap-0"):
                ui.label("Test conditions").classes("text-sm font-medium")
                for t in b.test_conditions:
                    ui.label(t).classes("text-sm")
                ui.label("Analyses: " + ", ".join(a.line() for a in b.analyses)).classes("text-sm mt-1")
        ui.label("Checks").classes("text-sm font-medium mt-2")
        cols = [{"name": k, "label": k.capitalize(), "field": k, "align": "left"} for k in ("check", "where", "target", "why")]
        rows = [{"check": c.name + ("" if c.hard else " (soft)"), "where": c.where_text(), "target": c.target_text(), "why": c.why} for c in b.checks]
        ui.table(columns=cols, rows=rows).props("dense flat bordered").classes("w-full text-sm")
        qa = [x for x in st.statements if x.kind in ("question", "answer")]
        if qa:
            ui.label("Questions and answers").classes("text-sm font-medium mt-2")
            for x in qa:
                ui.label(("Q: " if x.kind == "question" else "A: ") + x.text).classes("text-sm")
        if b.assumptions:
            ui.label("Assumptions: " + "; ".join(b.assumptions)).classes("text-xs text-gray-600 mt-1")


def rounds_section(st: RunState, phase: str, title: str) -> None:
    rounds = [r for r in st.rounds if r.phase == phase]
    proposals = [p for p in st.proposals if p.phase == phase]
    if not rounds and not proposals:
        return
    ui.label(title).classes("text-base font-medium mt-2")
    round_numbers = sorted({p.round for p in proposals} | {r.round for r in rounds})
    for rnd in round_numbers:
        result = next((r for r in rounds if r.round == rnd), None)
        with ui.expansion(f"Round {rnd}" + (f": {label_of(st, result.chosen_id)} leads ({result.rule})" if result and result.chosen_id else (": every proposal vetoed" if result else " (in progress)")), value=(rnd == round_numbers[-1])).props("dense").classes("w-full border rounded"):
            if phase == "fix":
                failing = [x for x in st.statements if x.phase == "verify" or (x.phase == "fix" and x.kind == "system")]
                if failing:
                    ui.label(failing[-1].text).classes("text-sm text-gray-700")
            for p in [x for x in proposals if x.round == rnd]:
                proposal_card(st, p, result)
            if result:
                with ui.card().props("flat bordered").classes("w-full"):
                    if result.chosen_id:
                        ui.label(f"{label_of(st, result.chosen_id)} leads this round (rule: {result.rule}{', ' + result.note if result.note else ''}).").classes("text-sm font-medium")
                    else:
                        ui.label(f"No design survived: {result.note}").classes("text-sm font-medium")
                    if result.nash_products:
                        ui.label("Nash products: " + ", ".join(f"{label_of(st, k)} {v:.3g}" for k, v in result.nash_products.items())).classes("text-xs text-gray-600")
                    for d in result.dissents:
                        ui.label(f"{d.agent} dissents (preferred {label_of(st, d.preferred_id)} by {d.margin:.2f}): {d.statement}").classes("text-sm border-l-4 border-yellow-500 pl-2")


def label_of(st: RunState, proposal_id: str | None) -> str:
    if not proposal_id:
        return "?"
    v = st.version_of(proposal_id)
    return v.label if v else proposal_id


def proposal_card(st: RunState, p: Any, result: Any) -> None:
    v = st.versions.get(p.version_id)
    if v is None:
        return
    chosen = bool(result and result.chosen_id == p.id)
    vetoed = bool(result and p.id in result.vetoed)
    border = "border-l-4 border-green-700" if chosen else ("border-l-4 border-red-600" if vetoed else "")
    with ui.card().props("flat bordered").classes(f"w-full {border}"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-3"):
                persona_chip(p.agent)
                ui.label(v.label).classes("font-medium")
            with ui.row().classes("gap-1"):
                if chosen:
                    badge("chosen", "pass")
                if vetoed:
                    badge("vetoed", "fail")
        ui.label(v.approach).classes("text-sm")
        ui.label(v.rationale).classes("text-sm text-gray-700")
        if p.changes:
            ui.label(f"Changed: {p.changes}").classes("text-sm text-gray-700")
        with ui.row().classes("w-full gap-6 flex-wrap items-start"):
            svg_box(v.schematic_svg, "380px")
            with ui.column().classes("flex-1 min-w-64 gap-1"):
                checks = st.proposal_checks.get(p.id, [])
                if checks:
                    with ui.row().classes("gap-1 flex-wrap"):
                        for c in checks:
                            badge(f"{c.name}: {c.measured_text()}", "pass" if c.passed else "fail")
                with ui.expansion("netlist").props("dense").classes("w-full"):
                    pre(v.netlist)
        evs = [e for e in st.evaluations if e.proposal_id == p.id]
        if evs:
            ui.label("What the council said").classes("text-sm font-medium mt-1")
            for e in evs:
                with ui.row().classes("items-start gap-2 w-full"):
                    persona_chip(e.agent)
                    ui.label(f"{e.score:.2f}").classes("text-sm font-mono")
                    with ui.column().classes("gap-0 flex-1"):
                        ui.label(e.argument).classes("text-sm")
                        if e.hard_fail:
                            ui.label(f"Veto: {e.hard_fail_reason or 'hard constraint violated'}").classes("text-sm text-red-800")
                        if e.suggestion:
                            ui.label(f"Suggestion: {e.suggestion}").classes("text-xs text-gray-600")
        if vetoed and result:
            ui.label("Vetoed: " + "; ".join(result.vetoed.get(p.id, []))).classes("text-sm text-red-800")


def verification_section(st: RunState) -> None:
    if not st.verifications:
        return
    ui.label("Verification on the simulator").classes("text-base font-medium mt-2")
    for ver in st.verifications:
        v = st.versions.get(ver.version_id)
        with ui.expansion(f"{v.label if v else ver.version_id} ({ver.phase}{' round ' + str(ver.round) if ver.round else ''}): {ver.summary()}", value=(ver is st.verifications[-1])).props("dense").classes("w-full border rounded"):
            check_table(ver.results)
            for e in ver.sim_errors:
                ui.label(e).classes("text-sm text-red-800")
            with ui.row().classes("gap-4 flex-wrap"):
                for pl in ver.plots:
                    if Path(pl.path).exists():
                        with ui.column().classes("gap-0"):
                            ui.label(pl.title).classes("text-sm")
                            ui.image(pl.path).classes("w-[480px] border")
            if ver.op_point:
                with ui.expansion("operating point").props("dense"):
                    ui.label(", ".join(f"{k} = {fmt_si(x, 'A' if k.startswith('i(') else 'V')}" for k, x in ver.op_point.items())).classes("text-sm")


def final_section(st: RunState) -> None:
    v = st.final_version
    if v is None or not st.done:
        return
    ui.label("Final design").classes("text-base font-medium mt-2")
    with ui.card().props("flat bordered").classes("w-full border-l-4 border-green-700"):
        with ui.row().classes("items-center gap-3"):
            persona_chip(v.agent)
            ui.label(v.label).classes("font-medium")
            if v.kind == "fix":
                badge("fixed version")
        ui.label(v.approach).classes("text-sm")
        ver = next((x for x in reversed(st.verifications) if x.version_id == v.id), None)
        ui.label("Why it works: " + v.rationale + (f" On the simulator: {ver.summary()}." if ver else "")).classes("text-sm")
        with ui.row().classes("w-full gap-6 flex-wrap items-start"):
            svg_box(v.schematic_svg, "420px")
            with ui.column().classes("flex-1 min-w-64"):
                cols = [{"name": k, "label": k.capitalize(), "field": k, "align": "left"} for k in ("part", "nodes", "value")]
                rows = [{"part": part.ref, "nodes": ", ".join(part.nodes), "value": part.model or part.value} for part in v.parts]
                ui.table(columns=cols, rows=rows).props("dense flat bordered").classes("w-full text-sm")
        with ui.expansion("netlist").props("dense").classes("w-full"):
            pre(v.netlist)


def transcript_section(st: RunState) -> None:
    if not st.statements:
        return
    with ui.expansion(f"Transcript ({len(st.statements)} entries)", value=False).props("dense").classes("w-full border rounded"):
        for x in st.statements:
            with ui.row().classes("items-start gap-2 w-full border-b py-1"):
                ui.label(f"{x.phase}{' r' + str(x.round) if x.round else ''} · {x.kind}").classes("text-xs text-gray-500 w-28 shrink-0")
                ui.label(x.agent).classes("text-sm font-medium w-24 shrink-0")
                ui.label(x.text).classes("text-sm flex-1")
    if st.errors:
        with ui.expansion(f"Problems ({len(st.errors)})", value=False).props("dense").classes("w-full border rounded"):
            for e in st.errors:
                ui.label(e).classes("text-xs text-red-800")
