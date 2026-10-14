"""Keyboard-first terminal UI; existing command-line subcommands remain independent."""

from __future__ import annotations

import asyncio
from typing import Any

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    DataTable,
    Footer,
    Input,
    Label,
    LoadingIndicator,
    RichLog,
    Static,
    TextArea,
)

from circuit_council.config import Settings, get_settings
from circuit_council.council.gates import WaitingGate
from circuit_council.service import RunService

LOGO = r""" _   _ _____ _   _ ____   ___
| \ | | ____| | | |  _ \ / _ \
|  \| |  _| | | | | |_) | | | |
| |\  | |___| |_| |  _ <| |_| |
|_| \_|_____|\___/|_| \_\\___/
          C I R C U I T S  / /"""


class Questions(ModalScreen[dict]):
    CSS = """
    Questions { align: center middle; background: #070b16 80%; }
    #questions { width: 72; max-width: 95%; height: auto; padding: 1 2; border: round #49d6bb; background: #151e30; }
    #questions Input { margin-bottom: 1; }
    """

    def __init__(self, ask: dict[str, Any]):
        super().__init__()
        self.ask = ask

    def compose(self) -> ComposeResult:
        with Vertical(id="questions"):
            yield Label("Clarify the circuit goal", classes="section-title")
            for i, question in enumerate(self.ask["payload"].get("questions", [])):
                yield Label(question["text"])
                yield Input(value=question["default"], id=f"answer-{i}")
            yield Button("Continue", id="answer", variant="success")

    @on(Button.Pressed, "#answer")
    def answer(self):
        answers = [{"question_id": q["id"], "text": self.query_one(f"#answer-{i}", Input).value or q["default"]}
                   for i, q in enumerate(self.ask["payload"].get("questions", []))]
        self.dismiss({"answers": answers})


class NeuroCircuits(App[int]):
    TITLE = "Neuro Circuits"
    CSS = """
    Screen { background: #0b101c; color: #dce7f5; }
    #shell { height: 1fr; padding: 1 2; }
    #banner { height: auto; color: #67e8ca; text-style: bold; }
    #tagline { height: auto; color: #90a6bf; margin-bottom: 1; }
    .section-title { color: #8fe5d8; text-style: bold; }
    #modes { height: auto; margin-bottom: 1; }
    #modes Button { width: 1fr; height: 3; margin-right: 1; border: round #2a3e57; background: #141e30; }
    #modes Button.selected { border: round #67e8ca; background: #18372f; color: #a9f6df; }
    #mode-description { height: auto; color: #9eb1c7; margin-bottom: 1; }
    #request { height: 5; border: round #30455e; background: #131c2c; }
    #configuration { height: auto; margin-top: 1; }
    .field { height: auto; width: 1fr; margin-right: 1; }
    Input { background: #131c2c; border: round #30455e; }
    Collapsible { background: #101a2b; border: none; }
    #advanced { height: auto; }
    #asic-clock { width: 1fr; }
    #report-options { height: auto; }
    #actions { height: auto; }
    #actions Button { margin-right: 1; }
    #progress { height: auto; border: round #263c54; padding: 1; background: #101a2b; }
    #status { height: auto; color: #dbeafe; }
    #spinner { height: 1; }
    #agents { height: 7; margin-top: 1; }
    #activity { height: 9; margin-top: 1; background: #080f1c; border: round #263c54; }
    Footer { background: #152238; }
    """
    BINDINGS = [Binding(key, action, label, priority=True) for key, action, label in
                [("f1", "circuit", "Circuit"), ("f2", "asic", "ASIC"), ("ctrl+g", "start", "Start"), ("ctrl+x", "stop", "Stop run"), ("ctrl+q", "quit", "Quit")]]

    def __init__(self, *, settings: Settings | None = None, report=False, no_pdf=False, open_report=None, asic=False, service=None):
        super().__init__()
        self.settings = settings or get_settings()
        self.service = service or RunService(self.settings)
        self.mode = "asic" if asic else "circuit"
        self.initial_report, self.initial_no_pdf, self.open_report = report, no_pdf, open_report
        self.run_id: str | None = None
        self.running = False
        self._agent_rows: dict[str, str] = {}
        self._monitor_worker = None
        self._ask_id: str | None = None
        self.exit_code = 0

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="shell"):
            yield Static(LOGO, id="banner", markup=False)
            yield Static("Describe the goal. Let the council design, test, debate, and refine.", id="tagline")
            yield Label("01  /  CHOOSE YOUR WORKFLOW", classes="section-title")
            with Horizontal(id="modes"):
                yield Button("F1 · Generate a circuit", id="mode-circuit")
                yield Button("F2 · ASIC", id="mode-asic")
            yield Static("", id="mode-description")
            yield Label("02  /  DESCRIBE THE DESIGN", classes="section-title")
            yield TextArea(id="request")
            with Horizontal(id="configuration"):
                for label, id_, value in [("Agents (2-6)", "agents-count", self.settings.agents), ("Model", "model", self.settings.model),
                                          ("Design rounds", "rounds", self.settings.max_rounds), ("Fix rounds", "fixes", self.settings.max_fix_rounds)]:
                    with Vertical(classes="field"):
                        yield Label(label)
                        yield Input(str(value), id=id_)
            with Collapsible(title="Optional: agent models and ASIC clock target", collapsed=True):
                with Horizontal(id="advanced"):
                    with Vertical(classes="field"):
                        yield Label("Per-agent models (agent1=opus,agent2=sonnet)")
                        yield Input(id="models")
                    with Vertical(classes="field", id="asic-clock"):
                        yield Label("Clock period override (ns, optional)")
                        yield Input(placeholder=str(self.settings.asic_clock_period_ns), id="clock")
            with Horizontal(id="report-options"):
                yield Checkbox("Generate report", value=self.initial_report, id="report")
                yield Checkbox("HTML / LaTeX only", value=self.initial_no_pdf, id="no-pdf")
            with Horizontal(id="actions"):
                yield Button("Start council", id="start", variant="success")
                yield Button("Stop", id="stop", disabled=True)
                yield Button("Open report", id="open-report", disabled=True)
            with Vertical(id="progress"):
                yield Label("03  /  LIVE COUNCIL", classes="section-title")
                yield Static("Ready. No tools run until you start.", id="status", markup=False)
                yield LoadingIndicator(id="spinner")
                yield DataTable(id="agents")
            yield RichLog(id="activity", wrap=True, markup=False, max_lines=300)
        yield Footer()

    def on_mount(self):
        table = self.query_one("#agents", DataTable)
        table.add_column("Agent", key="agent")
        table.add_column("Activity", key="activity")
        self.query_one("#spinner").display = False
        self.query_one("#progress").display = False
        self.query_one("#activity").display = False
        self.query_one("#no-pdf", Checkbox).disabled = not self.initial_report
        self._mode(self.mode)
        self.query_one("#request").focus()

    def _mode(self, mode: str):
        if self.running:
            return
        self.mode = mode
        for id_ in ("circuit", "asic"):
            self.query_one(f"#mode-{id_}", Button).set_class(mode == id_, "selected")
        self.query_one("#asic-clock").display = mode == "asic"
        self.query_one("#mode-description", Static).update("ASIC / parallel RTL agents, reference simulation, synthesis, and LibreLane physical signoff." if mode == "asic" else "Circuit / parallel SPICE designs, ngspice measurements, verification, and automatic fixes.")
        if mode == "asic":
            from circuit_council.asic.runner import DOCKER_REQUIRED_MESSAGE, DockerAsicRunner

            if not DockerAsicRunner.cli_available(self.settings):
                self.query_one("#mode-description", Static).update(DOCKER_REQUIRED_MESSAGE)
                self.notify(DOCKER_REQUIRED_MESSAGE, severity="warning", timeout=10)

    @on(Button.Pressed, "#mode-circuit")
    def circuit(self):
        self._mode("circuit")

    @on(Button.Pressed, "#mode-asic")
    def asic(self):
        self._mode("asic")

    def action_circuit(self):
        self._mode("circuit")

    def action_asic(self):
        self._mode("asic")

    @on(Checkbox.Changed, "#report")
    def report_changed(self, event: Checkbox.Changed):
        checkbox = self.query_one("#no-pdf", Checkbox)
        checkbox.disabled = not event.value
        if not event.value:
            checkbox.value = False

    @on(Button.Pressed, "#start")
    def start_pressed(self):
        self.action_start()

    def action_start(self):
        if self.running:
            return
        try:
            request = self.query_one("#request", TextArea).text.strip()
            if not 5 <= len(request) <= 4000:
                raise ValueError("Describe the design in 5 to 4000 characters.")
            agents = int(self.query_one("#agents-count", Input).value)
            rounds, fixes = int(self.query_one("#rounds", Input).value), int(self.query_one("#fixes", Input).value)
            if not 2 <= agents <= 6 or not 1 <= rounds <= 4 or not 0 <= fixes <= 4:
                raise ValueError("Use 2-6 agents, 1-4 design rounds, and 0-4 fix rounds.")
            overrides = self.query_one("#models", Input).value.strip()
            models = dict(item.strip().split("=", 1) for item in overrides.split(",") if item.strip())
            if any(a not in {f"agent{i}" for i in range(1, agents + 1)} or not m.strip() for a, m in models.items()):
                raise ValueError("Model overrides must name council agents, e.g. agent1=opus.")
            clock_text = self.query_one("#clock", Input).value.strip()
            clock = float(clock_text) if self.mode == "asic" and clock_text else None
            if clock is not None and not 0 < clock <= 100000:
                raise ValueError("Clock period must be positive and at most 100000 ns.")
            self.run_id = self.service.start(request, agents, rounds, fixes, models=models,
                                             model=self.query_one("#model", Input).value.strip() or None,
                                             report=self.query_one("#report", Checkbox).value,
                                             pdf=not self.query_one("#no-pdf", Checkbox).value,
                                             asic=self.mode == "asic", clock_period_ns=clock)
        except (ValueError, TypeError) as exc:
            self.notify(str(exc), severity="error")
            return
        self.running = True
        self._ask_id = None
        self._agent_rows.clear()
        table = self.query_one("#agents", DataTable)
        table.clear()
        for i in range(1, agents + 1):
            table.add_row(f"Agent {i}", "waiting", key=f"agent{i}")
        self.query_one("#start", Button).disabled = True
        self.query_one("#stop", Button).disabled = False
        self.query_one("#open-report", Button).disabled = True
        self.query_one("#spinner").display = True
        self.query_one("#progress").display = True
        self.query_one("#activity").display = True
        self.query_one("#progress").scroll_visible(animate=False)
        self.query_one("#status", Static).update(f"Run {self.run_id} / preparing {self.mode} workflow...")
        self.query_one("#activity", RichLog).write(f"Started {self.run_id}. Event log and artifacts are saved throughout the run.")
        self._monitor_worker = self.monitor()

    @work(exclusive=True)
    async def monitor(self):
        assert self.run_id is not None
        queue = self.service.log(self.run_id).subscribe()
        try:
            while self.service.is_running(self.run_id) or not queue.empty():
                pending = self.service.state(self.run_id).pending
                if pending and pending.id != self._ask_id:
                    self._ask_id = pending.id
                    answer = await self.push_screen_wait(Questions(pending.model_dump(mode="json")))
                    self.service.answer(self.run_id, pending.id, answer)
                try:
                    ev = await asyncio.wait_for(queue.get(), 0.25)
                except TimeoutError:
                    continue
                p = ev.payload
                if ev.kind == "StepStarted":
                    self._agent_rows[p["agent"]] = f"{p['step']} / round {p.get('round', 0)}"
                elif ev.kind == "LLMCall":
                    self._agent_rows[p.get("agent", "")] = "step failed" if p.get("failed") else "checked / waiting"
                elif ev.kind == "Statement":
                    s = p["statement"]
                    self.query_one("#activity", RichLog).write(f"{s['agent']}: {s['text']}")
                elif ev.kind == "AsicProgress":
                    self.query_one("#status", Static).update(p["text"])
                elif ev.kind == "PhaseStarted":
                    self.query_one("#status", Static).update(f"{self.mode.upper()} / {p['phase']} / round {p.get('round', 0)}")
                elif ev.kind == "Error":
                    self.query_one("#activity", RichLog).write(f"Problem: {p.get('where')}: {p.get('message')}")
                elif ev.kind == "HumanAsked" and self._ask_id != p["ask"]["id"]:
                    self._ask_id = p["ask"]["id"]
                    active = self.service.active[self.run_id]
                    if isinstance(active.gate, WaitingGate):
                        answer = await self.push_screen_wait(Questions(p["ask"]))
                        self.service.answer(self.run_id, p["ask"]["id"], answer)
                for agent, activity in self._agent_rows.items():
                    if agent.startswith("agent"):
                        self.query_one("#agents", DataTable).update_cell(agent, "activity", activity)
            st = self.service.state(self.run_id)
            self.exit_code = 0 if st.status == "resolved" else 2
            self.query_one("#status", Static).update(f"{st.status.upper()} / {st.outcome}")
            self.query_one("#activity", RichLog).write(f"Artifacts: {self.service.run_dir(self.run_id)}")
            self.query_one("#open-report", Button).disabled = not bool(st.report_path)
            if st.report_path and self.open_report:
                from circuit_council.cli import _open

                _open(st.report_path)
        finally:
            self.service.log(self.run_id).unsubscribe(queue)
            self.running = False
            self.query_one("#start", Button).disabled = False
            self.query_one("#stop", Button).disabled = True
            self.query_one("#spinner").display = False

    @on(Button.Pressed, "#stop")
    def stop_pressed(self):
        self.action_stop()

    def action_stop(self):
        if self.run_id and self.running:
            self.service.stop(self.run_id)
            if isinstance(self.screen, Questions):
                self.screen.dismiss({"answers": []})
            self.screen_stack[0].query_one("#status", Static).update("Stopping active agent steps and tool jobs...")

    @on(Button.Pressed, "#open-report")
    def open_report_pressed(self):
        if self.run_id:
            from circuit_council.cli import _open

            _open(self.service.state(self.run_id).report_path)

    async def action_quit(self):
        if self.run_id and self.running:
            self.action_stop()
            await self.service.active[self.run_id].task
        if self._monitor_worker is not None:
            await self._monitor_worker.wait()
        self.exit(self.exit_code)


def launch(**kwargs) -> int:
    return NeuroCircuits(**kwargs).run() or 0
