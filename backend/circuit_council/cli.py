"""Command line. ``python -m circuit_council.cli`` with no arguments starts the interactive flow: describe the
circuit, pick how many agents and which model, watch short status updates. ``--report`` adds a report. Subcommands cover
the same thing non-interactively (``run``), the web app (``serve``), reports (``report``), ``runs`` and ``check``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from circuit_council.config import get_settings

console = Console()
MODEL_CHOICES = ("sonnet", "opus", "haiku")


def _open(path: str | None) -> None:
    if path:
        webbrowser.open(Path(path).resolve().as_uri())


async def _in_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a blocking prompt in a daemon thread: a prompt still waiting for a key when the run stops (Ctrl-C) must
    not keep the program from exiting, which a worker of the default executor would."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def deliver(ok: bool, value: Any) -> None:
        if not fut.done():
            fut.set_result(value) if ok else fut.set_exception(value)

    def work() -> None:
        try:
            ok, value = True, fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - handed to the awaiting task
            ok, value = False, exc
        try:
            loop.call_soon_threadsafe(deliver, ok, value)
        except RuntimeError:  # the loop is gone: the program is exiting
            pass

    threading.Thread(target=work, name="cc-prompt", daemon=True).start()
    return await fut


RUN_LOG = "run.log"


class _LogToFile:
    """While open, library warnings go to ``path`` instead of the terminal (the terminal shows status chips
    only); with ``console_too`` they are printed as well. Closing restores the handlers."""

    def __init__(self, path: Path, console_too: bool = False) -> None:
        self.root = logging.getLogger()
        self.removed = [h for h in self.root.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        self.added: list[logging.Handler] = []
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(fmt)
            self.added.append(fh)
        except OSError:
            console_too = True  # nowhere else to put them
        if not console_too:
            for h in self.removed:
                self.root.removeHandler(h)
        else:
            self.removed = []
        for h in self.added:
            self.root.addHandler(h)
        if self.root.level > logging.WARNING or self.root.level == logging.NOTSET:
            self.root.setLevel(logging.WARNING)

    def close(self) -> None:
        for h in self.added:
            self.root.removeHandler(h)
            h.close()
        for h in self.removed:
            self.root.addHandler(h)


def _log_to_file(path: Path, console_too: bool = False) -> _LogToFile:
    return _LogToFile(path, console_too)


def _run_sync(args: argparse.Namespace) -> int:
    """One run from the terminal. The first Ctrl-C stops the run cleanly (it ends as "stopped"); a second one
    quits at once, and the run is then listed as interrupted."""
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow] The run was cut short; [bold]runs[/bold] lists it as interrupted.")
        return 130


# --- the interactive flow --------------------------------------------------------------------------------------


def wizard(*, report: bool = False, no_pdf: bool = False, open_report: bool | None = None, asic: bool = False) -> int:
    try:
        if sys.stdin.isatty() and sys.stdout.isatty():
            from circuit_council.tui import launch

            return launch(report=report, no_pdf=no_pdf, open_report=open_report, asic=asic)
        return _wizard(report=report, no_pdf=no_pdf, open_report=open_report, asic=asic)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[grey50]Cancelled.[/grey50]")
        return 130


def _wizard(*, report: bool = False, no_pdf: bool = False, open_report: bool | None = None, asic: bool = False) -> int:
    from circuit_council.agents.roster import MAX_AGENTS, MIN_AGENTS

    settings = get_settings()
    console.print(Panel.fit("[bold]Circuit Council[/bold]\nDescribe what the circuit must do; the agents decide how to build it.", border_style="grey50"))
    console.print("[bold]What should the circuit do?[/bold] (finish with an empty line)")
    lines: list[str] = []
    while True:
        try:
            line = console.input("> " if not lines else "  ")
        except (EOFError, KeyboardInterrupt):
            console.print()
            return 1
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line.rstrip())
    request = "\n".join(lines).strip()
    agents = IntPrompt.ask("How many agents on the council", default=settings.agents, console=console)
    agents = max(MIN_AGENTS, min(MAX_AGENTS, agents))
    console.print(f"Model for the agents: {', '.join(MODEL_CHOICES)}, any Claude model id, or [bold]mixed[/bold] to choose per agent.")
    model = Prompt.ask("Model", default=settings.model, console=console).strip()
    models: dict[str, str] = {}
    if model.lower() == "mixed":
        model = settings.model
        for i in range(1, agents + 1):
            models[f"agent{i}"] = Prompt.ask(f"  Agent {i}", default=settings.model, console=console).strip()
    backend = settings.llm_backend
    if backend == "test":
        console.print("[grey50]CC_LLM_BACKEND=test: the offline canned council will run (no model calls).[/grey50]")
    args = argparse.Namespace(request=request, auto=not sys.stdin.isatty(), agents=agents, model=model, models=models, rounds=None, fix_rounds=None, backend=None, report=report, no_pdf=no_pdf, open=open_report, verbose=False, asic=asic)
    return cmd_run(args)


# --- one run ------------------------------------------------------------------------------------------------


async def _run(args: argparse.Namespace) -> int:
    from circuit_council.agents.roster import INTAKE_ROLE, agent_ids, display_name
    from circuit_council.council.engine import RunControl, RunEngine
    from circuit_council.council.gates import AutoGate, WaitingGate
    from circuit_council.domain.events import Event
    from circuit_council.llm.backends import get_backend
    from circuit_council.runs import RunManager

    settings = get_settings()
    ids = agent_ids(args.agents or settings.agents)
    models: dict[str, str] = dict(getattr(args, "models", None) or {})
    if args.model:
        models = {**{a: args.model for a in ids}, INTAKE_ROLE: args.model, **models}
    backend = get_backend(args.backend, settings=settings, models=models)
    manager = RunManager(settings.runs_dir)
    shown_model = getattr(backend, "model_name", "") or args.model or settings.model
    log_ = manager.create_run(args.request, getattr(backend, "name", ""), shown_model, ids, args.rounds or settings.max_rounds, settings.max_fix_rounds if args.fix_rounds is None else args.fix_rounds)
    quiet = _log_to_file(log_.run_dir / RUN_LOG, console_too=args.verbose)
    control = RunControl()
    gate = AutoGate() if args.auto else WaitingGate(log_, control=control)
    engine = RunEngine(args.request, log_, log_.run_dir, settings=settings, backend=backend, agents=ids, models=models, gate=gate, max_rounds=args.rounds, max_fix_rounds=args.fix_rounds, build_report=args.report, pdf=not getattr(args, "no_pdf", False), control=control)
    per_agent = ", ".join(f"{display_name(a)} on {models.get(a, shown_model)}" for a in ids) if len(set(models.values())) > 1 else f"{len(ids)} agents on {shown_model}"
    console.print(f"[grey50]run {log_.run_id} · backend {getattr(backend, 'name', '?')} · {per_agent}[/grey50]")
    queue = log_.subscribe()
    status = console.status("Starting...", spinner="dots")
    status.start()
    state: dict[str, Any] = {"phase": "brief", "round": 0, "active": {}, "paused": False}

    def chip() -> str:
        phase, rnd, active = state["phase"], state["round"], state["active"]
        who = ", ".join(f"{display_name(a)} {s}" for a, s in active.items())
        if phase == "brief":
            return "Reading the request and writing the brief..."
        if phase == "design":
            return f"Designing, round {rnd}" + (f": {who}" if who else "...")
        if phase == "verify":
            return "Verifying the chosen design on the simulator..."
        if phase == "fix":
            return f"Fixing, round {rnd}" + (f": {who}" if who else "...")
        if phase == "report":
            return "Writing the report..."
        return "Working..."

    async def printer() -> None:
        while True:
            ev: Event = await queue.get()
            k, p = ev.kind, ev.payload
            if k == "PhaseStarted":
                state["phase"], state["round"], state["active"] = p.get("phase", ""), p.get("round", 0), {}
                status.update(chip())
            elif k == "StepStarted":
                state["active"][p["agent"]] = {"intake": "reading", "propose": "designing", "evaluate": "evaluating", "fix": "fixing"}.get(p["step"], p["step"])
                status.update(chip())
            elif k == "LLMCall":
                state["active"].pop(p.get("agent", ""), None)
                status.update(chip())
            elif k == "HumanAsked" and isinstance(gate, WaitingGate):
                asyncio.get_running_loop().create_task(_answer(gate, p["ask"], status))
            elif k == "Statement" and args.verbose:
                s = p["statement"]
                status.stop()
                console.print(f"[grey50][{display_name(s['agent'])} / {s['kind']}][/grey50] {s['text']}")
                status.start()
            elif k == "FabricOpened":
                status.stop()
                console.print(f"[grey50]{fabric_line(p, len(ids))}[/grey50]")
                status.start()
            elif k == "Error" and p.get("fatal"):
                status.stop()
                console.print(f"[red]{p.get('where')}: {p.get('message')}[/red]")
                status.start()

    loop = asyncio.get_running_loop()

    def on_sigint() -> None:
        # first Ctrl-C: stop cleanly (cancel the agent steps, answer any open question); the next one quits at once
        try:
            loop.remove_signal_handler(signal.SIGINT)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        control.stop()
        if isinstance(gate, WaitingGate):
            gate.stop_pending()
        status.update("Stopping... (Ctrl-C again to quit at once)")

    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except (NotImplementedError, RuntimeError, ValueError):  # not on the main thread, or no signal support
        pass
    task = asyncio.create_task(printer())
    try:
        st = await engine.run()
        await asyncio.sleep(0.05)
    finally:
        try:
            loop.remove_signal_handler(signal.SIGINT)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        task.cancel()
        status.stop()
        quiet.close()
    colour = {"resolved": "green", "unresolved": "yellow", "stopped": "yellow"}.get(st.status, "red")
    console.print(f"[{colour}]{st.status.capitalize()}.[/{colour}] {st.outcome}")
    if st.final_version:
        console.print(f"Final design: [bold]{st.final_version.label}[/bold] by {display_name(st.final_version.agent)}, {len(st.final_version.parts)} elements.")
    transcript = st.transcript_path if st.transcript_path and Path(st.transcript_path).exists() else None
    problems = f", {len(st.errors)} problems" + (f" (see {transcript})" if transcript else "") if st.errors else ""
    console.print(f"[grey50]{st.llm.calls} model calls, {st.sims.runs} simulations{problems}[/grey50]")
    if st.fabric and st.fabric.stats:
        fs = st.fabric.stats
        console.print(f"[grey50]fabric: {fs.get('messages', 0)} messages on the {st.fabric.transport_label}, {fs.get('signatures_verified', 0)} of {fs.get('expected_deliveries', 0)} deliveries verified, {fs.get('signature_failures', 0)} signature failures, {fs.get('missing_or_late', fs.get('dropped', 0))} missing or late (wire record: {log_.run_dir / 'fabric.jsonl'})[/grey50]")
    # a run that ended at fabric open never reached the report (nothing to rebuild)
    ended_at_fabric = st.status == "failed" and f"fabric: {st.outcome}" in st.errors
    if not st.report_path and st.status in ("resolved", "unresolved", "failed") and args.report and not ended_at_fabric:
        console.print(f"[red]The report could not be written[/red] (details in {log_.run_dir / RUN_LOG}). Rebuild it with: python -m circuit_council.cli report {st.run_id}")
    if st.report_path:
        console.print(f"Report: [bold]{st.report_path}[/bold]")
        if st.tex_path:
            console.print(f"[grey50]LaTeX source: {st.tex_path}; debate and transcript: {log_.run_dir}[/grey50]")
        want_open = args.open if args.open is not None else (sys.stdin.isatty() and Confirm.ask("Open the report now?", default=True, console=console))
        if want_open:
            _open(st.report_path)
    return 0 if st.status == "resolved" else 2


def fabric_line(p: dict[str, Any], n_agents: int) -> str:
    """Describe the local message transport."""
    return "fabric: in-process bus"


async def _answer(gate: Any, ask: dict[str, Any], status: Any) -> None:
    kind, payload = ask["kind"], ask["payload"]
    status.stop()
    decision: dict[str, Any] = {}
    try:
        if not sys.stdin.isatty():
            raise EOFError
        if kind == "answer_questions":
            console.print("[bold]One thing to clarify about the goal[/bold] (press Enter to accept the suggestion):")
            answers = []
            for q in payload.get("questions", []):
                text = await _in_thread(Prompt.ask, f"  {q['text']}", default=q["default"], console=console)
                answers.append({"question_id": q["id"], "text": (text or "").strip() or q["default"]})
            decision = {"answers": answers}
    except (EOFError, KeyboardInterrupt):
        from circuit_council.council.gates import AutoGate

        decision = await AutoGate().ask(kind, payload)
        console.print("[grey50]no answer: using the suggested defaults[/grey50]")
    finally:
        status.start()
    gate.resolve(ask["id"], decision)


# --- subcommands -------------------------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    if getattr(args, "asic", False):
        from circuit_council.asic.cli import run_asic_sync

        return run_asic_sync(args)
    return _run_sync(args)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from circuit_council.main import create_app

    settings = get_settings()
    port = args.port or settings.port
    app = create_app(settings)
    if not args.no_open:
        webbrowser.open(f"http://localhost:{port}/")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from circuit_council.report.builder import build_report
    from circuit_council.report.paper import build_paper
    from circuit_council.report.transcript import write_transcript
    from circuit_council.runs import RunManager

    manager = RunManager(get_settings().runs_dir)
    st = manager.state(args.run_id)
    run_dir = manager.runs_dir / args.run_id
    if st.mode == "asic":
        from circuit_council.asic.report import build_asic_report

        payload = build_asic_report(st, run_dir, pdf=not args.no_pdf)
        manager.get(args.run_id).emit("ReportBuilt", payload)
        console.print(f"Report: {payload['path']}  (LaTeX: {payload['tex_path']})")
        if args.open:
            _open(payload["path"])
        return 0
    debate = build_report(st, run_dir)
    transcript = write_transcript(st, run_dir)
    paper = build_paper(st, pdf=not args.no_pdf)
    manager.get(args.run_id).emit("ReportBuilt", {
        "path": paper["pdf"] or paper["html"], "pdf_path": paper["pdf"], "paper_dir": paper["dir"],
        "tex_path": paper["tex"], "debate_path": str(debate), "transcript_path": str(transcript),
    })
    console.print(f"Report: {paper['pdf'] or paper['html']}  (LaTeX: {paper['tex']})")
    if args.open:
        _open(paper["pdf"] or paper["html"])
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    from circuit_council.runs import RunManager

    table = Table(show_header=True, header_style="bold", box=None)
    for col in ("run", "status", "when", "circuit"):
        table.add_column(col)
    for r in RunManager(get_settings().runs_dir).list_runs():
        table.add_row(r.run_id, r.status, (r.created_at or "")[:16].replace("T", " "), r.title)
    console.print(table)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from circuit_council.sim.engine import ngspice_version

    s = get_settings()
    if getattr(args, "asic", False):
        import subprocess

        prefix = ["wsl", "-d", s.asic_wsl_distro, "--", "/usr/bin/docker"] if sys.platform == "win32" and s.asic_wsl_distro else ["docker"]
        console.print(f"ASIC tools: {s.asic_image}; PDK: {s.asic_pdk}; cache: {s.asic_pdk_root}")
        try:
            probe = subprocess.run([*prefix, "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=20)
            console.print(f"Docker: {probe.stdout.strip() if probe.returncode == 0 else probe.stderr.strip()}", markup=False)
            return 0 if probe.returncode == 0 else 1
        except (OSError, subprocess.TimeoutExpired) as exc:
            console.print(f"Docker unavailable: {exc}", markup=False)
            return 1
    console.print(f"ngspice: {s.ngspice() or '[red]NOT FOUND[/red]'} ({ngspice_version()})")
    console.print(f"backend: {s.llm_backend}  model: {s.model}  agents: {s.agents}  runs dir: {s.runs_dir}")
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401

        console.print("playwright: installed (PDF reports available)")
    except ImportError:
        console.print("playwright: not installed (HTML reports only)")
    for line in fabric_check_lines(s):
        console.print(line)
    return 0


def _has(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a missing parent package
        return False


def fabric_check_lines(s: Any) -> list[str]:
    """Local messaging checks; no network services are needed or probed."""
    signing = "installed" if _has("cryptography") else "not installed"
    return ["fabric: local (in-process bus)", f"message signing: cryptography {signing}"]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return wizard()
    parser = argparse.ArgumentParser(prog="python -m circuit_council.cli", description="Circuit Council")
    parser.add_argument("--report", action="store_true", help="generate a report after the interactive run (default: no report)")
    parser.add_argument("--no-pdf", action="store_true", help="with --report, write HTML and LaTeX only")
    parser.add_argument("--open", action="store_true", default=None, help="with --report, open the report when done")
    parser.add_argument("--asic", action="store_true", help="open the ASIC workflow in the terminal UI")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("run", help="design a circuit from a plain-English request")
    p.add_argument("request")
    p.add_argument("--asic", action="store_true", default=argparse.SUPPRESS, help="design a digital ASIC with parallel agents and LibreLane")
    p.add_argument("--clock-period", type=float, default=None, help="ASIC target clock period in ns")
    p.add_argument("--auto", action="store_true", help="accept the brief's suggested answers without asking")
    p.add_argument("--agents", type=int, default=None, help="how many agents (2 to 6)")
    p.add_argument("--model", default=None, help="model for every agent (sonnet, opus, haiku or a model id)")
    p.add_argument("--models", default="", help="per-agent models, e.g. agent1=opus,agent2=sonnet")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--fix-rounds", type=int, default=None)
    p.add_argument("--backend", default=None, choices=["test", "agent_sdk", "pydantic_ai"])
    p.add_argument("--report", action="store_true", default=argparse.SUPPRESS, help="generate PDF, LaTeX, debate and transcript reports (default: no report)")
    p.add_argument("--no-pdf", action="store_true", default=argparse.SUPPRESS, help="with --report, write HTML and LaTeX only")
    p.add_argument("--open", action="store_true", default=argparse.SUPPRESS, help="with --report, open the report when done")
    p.add_argument("--verbose", action="store_true", help="print every agent statement as it happens")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("serve", help="start the web app")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--no-open", action="store_true")
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("report", help="rebuild the report of a run")
    p.add_argument("run_id")
    p.add_argument("--no-pdf", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--open", action="store_true", default=argparse.SUPPRESS)
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("runs", help="list runs")
    p.set_defaults(func=cmd_runs)
    p = sub.add_parser("check", help="check ngspice, backend, settings and local messaging")
    p.add_argument("--asic", action="store_true", default=argparse.SUPPRESS, help="check Docker and ASIC tool settings")
    p.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    if args.command in (None, "run") and not args.report and (args.no_pdf or args.open):
        parser.error("--no-pdf and --open require --report when starting a run")
    if args.command is None:
        kwargs = dict(report=args.report, no_pdf=args.no_pdf, open_report=args.open)
        if args.asic:
            kwargs["asic"] = True
        return wizard(**kwargs)
    if args.command == "run" and args.clock_period is not None and (not args.asic or not 0 < args.clock_period <= 100000):
        parser.error("--clock-period requires --asic and a positive period up to 100000 ns")
    if getattr(args, "models", None) and isinstance(args.models, str):
        args.models = dict(kv.split("=", 1) for kv in args.models.split(",") if "=" in kv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
