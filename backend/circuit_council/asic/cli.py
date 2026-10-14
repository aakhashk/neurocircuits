"""ASIC command-line entry point, preserving the ordinary circuit commands."""

from __future__ import annotations

import argparse
import asyncio
import signal

from circuit_council.asic.backend import asic_backend
from circuit_council.asic.engine import AsicEngine
from circuit_council.config import get_settings
from circuit_council.council.engine import RunControl
from circuit_council.council.gates import AutoGate, WaitingGate
from circuit_council.runs import RunManager


async def run_asic(args: argparse.Namespace) -> int:
    from circuit_council.agents.roster import agent_ids
    from circuit_council.cli import _answer, _log_to_file, _open, console

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"model": args.model})
    ids = agent_ids(args.agents or settings.agents)
    models = dict(args.models or {})
    backend = asic_backend(settings, args.backend, models)
    manager = RunManager(settings.runs_dir)
    log = manager.create_run(args.request, backend.name, args.model or settings.model, ids,
                             args.rounds or settings.max_rounds, settings.max_fix_rounds if args.fix_rounds is None else args.fix_rounds)
    quiet = _log_to_file(log.run_dir / "run.log", console_too=args.verbose)
    control = RunControl()
    gate = AutoGate() if args.auto else WaitingGate(log, control=control)
    engine = AsicEngine(args.request, log, log.run_dir, settings=settings, backend=backend, agents=ids, models=models,
                        gate=gate, control=control, max_rounds=args.rounds, max_fix_rounds=args.fix_rounds,
                        build_report=args.report, pdf=not args.no_pdf, clock_period_ns=getattr(args, "clock_period", None))
    queue = log.subscribe()
    console.print(f"[bold cyan]ASIC[/bold cyan] · run {log.run_id} · {len(ids)} parallel agents · {settings.asic_pdk}")
    status = console.status("Preparing ASIC tools...", spinner="dots")
    status.start()
    answers: set[asyncio.Task] = set()

    async def printer():
        while True:
            ev = await queue.get()
            if ev.kind == "AsicProgress":
                status.update(str(ev.payload.get("text", "Working...")))
                if "only Verilog/SystemVerilog" in ev.payload.get("text", ""):
                    status.stop()
                    console.print(ev.payload["text"], markup=False)
                    status.start()
            elif ev.kind == "StepStarted":
                status.update(f"{ev.payload['agent']}: ASIC {ev.payload['step']} (round {ev.payload.get('round', 0)})")
            elif ev.kind == "HumanAsked" and isinstance(gate, WaitingGate):
                task = asyncio.create_task(_answer(gate, ev.payload["ask"], status))
                answers.add(task)
                task.add_done_callback(answers.discard)
            elif ev.kind == "Statement" and args.verbose:
                status.stop()
                console.print(ev.payload["statement"]["text"], markup=False)
                status.start()

    loop = asyncio.get_running_loop()

    def stop():
        control.stop()
        if isinstance(gate, WaitingGate):
            gate.stop_pending()

    try:
        loop.add_signal_handler(signal.SIGINT, stop)
    except (NotImplementedError, RuntimeError, ValueError):
        pass
    printer_task = asyncio.create_task(printer())
    try:
        st = await engine.run()
    finally:
        try:
            loop.remove_signal_handler(signal.SIGINT)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        printer_task.cancel()
        for task in answers:
            task.cancel()
        status.stop()
        quiet.close()
    console.print(f"{st.status.capitalize()}.", st.outcome, markup=False)
    console.print(f"Run artifacts and tool logs: {log.run_dir}", markup=False)
    if st.report_path:
        console.print(f"Report: {st.report_path}", markup=False)
        if args.open:
            _open(st.report_path)
    return 0 if st.status == "resolved" else 2


def run_asic_sync(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(run_asic(args))
    except KeyboardInterrupt:
        return 130
