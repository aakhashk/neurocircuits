"""Offline orchestration tests; fake EDA is confined to these tests."""
import asyncio
import hashlib
import json

import pytest
from circuit_council import cli
from circuit_council.asic.backend import AsicTestBackend
from circuit_council.asic.engine import AsicEngine
from circuit_council.asic.models import AsicBrief, AsicProposal, ToolEvidence
from circuit_council.asic.report import build_asic_report
from circuit_council.asic.runner import (
    SIGNOFF_METRICS,
    DockerAsicRunner,
    check_sources,
    signoff_errors,
    wsl_mount_path,
)
from circuit_council.config import Settings
from circuit_council.runs import RunManager
from pydantic import ValidationError


class FakeRunner:
    def __init__(self):
        self.active = self.peak = self.hardened = 0
        self.benches = set()

    async def prepare(self):
        pass

    async def verify(self, brief, rtl):
        self.benches.add(brief.testbench)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.02)
            passed = "'d2" not in rtl
            return ToolEvidence(rtl_hash=hashlib.sha256(rtl.encode()).hexdigest(), stage="rtl",
                                passed=passed, errors=[] if passed else ["count mismatch"],
                                metrics={"functional_pass": passed, "synthesis_pass": passed})
        finally:
            self.active -= 1

    async def harden(self, brief, proposal):
        self.hardened += 1
        return ToolEvidence(rtl_hash=proposal.rtl_hash, stage="physical", passed=True,
                            metrics=dict.fromkeys(SIGNOFF_METRICS, 0), gds_path="/test/counter.gds")


async def run_council(tmp_path, backend=None, runner=None, **kwargs):
    settings = Settings(runs_dir=tmp_path, llm_backend="test", model="test:asic", agents=2)
    runner = runner or FakeRunner()
    runner.root, runner.settings = tmp_path, settings
    log = RunManager(tmp_path).create_run("4-bit counter", "test", "test:asic", ["agent1", "agent2"], 1, 1)
    engine = AsicEngine("4-bit counter", log, log.run_dir, settings=settings,
                        backend=backend or AsicTestBackend(), runner=runner,
                        agents=2, max_rounds=1, max_fix_rounds=1, **kwargs)
    return await engine.run(), engine, log


async def test_asic_parallel_fix_and_immutable_bench(tmp_path):
    runner = FakeRunner()
    state, engine, log = await run_council(tmp_path, AsicTestBackend("test:flawed"), runner)
    assert state.status == "resolved" and state.mode == "asic"
    assert runner.peak == 2 and runner.hardened == 1 and len(runner.benches) == 1
    assert engine.data.decisions[0]["phase"] == "fix"
    assert not state.report_path and not (log.run_dir / "report.html").exists()
    assert (log.run_dir / "fabric.jsonl").exists()
    payload = build_asic_report(state, log.run_dir, pdf=False)
    assert payload["path"] and (log.run_dir / "report.html").exists()


class UnsupportedReviews(AsicTestBackend):
    async def run_step(self, *args, **kwargs):
        result = await super().run_step(*args, **kwargs)
        if json.loads(args[1])["step"] == "review":
            for verdict in result.output.verdicts:
                verdict.evidence_ids = ["invented"]
        return result


async def test_invented_evidence_cannot_select_or_harden(tmp_path):
    runner = FakeRunner()
    state, _, _ = await run_council(tmp_path, UnsupportedReviews(), runner)
    assert state.status == "unresolved" and runner.hardened == 0


@pytest.mark.parametrize("missing_cli", [True, False])
async def test_no_docker_generates_sources_without_claiming_verification(tmp_path, monkeypatch, missing_cli):
    runner = DockerAsicRunner(Settings(), tmp_path / "eda")
    monkeypatch.setattr(runner, "cli_available", lambda settings: not missing_cli)
    calls = []

    async def unavailable(argv, *args, **kwargs):
        calls.append(argv)
        return 1, "Cannot connect to the Docker daemon"

    async def forbidden(*args, **kwargs):
        pytest.fail("Source generation must never execute an EDA container")

    monkeypatch.setattr(runner, "_command", unavailable)
    monkeypatch.setattr(runner, "_container", forbidden)
    state, engine, log = await run_council(tmp_path, runner=runner)
    assert state.status == "unresolved" and engine.data.source_only
    assert len(engine.data.proposals) == 2 and not engine.data.decisions
    assert not engine.data.final_evidence_id and not state.report_path
    assert "Docker is needed for synthesis and simulation" in state.outcome
    for proof in engine.data.evidence.values():
        assert proof.stage == "source" and not proof.passed and not proof.metrics and not proof.gds_path
        assert (tmp_path / proof.directory / "design.sv").exists()
        assert (tmp_path / proof.directory / "tb.sv").exists()
    assert len(calls) == (0 if missing_cli else 1)
    assert any(e.kind == "AsicProgress" and "only Verilog/SystemVerilog" in e.payload["text"] for e in log.read())


async def test_image_failure_does_not_silently_switch_to_source_only(tmp_path):
    class BrokenImage(FakeRunner):
        async def prepare(self):
            raise RuntimeError("Could not pull the ASIC tool image")

    state, engine, _ = await run_council(tmp_path, runner=BrokenImage())
    assert state.status == "failed" and not engine.data.source_only and not engine.data.proposals


async def test_stop_cancels_active_eda(tmp_path):
    class SlowRunner(FakeRunner):
        async def prepare(self):
            await asyncio.sleep(60)

    task = asyncio.create_task(run_council(tmp_path, runner=SlowRunner()))
    await asyncio.sleep(0.05)
    task.cancel()
    state, _, log = await task
    assert state.status == "stopped" and log.read()[-1].kind == "AsicUpdated"
    assert not (log.run_dir / ".lock").exists()


def test_signoff_requires_every_measured_check():
    metrics = dict.fromkeys(SIGNOFF_METRICS, 0)
    assert signoff_errors(metrics) == []
    assert signoff_errors({**metrics, "route__drc_errors__iter:0": 12}) == []
    assert signoff_errors({**metrics, "timing__setup_vio__count__corner:slow": 1})
    metrics.pop(SIGNOFF_METRICS[0])
    assert "missing required" in signoff_errors(metrics)[0]
    for value in (1, float("nan"), "0", False):
        assert signoff_errors({**dict.fromkeys(SIGNOFF_METRICS, 0), SIGNOFF_METRICS[0]: value})


@pytest.mark.parametrize("bad", ['`include "secret"', '$system("whoami");', '$readmemh("secret", mem);'])
def test_rtl_cannot_read_files_or_execute_commands(bad):
    brief = AsicBrief(title="Counter", specification="count", testbench='module tb; initial begin $fatal; $display("CC_ASIC_PASS"); end endmodule')
    with pytest.raises(ValueError):
        check_sources(brief, "module cc_top; " + bad + " endmodule")


def test_proposal_cannot_control_output_path():
    with pytest.raises(ValidationError):
        AsicProposal(id="../../escape", label="bad", rationale="bad", rtl="module cc_top; endmodule")


def test_wsl_mounts_preserve_spaces_and_reuse_native_cache():
    assert wsl_mount_path(r"C:\Project Files\run", "Ubuntu") == "/mnt/c/Project Files/run"
    assert wsl_mount_path(r"\\wsl.localhost\Ubuntu\home\user\pdk", "Ubuntu") == "/home/user/pdk"
    with pytest.raises(ValueError):
        wsl_mount_path(r"\\server\share\pdk", "Ubuntu")


async def test_timeout_reaps_client_even_if_container_cleanup_fails(tmp_path, monkeypatch):
    class Process:
        stdout = asyncio.StreamReader()
        returncode = None

        def kill(self):
            self.returncode = -9

        async def wait(self):
            return self.returncode

    process, calls = Process(), []

    async def create(*argv, **kwargs):
        calls.append(argv)
        if len(calls) > 1:
            raise OSError("engine unavailable during cleanup")
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    runner = DockerAsicRunner(Settings(), tmp_path)
    with pytest.raises(TimeoutError):
        await runner._command(["docker", "run"], tmp_path / "log", 0.01, "neurocircuits-asic-test")
    assert process.returncode == -9
    assert calls[1] == ("docker", "rm", "-f", "neurocircuits-asic-test")


@pytest.mark.parametrize("argv", [["run", "4-bit counter", "--asic"], ["--asic", "run", "4-bit counter"]])
def test_asic_flag_preserves_cli_routing(monkeypatch, argv):
    seen = []
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.append(args) or 0)
    assert cli.main(argv) == 0
    assert seen[0].asic and not seen[0].report


@pytest.mark.parametrize("value", ["-1", "0", "nan", "inf"])
def test_invalid_clock_rejected(monkeypatch, value):
    monkeypatch.setattr(cli, "cmd_run", lambda args: pytest.fail("invalid clock reached runner"))
    with pytest.raises(SystemExit):
        cli.main(["run", "counter", "--asic", "--clock-period", value])
