"""Docker-backed evidence. A model may submit RTL, never host commands or flow scripts."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from circuit_council.asic.models import AsicBrief, AsicProposal, ToolEvidence
from circuit_council.config import Settings

DOCKER_REQUIRED_MESSAGE = (
    "Docker is needed for synthesis and simulation. Without a working Docker engine, "
    "only Verilog/SystemVerilog files will be generated; they will not be verified."
)


class DockerUnavailable(RuntimeError):
    """Docker is absent or its engine cannot be reached; source generation is still possible."""

# Executed inside the release container, with fixed filenames and no shell interpolation.
VERIFY_SCRIPT = r'''
import json, pathlib, subprocess, sys
top = sys.argv[1]
def run(args):
    p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout, flush=True)
    if p.returncode:
        sys.exit(p.returncode)
run(["iverilog", "-g2012", "-s", "tb", "-o", "simulation", "design.sv", "tb.sv"])
p = subprocess.run(["vvp", "simulation"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print(p.stdout, flush=True)
if p.returncode or "CC_ASIC_PASS" not in p.stdout:
    sys.exit(2)
run(["yosys", "-Q", "-T", "-p", "read_verilog -sv design.sv; hierarchy -check -top " + top + "; synth -top " + top + "; check -assert; write_json synthesis.json"])
netlist = json.loads(pathlib.Path("synthesis.json").read_text())
cells = len(netlist["modules"][top].get("cells", {}))
pathlib.Path("verification.json").write_text(json.dumps({"functional_pass": True, "synthesis_pass": True, "cell_count": cells}))
'''

SIGNOFF_METRICS = (
    "route__drc_errors", "magic__drc_error__count", "design__lvs_error__count",
    "klayout__drc_error__count", "route__antenna_violation__count",
    "timing__setup_vio__count", "timing__hold_vio__count",
)
UNSAFE_RTL = re.compile(r'`\s*(?:include|uselib)|\$(?:system|fopen|fwrite|fdisplay|readmemh|readmemb|writememh|writememb|load|shell)\b', re.I)


def check_sources(brief: AsicBrief, rtl: str) -> None:
    """Reject host-facing constructs; compilation/simulation remain the actual correctness checks."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", brief.top):
        raise ValueError("invalid top module name")
    if len(rtl) > 100000 or UNSAFE_RTL.search(rtl) or UNSAFE_RTL.search(brief.testbench):
        raise ValueError("RTL/testbench cannot include files, execute commands, or perform file I/O")
    if not re.search(r"\bmodule\s+" + re.escape(brief.top) + r"\b", rtl):
        raise ValueError(f"RTL must define the agreed top module {brief.top}")
    if not re.search(r"\bmodule\s+tb\b", brief.testbench) or "$fatal" not in brief.testbench or "CC_ASIC_PASS" not in brief.testbench:
        raise ValueError("the reference testbench must define tb, assert failures with $fatal and print CC_ASIC_PASS on success")


def signoff_errors(metrics: dict[str, Any]) -> list[str]:
    errors = []
    for base in SIGNOFF_METRICS:
        # Iteration counters describe intermediate routing, not final signoff.
        # Corner counters are final timing checks and must all pass.
        values = [v for k, v in metrics.items() if k == base or k.startswith(base + "__corner:")]
        if not values:
            errors.append(f"missing required signoff metric: {base}")
        elif any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v != 0 for v in values):
            errors.append(f"{base}: {values} (must be measured as zero)")
    return errors


def wsl_mount_path(resolved: str, distro: str) -> str:
    """Translate Windows drive paths and this distribution's WSL UNC paths."""
    drive = re.match(r"^([A-Za-z]):[\\/]", resolved)
    if drive:
        return "/mnt/" + drive[1].lower() + resolved[2:].replace("\\", "/")
    parts = resolved.replace("\\", "/").split("/")
    if len(parts) >= 5 and parts[:2] == ["", ""] and parts[2].lower() in {"wsl.localhost", "wsl$"} and parts[3].lower() == distro.lower():
        return "/" + "/".join(parts[4:])
    raise ValueError("WSL container mounts require a Windows drive path or a UNC path in the configured WSL distribution")


class DockerAsicRunner:
    def __init__(self, settings: Settings, root: Path, progress: Callable[[str], None] | None = None):
        self.settings = settings
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.progress = progress or (lambda line: None)
        self._jobs = asyncio.Semaphore(settings.asic_jobs)
        self._locks: dict[str, asyncio.Lock] = {}
        self._cache: dict[str, ToolEvidence] = {}
        self.source_only = False

    @staticmethod
    def cli_available(settings: Settings) -> bool:
        executable = "wsl" if os.name == "nt" and settings.asic_wsl_distro else "docker"
        return shutil.which(executable) is not None

    async def prepare(self) -> None:
        executable = "wsl" if os.name == "nt" and self.settings.asic_wsl_distro else "docker"
        if not self.cli_available(self.settings):
            raise DockerUnavailable(f"{executable} CLI not found. {DOCKER_REQUIRED_MESSAGE}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]*", self.settings.asic_image):
            raise ValueError("invalid ASIC container image")
        try:
            code, tail = await self._command(["docker", "info", "--format", "{{.ServerVersion}}"], self.root / "docker.log", 20)
        except (OSError, TimeoutError) as exc:
            raise DockerUnavailable(f"Docker engine is unavailable: {exc}. {DOCKER_REQUIRED_MESSAGE}") from exc
        if code:
            raise DockerUnavailable("Docker engine is unavailable; start Docker Desktop or the configured WSL Docker service. " + tail[-500:])
        code, _ = await self._command(["docker", "image", "inspect", self.settings.asic_image], self.root / "image.log", 20)
        if code:
            self.progress(f"Pulling {self.settings.asic_image}; the first download can take several minutes.")
            code, tail = await self._command(["docker", "pull", self.settings.asic_image], self.root / "image.log", 900)
            if code:
                raise RuntimeError("Could not pull the ASIC tool image: " + tail[-1000:])

    def _docker_argv(self, argv: list[str]) -> list[str]:
        if os.name == "nt" and self.settings.asic_wsl_distro:
            return ["wsl", "-d", self.settings.asic_wsl_distro, "--", "/usr/bin/docker", *argv[1:]]
        return argv

    def _mount_path(self, path: Path) -> str:
        resolved = str(path.resolve())
        if os.name == "nt" and self.settings.asic_wsl_distro:
            return wsl_mount_path(resolved, self.settings.asic_wsl_distro)
        return resolved

    async def _command(self, argv: list[str], log_path: Path, timeout: float, container: str | None = None) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(*self._docker_argv(argv), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        tail, last = "", 0.0

        async def consume():
            nonlocal tail, last
            assert proc.stdout is not None
            with log_path.open("w", encoding="utf-8") as fh:
                while chunk := await proc.stdout.read(4096):
                    text = chunk.decode("utf-8", errors="replace")
                    fh.write(text)
                    fh.flush()
                    tail = (tail + text)[-8000:]
                    if time.monotonic() - last > 0.5:
                        last = time.monotonic()
                        lines = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).splitlines()
                        if lines:
                            self.progress(lines[-1][:240])
            return await proc.wait()

        try:
            return await asyncio.wait_for(consume(), timeout), tail
        except (TimeoutError, asyncio.CancelledError):
            try:
                if container:
                    with contextlib.suppress(OSError):
                        cleanup = await asyncio.create_subprocess_exec(*self._docker_argv(["docker", "rm", "-f", container]), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                        try:
                            await asyncio.wait_for(cleanup.wait(), 10)
                        except TimeoutError:
                            cleanup.kill()
                            await cleanup.wait()
            finally:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()
            raise

    async def _container(self, directory: Path, command: list[str], *, physical: bool = False) -> tuple[int, str]:
        name = "neurocircuits-asic-" + uuid.uuid4().hex[:16]
        argv = ["docker", "run", "--rm", "--name", name, "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--cpus", str(self.settings.asic_cpus), "--memory", f"{self.settings.asic_memory_gb}g",
                "--pids-limit", "512", "--mount", f"type=bind,source={self._mount_path(directory)},target=/work", "--workdir", "/work"]
        if hasattr(os, "getuid"):
            argv += ["--user", f"{os.getuid()}:{os.getgid()}"]
        if physical:
            self.settings.asic_pdk_root.mkdir(parents=True, exist_ok=True)
            argv += ["--mount", f"type=bind,source={self._mount_path(self.settings.asic_pdk_root)},target=/pdk"]
        else:
            argv += ["--network=none"]
        argv += ["--env", "HOME=/tmp", self.settings.asic_image, *command]
        async with self._jobs:
            return await self._command(argv, directory / ("flow.log" if physical else "verify.log"),
                                       self.settings.asic_flow_timeout_s if physical else self.settings.asic_tool_timeout_s, name)

    def directory(self, brief: AsicBrief, rtl: str) -> Path:
        digest = hashlib.sha256((brief.model_dump_json() + rtl).encode()).hexdigest()
        return self.root / digest

    async def verify(self, brief: AsicBrief, rtl: str) -> ToolEvidence:
        directory = self.directory(brief, rtl)
        key = directory.name
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key in self._cache:
                return self._cache[key].model_copy(deep=True)
            proof = ToolEvidence(rtl_hash=hashlib.sha256(rtl.encode()).hexdigest(), stage="rtl", directory=str(directory))
            try:
                check_sources(brief, rtl)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "design.sv").write_text(rtl, encoding="utf-8")
                (directory / "tb.sv").write_text(brief.testbench, encoding="utf-8")
                if self.source_only:
                    proof.stage = "source"
                    proof.errors = [DOCKER_REQUIRED_MESSAGE]
                    self._cache[key] = proof
                    return proof.model_copy(deep=True)
                (directory / "verify.py").write_text(VERIFY_SCRIPT, encoding="utf-8")
                proof.log_path = str(directory / "verify.log")
                code, tail = await self._container(directory, ["python3", "verify.py", brief.top])
                if code:
                    proof.errors = [f"RTL verification failed (exit {code}): {tail[-3000:]}"]
                else:
                    proof.metrics = json.loads((directory / "verification.json").read_text())
                    proof.passed = proof.metrics.get("functional_pass") is True and proof.metrics.get("synthesis_pass") is True
            except (OSError, ValueError, TimeoutError) as exc:
                proof.errors = [f"{type(exc).__name__}: {exc}"]
            self._cache[key] = proof
            return proof.model_copy(deep=True)

    async def harden(self, brief: AsicBrief, proposal: AsicProposal) -> ToolEvidence:
        fast = await self.verify(brief, proposal.rtl)
        if not fast.passed:
            return fast
        directory = Path(fast.directory) / ("implementation-" + proposal.id)
        directory.mkdir(exist_ok=True)
        (directory / "design.sv").write_text(proposal.rtl, encoding="utf-8")
        config = {
            "DESIGN_NAME": brief.top, "VERILOG_FILES": ["dir::design.sv"], "CLOCK_PORT": brief.clock_port,
            "CLOCK_PERIOD": brief.clock_period_ns, "FP_CORE_UTIL": proposal.core_utilization,
            "PL_TARGET_DENSITY_PCT": proposal.placement_density, "FP_SIZING": "absolute", "DIE_AREA": [0, 0, 200, 200],
        }
        (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        proof = ToolEvidence(rtl_hash=proposal.rtl_hash, stage="physical", directory=str(directory), log_path=str(directory / "flow.log"))
        try:
            code, tail = await self._container(directory, ["python3", "-m", "librelane", "--flow", "Classic", "--pdk-root", "/pdk",
                                                          "--pdk", self.settings.asic_pdk, "--run-tag", "final", "--save-views-to", "/work/final", "config.json"], physical=True)
            states = sorted(directory.glob("runs/final/**/state_out.json"), key=lambda p: p.stat().st_mtime)
            if states:
                proof.metrics = json.loads(states[-1].read_text()).get("metrics", {})
            gds = sorted((directory / "final").rglob("*.gds"))
            if gds:
                proof.gds_path = str(gds[0])
            proof.errors = signoff_errors(proof.metrics)
            if code:
                proof.errors.insert(0, f"LibreLane exited {code}: {tail[-3000:]}")
            if not proof.gds_path:
                proof.errors.append("No final GDS artifact was produced")
            proof.passed = not proof.errors
        except (OSError, ValueError, TimeoutError) as exc:
            proof.errors = [f"{type(exc).__name__}: {exc}"]
        return proof
