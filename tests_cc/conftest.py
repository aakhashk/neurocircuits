"""Shared fixtures: an isolated runs dir and sim cache per session, a reference brief, helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("CC_LLM_BACKEND", "test")
os.environ.setdefault("CC_MODEL", "test:canned")
# the suite is offline whatever the shell or .env says: in-process bus, no Directory, no tracing, .env ignored
os.environ["CC_ENV_FILE"] = "none"
os.environ["CC_FABRIC"] = "local"
os.environ["CC_OBSERVABILITY"] = "off"
os.environ.pop("CC_DIRECTORY_ENDPOINT", None)

from circuit_council.config import reload_settings  # noqa: E402
from circuit_council.domain.brief import AnalysisSpec, Brief, Check, NodeSpec  # noqa: E402
from circuit_council.sim import engine  # noqa: E402

RC_NETLIST = """* RC low-pass 1 kHz
VIN in 0 DC 0 SIN(0 0.5 1k) AC 1
R1 in out 1.59k
C1 out 0 100n
"""


@pytest.fixture(scope="session", autouse=True)
def _isolated_dirs(tmp_path_factory: pytest.TempPathFactory):
    runs = tmp_path_factory.mktemp("runs")
    os.environ["CC_RUNS_DIR"] = str(runs)
    reload_settings()
    engine.set_cache_dir(runs / "_simcache")
    yield
    engine.set_cache_dir(None)


@pytest.fixture
def runs_dir() -> Path:
    return Path(os.environ["CC_RUNS_DIR"])


def rc_brief() -> Brief:
    return Brief(
        title="RC low-pass 1 kHz",
        request="RC low-pass filter with 1 kHz cutoff",
        purpose="pass below 1 kHz",
        nodes=[NodeSpec(name="in", role="input"), NodeSpec(name="out", role="output")],
        supply="none",
        test_conditions=["VIN: 1 Vpp 1 kHz sine at in"],
        analyses=[
            AnalysisSpec(kind="tran", t_stop=5e-3, measure_from=2.5e-3),
            AnalysisSpec(kind="ac", f_start=10, f_stop=1e5, input_node="in"),
            AnalysisSpec(kind="op"),
        ],
        checks=[
            Check(name="cutoff", analysis="ac", node="out", metric="f_3db_hz", comparator="between", value=900, value2=1100),
            Check(name="stopband", analysis="ac", node="out", metric="gain_db", comparator="<", value=-18, at_hz=10000),
            Check(name="swing", analysis="tran", node="out", metric="vpp", comparator="between", value=0.6, value2=0.8),
            Check(name="dc", analysis="op", node="out", metric="v", comparator="<", value=0.01, hard=False),
        ],
    )


@pytest.fixture
def brief() -> Brief:
    return rc_brief()
