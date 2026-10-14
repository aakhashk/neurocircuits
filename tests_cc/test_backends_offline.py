"""The two model backends without any network: options, prompts, tool wiring."""

from circuit_council.agents.tools import MeasurementStore, SimulateArgs, ToolSurface
from circuit_council.domain.brief import Brief
from circuit_council.domain.steps import EvaluateOut, FixOut, ProposeOut
from circuit_council.domain.tools import StepBudget
from circuit_council.llm import backend_agent_sdk as sdk
from circuit_council.llm import backend_pydantic_ai as pai
from circuit_council.llm.backends import get_backend
from circuit_council.llm.sdk_tools import ALLOWED_TOOLS, build_mcp_server, tool_input_schema


def test_agent_sdk_options_are_locked_down(tmp_path):
    backend = sdk.AgentSdkBackend()
    surface = ToolSurface(None, MeasurementStore(), tmp_path)
    server = build_mcp_server(surface)
    opts = backend.build_options("agent1", ProposeOut, server, StepBudget(max_tool_calls=4, max_turns=10), "agent", tmp_path)
    assert opts.strict_mcp_config is True and opts.tools == [] and opts.setting_sources == [] and opts.permission_mode == "dontAsk"
    assert "Bash" in opts.disallowed_tools and all(t.startswith("mcp__spice__") or t == "StructuredOutput" for t in ALLOWED_TOOLS)
    assert opts.output_format["type"] == "json_schema" and opts.max_turns == 10
    assert "Agent 1" in opts.system_prompt and "run_checks" in opts.system_prompt and "NE555" in opts.system_prompt
    assert sdk.load_role_prompt("intake").startswith("You turn a plain-English circuit request")
    assert sdk._phase_for(FixOut) == "fix" and sdk._phase_for(Brief) == "brief" and sdk._phase_for(EvaluateOut) == "design"
    assert sdk.neutralise_mentions("see @/etc/passwd and m12") == "see ＠/etc/passwd and m12"
    schema = tool_input_schema(SimulateArgs)
    assert schema["type"] == "object" and "netlist" in schema["properties"] and "$defs" not in schema


def test_pydantic_ai_tools_and_models(tmp_path):
    surface = ToolSurface(None, MeasurementStore(), tmp_path)
    tools = pai.surface_tools(surface)
    assert [t.name for t in tools] == ["simulate", "run_checks", "render_schematic", "part_info"]
    model = pai.resolve_pydantic_model("test")
    assert type(model).__name__ == "TestModel"
    assert "Agent 3" in pai.role_prompt("agent3")
    b = get_backend("pydantic_ai")
    assert b.name == "pydantic_ai"


def test_per_agent_models():
    b = sdk.AgentSdkBackend(models={"agent2": "opus"})
    assert b.resolve_model("agent2") == "opus" and b.resolve_model("agent1") == b.settings.model


def test_get_backend_resolution():
    assert get_backend("test").model_name == "test:canned"
    assert get_backend("test", model_name="test:flawed").flawed is True


def test_asic_backend_uses_restricted_eda_tools(tmp_path):
    from circuit_council.asic.backend import asic_backend
    from circuit_council.asic.models import AsicProposal
    from circuit_council.asic.runner import DockerAsicRunner
    from circuit_council.asic.tools import AsicTools
    from circuit_council.config import Settings

    settings = Settings(model="sonnet", llm_backend="agent_sdk")
    backend = asic_backend(settings)
    tools = AsicTools(DockerAsicRunner(settings, tmp_path), None)
    server = build_mcp_server(tools, name="asic")
    opts = backend.build_options("agent1", AsicProposal, server, StepBudget(), "agent", tmp_path)
    assert opts.allowed_tools == ["mcp__asic__*"]
    assert list(opts.mcp_servers) == ["asic"] and opts.strict_mcp_config
    assert opts.tools == [] and opts.setting_sources == []
    assert "digital ASIC" in opts.system_prompt
    assert [tool.name for tool in pai.surface_tools(tools)] == ["verify_rtl", "flow_info"]
    assert get_backend("pydantic_ai", settings=settings).settings is settings
