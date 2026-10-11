# Library notes — verified API cheat-sheet

Verified 2026-10-09 with `$PY` = `/Users/aakhashkaushik/opt/anaconda3/envs/circuit-council/bin/python` (3.12.15):
claude-agent-sdk 0.2.165, pydantic-ai 2.55.0, spicelib 1.6.4, schemdraw 0.23, fastapi 0.143.0, starlette 1.7.0,
uvicorn 0.54.0, ngspice 47. Everything below marked **[run]** was executed with that interpreter; **[docs]** means
taken from the official docs but not executed; **[unverified]** means neither. Scripts live in the session
scratchpad only; nothing here needs new packages.

---

## 1. claude-agent-sdk 0.2.165

Docs: https://code.claude.com/docs/en/agent-sdk/python , .../structured-outputs , .../custom-tools

### Imports (all top-level) [run]
```python
from claude_agent_sdk import (
    query, ClaudeAgentOptions, tool, create_sdk_mcp_server, ToolAnnotations,
    AssistantMessage, UserMessage, SystemMessage, ResultMessage, RateLimitEvent, StreamEvent,
    TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock,
    ClaudeSDKError, CLINotFoundError, CLIConnectionError, ProcessError, CLIJSONDecodeError, ResultError,
)
```
`query(*, prompt: str | AsyncIterable[dict], options: ClaudeAgentOptions | None = None, transport=None) -> AsyncIterator[Message]`.
One `query()` = one fresh CLI subprocess and one session.

### Which `claude` binary runs [run]
- The pip package **bundles its own CLI**: `site-packages/claude_agent_sdk/_bundled/claude` (reports
  `claude_code_version: 2.1.294`). `_find_cli()` prefers the bundled binary over `shutil.which("claude")`.
- `which claude` on this machine is `/Applications/cmux.app/Contents/Resources/bin/claude` (2.1.296). It is only
  used if you pass `cli_path=...`. Both worked. Default (bundled) is fine; `CC_AGENT_SDK_CLI_PATH` → `cli_path`.
- Auth: init message showed `apiKeySource: 'none'` → it used the Claude Code subscription login. No key needed.
- `env=` is **merged over** `os.environ` (minus `CLAUDECODE`), and `CLAUDE_CODE_ENTRYPOINT=sdk-py` is set unless you
  override it. `load_timeout_ms` default 60000.

### ClaudeAgentOptions fields we use (dataclass, all keyword) [run]
```python
opts = ClaudeAgentOptions(
    system_prompt=ROLE_PROMPT,            # plain str is accepted → `--system-prompt`
    model="sonnet",                       # alias ok; resolved to claude-sonnet-5-5 in the run
    fallback_model=None,                  # str | None → `--fallback-model`
    mcp_servers={"spice": server},        # dict[name, McpSdkServerConfig]
    allowed_tools=["mcp__spice__*"],      # wildcard per server works
    tools=[],                             # [] → `--tools ""` = no built-ins (init.tools was just StructuredOutput + ours)
    disallowed_tools=["Bash","Read","Write","Edit","Glob","Grep","WebSearch","WebFetch","Agent"],
    setting_sources=[],                   # don't load ~/.claude / project settings
    strict_mcp_config=True,               # NOT in SPEC — see gotcha below
    permission_mode="dontAsk",            # Literal['default','acceptEdits','plan','bypassPermissions','dontAsk','auto']
    max_turns=8, max_budget_usd=0.50,     # `--max-turns`, `--max-budget-usd`
    output_format={"type": "json_schema", "schema": Model.model_json_schema()},
    cli_path=None, env={"CLAUDE_AGENT_SDK_CLIENT_APP": "circuit-council"},
)
```
Other useful fields exist: `cwd`, `effort`, `thinking`, `include_partial_messages`, `stderr: Callable[[str],None]`.

### Tools: `@tool` + `create_sdk_mcp_server` [run]
```python
from typing import Annotated, Any, TypedDict
@tool("add", "Add two integers", {"a": int, "b": Annotated[int, "second addend"]})   # dict type-map → all keys required
async def add(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps({"sum": args["a"] + args["b"]})}]}

class SimIn(TypedDict, total=False):      # TypedDict → __required_keys__ respected (total=False = all optional)
    design_id: str; analysis: str
@tool("simulate", "Run analysis", SimIn) ...
@tool("solve", "…", {"type": "object", "properties": {...}, "required": [...]})     # raw JSON schema passes through
                                                                                    # (needs "type" AND "properties")
server = create_sdk_mcp_server(name="spice", version="0.1.0", tools=[add, ...])    # McpSdkServerConfig {type:'sdk',name,instance}
```
- Handler signature is `async def f(args: dict) -> dict`. Return `{"content": [...], "is_error": bool}`; the SDK forwards
  **only** `content` and `is_error` (mapped to MCP `isError`). Text blocks: `{"type":"text","text":...}`; image blocks
  `{"type":"image","data":<base64>,"mimeType":...}`. `structuredContent` is not supported from Python in-process tools.
- An uncaught exception in a handler becomes an `isError` result the model reads; the run continues. Prefer returning
  `is_error: True` with a composed message (e.g. `"budget exhausted"`).
- Type map supports `str,int,float,bool,list,dict`, `Annotated[T, "desc"]`, nested TypedDict; unknown → `"string"`.
  Enums/ranges/optional keys need the JSON-schema form.
- `ToolAnnotations(readOnlyHint=True)` lets Claude batch calls (`annotations=` kwarg).
- Tool names on the wire: `mcp__{server}__{tool}` — observed `mcp__spice__add`.

### The loop and the message types [run]
```python
async for m in query(prompt=user_prompt, options=opts):
    if isinstance(m, SystemMessage) and m.subtype == "init":   # m.data: tools, mcp_servers, model, permissionMode, session_id, claude_code_version, apiKeySource
        ...
    elif isinstance(m, RateLimitEvent):                           # m.rate_limit_info["status"] in {'allowed','allowed_warning','rejected'}
        info = m.rate_limit_info   # TypedDict: status, resets_at (unix s), rate_limit_type ('five_hour'|'seven_day'|...), utilization, raw
    elif isinstance(m, AssistantMessage):                         # m.model, m.usage (per call), m.content blocks
        for b in m.content:
            if isinstance(b, ToolUseBlock): log(b.id, b.name, b.input)       # includes name='StructuredOutput' at the end
    elif isinstance(m, UserMessage):                              # tool results come back here
        for b in m.content if isinstance(m.content, list) else []:
            if isinstance(b, ToolResultBlock): log(b.tool_use_id, b.is_error, b.content)  # content = list[dict] or str
    elif isinstance(m, ResultMessage):
        ok = m.subtype == "success" and m.structured_output is not None
```
Observed sequence for one step: `SystemMessage(init)` → `RateLimitEvent` → `AssistantMessage[ToolUseBlock mcp__spice__add]`
→ `UserMessage[ToolResultBlock]` → `AssistantMessage[ToolUseBlock StructuredOutput]` → `UserMessage` → `ResultMessage`.

### Real `ResultMessage` observed (success, model="sonnet", max_turns=3) [run]
```
subtype='success'  is_error=False  num_turns=3  duration_ms=2777  duration_api_ms=3358  stop_reason='tool_use'
session_id='8eb49acc-…'  terminal_reason='completed'  errors=None  api_error_status=None  permission_denials=[]
result='{"sum":42,"note":"Done"}'                      # the JSON as text
structured_output={'sum': 42, 'note': 'Done'}          # dict → Model.model_validate(m.structured_output)
total_cost_usd=0.0211583                               # 0.0050 on the strict_mcp_config re-run (less cache write)
usage={'input_tokens': 4, 'cache_creation_input_tokens': 4825, 'cache_read_input_tokens': 1263, 'output_tokens': 147, ...}
model_usage={'claude-haiku-5-5': {'inputTokens': 1192, 'outputTokens': 17, 'cacheReadInputTokens': 0,
                                   'cacheCreationInputTokens': 0, 'costUSD': 0.0001277, 'contextWindow': 1000000, ...},
             'claude-sonnet-5-5': {'inputTokens': 4, 'outputTokens': 147, 'cacheReadInputTokens': 1263,
                                   'cacheCreationInputTokens': 4825, 'costUSD': 0.0210306, 'canonicalModel': 'claude-sonnet-5-5', ...}}
```
- `model_usage` keys are **camelCase** (`ModelUsage` TypedDict: inputTokens, outputTokens, cacheReadInputTokens,
  cacheCreationInputTokens, webSearchRequests, costUSD, contextWindow, maxOutputTokens, canonicalModel, provider).
- A small **haiku side-call** shows up in `model_usage` every run (not ours). For `LLMCallEvent`, sum tokens over all
  models or report the primary model's entry; `total_cost_usd` already includes it.
- `usage` (snake_case) has `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`.

### Error path observed (max_turns=1) [run]
```
ResultMessage: subtype='error_max_turns' is_error=True num_turns=2 result=None structured_output=None
               errors=['Reached maximum number of turns (1)'] terminal_reason='max_turns' total_cost_usd=0.0011143
then query() RAISES: ResultError("Claude Code returned an error result: Reached maximum number of turns (1) (exit code: 1)")
   e.subtype='error_max_turns'  e.errors=[...]  e.result=None  e.api_error_status=None  e.terminal_reason='max_turns'  e.data=<raw dict>
```
- So: the error `ResultMessage` is yielded **and then** `ResultError` (subclass of `ProcessError`) is raised. Wrap the
  whole `async for` in `try/except ResultError`. Subtypes: `success`, `error_max_turns`, `error_during_execution`,
  `error_max_budget_usd`, `error_max_structured_output_retries`. `terminal_reason` ∈ completed/max_turns/api_error/…;
  on `api_error` retry/fallback. A `success` with `structured_output is None` must also be treated as failure.
- **Turn budgeting:** `StructuredOutput` is itself a tool call, so a step with N tool calls needs `max_turns ≥ N+1`
  (+1 more for safety). SPEC 10.3 allows 6 tool calls → `CC_AGENT_SDK_MAX_TURNS=8` is tight but OK.
- Hierarchy: `ClaudeSDKError` → `CLIConnectionError` → `CLINotFoundError(message, cli_path)`; `ClaudeSDKError` →
  `ProcessError(message, exit_code, stderr)` → `ResultError`; `CLIJSONDecodeError(line, original_error)`; `MessageParseError`.

### Gotchas [run]
- Without `strict_mcp_config=True`, the CLI also attaches the user's claude.ai MCP servers (Claude Docs, Gmail, Drive,
  Calendar: `source: 'claudeai'`, status pending) even with `setting_sources=[]`. With it, only `spice` appears. Use it.
- `permission_mode="dontAsk"` + `allowed_tools=["mcp__spice__*"]` + `tools=[]` worked with zero prompts.
- Schema is validated as JSON Schema draft-07; `pydantic` `model_json_schema()` output was accepted as-is.
- `AssistantMessage.error` ∈ authentication_failed/billing_error/rate_limit/invalid_request/server_error/unknown.

---

## 2. pydantic-ai 2.55.0

Docs: https://pydantic.dev/docs/ai/ (old `ai.pydantic.dev` URLs 301-redirect there).

### Imports [run]
```python
from pydantic_ai import (Agent, RunContext, ModelRetry, ModelSettings, ConcurrencyLimitedModel, UsageLimits,
                         UsageLimitExceeded, UnexpectedModelBehavior, ModelAPIError, ModelHTTPError,
                         FallbackExceptionGroup, UserError, capture_run_messages, models)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.function import FunctionModel, AgentInfo
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, RetryPromptPart
from pydantic_ai.usage import RunUsage
```

### Agent / run / result [run]
```python
Agent(model=None, *, output_type=str, instructions=None, system_prompt=(), deps_type=object, name=None,
      model_settings=None, retries: int | AgentRetries | None = None, tools=(), toolsets=None, ...)
# AgentRetries is a TypedDict {"tools": int, "output": int}; plain int applies to both.
agent = Agent("anthropic:claude-sonnet-4-5", output_type=EvaluateOut, retries=2,
              instructions=ROLE_PROMPT, tools=[simulate, budget_left],
              model_settings=ModelSettings(temperature=0.3))        # ModelSettings is a TypedDict
r = await agent.run(user_prompt, deps=step_ctx, usage_limits=UsageLimits(request_limit=50))   # run_sync() also exists
r.output        # validated EvaluateOut instance
r.usage         # PROPERTY, not a method (r.usage() → TypeError 'RunUsage' object is not callable)
r.all_messages()  # list[ModelRequest | ModelResponse]; r.new_messages(); r.response (last ModelResponse)
```
`RunUsage` fields: `input_tokens, output_tokens, cache_write_tokens, cache_read_tokens, requests, tool_calls, cost, details, …`.

### Tool registration [run]
```python
async def simulate(design_id: str, analysis: str) -> dict:          # plain fn: no RunContext → fine in tools=[...]
    """Simulate a design. Returns measurements."""                   # docstring → tool description
async def budget_left(ctx: RunContext[StepCtx]) -> int:              # first param typed RunContext → gets ctx.deps
    return ctx.deps.budget
agent = Agent(model, tools=[simulate, budget_left], deps_type=StepCtx)   # both styles mix in one list
# decorator forms: @agent.tool (RunContext first) / @agent.tool_plain (no ctx)
```
- A tool raising `ModelRetry("…")` sends a `RetryPromptPart` back to the model (counts against `retries`).
- A tool raising any other exception **propagates out of `run()`** (RuntimeError came straight through). The tool
  surface must catch sim errors and return an error payload or raise `ModelRetry`.
- Output validation failing `retries` times raises `UnexpectedModelBehavior("Exceeded maximum output retries (2)")`
  — map to `StepFailed`. Output is delivered via an internal tool named `final_result`.

### Offline test with TestModel — this ran [run]
```python
models.ALLOW_MODEL_REQUESTS = False          # any real provider call raises
class EvaluateOut(BaseModel):
    score: float; hard_fail: bool; argument: str
calls = []
async def simulate(design_id: str, analysis: str) -> dict:
    """Simulate a design."""; calls.append(("simulate", design_id)); return {"gain_db": 12.3}
async def budget_left(ctx: RunContext[dict]) -> int:
    """Remaining budget."""; return ctx.deps["budget"]
agent = Agent(TestModel(), output_type=EvaluateOut, deps_type=dict, retries=2, tools=[simulate, budget_left])
r = await agent.run("Evaluate design D1", deps={"budget": 6})
# r.output == EvaluateOut(score=0.0, hard_fail=False, argument='a'); both tools called once (TestModel calls every tool
# with schema-generated args, then emits a schema-valid output); r.usage == RunUsage(input_tokens=114, output_tokens=28, requests=2, tool_calls=2)
agent2 = Agent(TestModel(custom_output_args={"score": .42, "hard_fail": True, "argument": "rejection too low"}), output_type=EvaluateOut)
with agent.override(model=TestModel(custom_output_args={...})): ...     # swap model inside tests without touching code
def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:   # FunctionModel: fully scripted model
    if len(messages) == 1: return ModelResponse(parts=[ToolCallPart(tool_name="simulate", args={"design_id": "D9", "analysis": "ac"})])
    return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args={"score": .9, "hard_fail": False, "argument": "ok"})])
Agent(FunctionModel(script), output_type=EvaluateOut, tools=[simulate])
with capture_run_messages() as msgs: ...   # msgs = every ModelRequest/ModelResponse of the run
```
`TestModel(call_tools='all' | list[str], custom_output_text=None, custom_output_args=None, seed=0)`.
Set `PYDANTIC_AI_NO_BANNER=1` in tests/CLI to silence the startup banner.

### Models, providers, keys [run]
| string | class | env var required (UserError if missing) |
|---|---|---|
| `anthropic:claude-sonnet-4-5` | `AnthropicModel` | `ANTHROPIC_API_KEY` |
| `openai:gpt-4o-mini` | `OpenAIResponsesModel` (Responses API by default) | `OPENAI_API_KEY` |
| `openrouter:anthropic/claude-sonnet-4` | `OpenRouterModel` | `OPENROUTER_API_KEY` |
| `ollama:llama3.2` | `OllamaModel` | **`OLLAMA_BASE_URL`** (e.g. `http://localhost:11434/v1`), not a key |
| `test` | `TestModel` | none |
`from pydantic_ai.models import infer_model` resolves a string; missing-key errors are raised at construction
(`Agent(...)` / `infer_model`), not at `run()`. Providers: `AnthropicProvider(api_key=, base_url=)`,
`OpenRouterProvider(api_key=)`, `OllamaProvider(base_url=, api_key=)`.

### Fallback / concurrency / errors [run]
```python
FallbackModel(default_model, *fallback_models, fallback_on=(ModelAPIError,))   # strings or Model instances
model = ConcurrencyLimitedModel(FallbackModel("anthropic:…", "openrouter:…"), limiter=4)   # limiter: int | ConcurrencyLimit
# model.model_name == 'fallback:claude-sonnet-4-5,anthropic/claude-sonnet-4'
```
- `ModelAPIError(model_name, message)` ⊃ `ModelHTTPError(status_code, model_name, body, *, headers)`; both ⊂
  `AgentRunError` ⊂ `RuntimeError`. Fallback triggers on these (4xx/5xx, connection errors, timeouts).
- All models failing raises `FallbackExceptionGroup` (an `ExceptionGroup`): catch with `except* ModelAPIError` or
  inspect `.exceptions`. Validation errors do **not** trigger fallback (they retry on the same model).
- `UsageLimits(request_limit=50, tool_calls_limit=None, input_tokens_limit=…, cost_limit=…)` → `UsageLimitExceeded`
  (signature verified; the raise itself not exercised).

---

## 3. spicelib 1.6.4 — RawRead (+ SpiceEditor)

CLAUDE.md basics hold (`get_trace_names()`, `get_trace('v(out)').get_wave()`, lower-cased node names). Additions:

```python
from spicelib import RawRead
r = RawRead("out.raw", verbose=False)                 # verbose=True logs a lot
r.get_raw_properties()   # {'Plotname': 'AC Analysis', 'Flags': 'complex', 'Variables': ['frequency','v(in)','v(out)','i(v1)'], 'Command': 'ngspice-47, Build', ...}
names = r.get_trace_names()                            # ['frequency', 'v(in)', 'v(out)', 'i(v1)']  (AC) / ['time', ...] (tran)
axis = r.get_trace(names[0]).get_wave()                # ← HOW TO GET THE AXIS (see bug below); type Axis
f = axis.real                                          # AC axis is complex128 with denormal junk imag part → take .real
h = r.get_trace("v(out)").get_wave()                   # complex128 for AC; float64 for tran/op
gain_db = 20*np.log10(np.abs(h)); phase_deg = np.degrees(np.angle(h))     # -2.99 dB / -44.9° at 1585 Hz for RC 1k/100n ✔
r.get_steps()            # [0] for ngspice (no .step; always a single step) → ignore step args
r.get_len()              # points in step 0 (41 / 212)
r.get_time_axis()        # tran only; raises IndexError on AC plots ('time' missing)
r.has_axis               # True for AC/tran, False for .op
```
**Bugs/limits found [run]:**
- `r.get_axis()` raises `RuntimeError("This RAW file does not have an axis.")` for **every** ngspice file (PlotData
  `_axis` stays `None` even when `has_axis` is True). Always use `get_trace(names[0]).get_wave()` instead.
- A deck with two analyses (`.ac` + `.tran`) writes two plots into one `.raw`; `RawRead` exposes only the first
  (`r._plots[1]` is private). **Run one analysis per deck / per raw file.**
- `to_dataframe()` needs pandas, which is not installed. Use numpy.
- `.op` raw: no axis, every trace has shape `(1,)`.

SpiceEditor (useful for fault mutations on the compiled netlist) [run]:
```python
from spicelib import SpiceEditor
ed = SpiceEditor("deck.cir")                    # str | Path
ed.get_components()                             # ['R1', 'C1', 'V1']  (prefix filter: get_components('R'))
ed.get_component_value("R1") -> '1k'; ed.get_component_floatvalue("C1") -> 1e-07   # floatvalue fails on '{param}' values
ed.set_component_value("C1", "47n"); ed.set_component_value("R1", 2200)             # str or number; written as given
ed.set_parameter("rv", "2.2k")                  # rewrites `.param rv= 2.2k`
ed.add_instruction(".option reltol=1e-3 gmin=1e-10")   # appended before .end
ed.save_netlist("deck_mut.cir")                 # original untouched
```

---

## 4. schemdraw 0.23

Docs: https://schemdraw.readthedocs.io/en/stable/

```python
import schemdraw, schemdraw.elements as elm
schemdraw.use('svg')                                   # pure-python SVG backend; no matplotlib needed
d = schemdraw.Drawing(show=False)                      # show=False: never tries to display
d.config(unit=2.0, fontsize=9)                         # also: lw, color, font, bgcolor, margin
d += (inp := elm.Dot(open=True).label('bpf1_in', loc='left'))        # d += elm  or  d.add(elm); both return the element
d += elm.Resistor().right().label('R_bpf1_R1 10k')                   # direction persists; next element starts where last ended
d += (n1 := elm.Dot())
d += elm.Capacitor().right().label('C_bpf1_C1 10n')
d += (op := elm.Opamp(leads=True).anchor('in1').label('X_bpf1', loc='center', ofst=(0, -1.0)))   # .anchor(): place op so in1 sits at current point
d += elm.Line().at((op, 'in2')).left(0.6)              # anchor by (element, 'name') tuple ...
d += elm.Line().down(0.6); d += elm.Dot().label('vref', loc='bottom')
d += elm.Line().at(n1.center).up(1.6)                  # ... or by Point attribute (n1.center, op.in1, op.out)
d += elm.Capacitor().right().tox(op.out).label('C_bpf1_C2 10n')      # .tox/.toy: stretch to an x/y (Element2Term only)
d += elm.Line().toy(op.out).dot()                      # .dot()/.idot(open=False): dot at end/start
d += elm.Resistor().at(n1.center).down().label('R_bpf1_R2 1k', loc='bottom'); d += elm.Ground()
d += elm.Line().at(op.out).right(0.8).dot(open=True).label('bpf1_out', loc='right')
svg: bytes = d.get_imagedata('svg')                    # bytes starting b'<svg xmlns=...'; .decode() for str
d.save('bpf1.svg')                                     # also png/pdf via matplotlib backend
```
Verified facts [run]:
- `Drawing(canvas=None, file=None, show=True, transparent=False, dpi=72)`; `get_imagedata(fmt='svg') -> bytes`.
- Methods on **every** element: `.at(xy | (elem,'anchor'), dx=0, dy=0)`, `.up()/.down()/.left()/.right()`
  (two-terminal elements accept a length arg), `.label(text | list, loc=, ofst=, rotate=, fontsize=, color=)`,
  `.anchor(name)`, `.reverse()`, `.flip()`, `.theta(deg)`, `.drop(name)`, `.hold()`, `.color()`, `.scale()`.
- Only on `Element2Term` (Resistor, Capacitor, Diode, Line, SourceI, SourceV, Gap, Arrow): `.to(xy)`, `.tox(x)`,
  `.toy(y)`, `.length(l)`, `.endpoints(a, b)`, `.dot(open=False)`, `.idot(open=False)`.
- Opamp (`Opamp(sign=None, leads=None)`) anchors: `in1` (top/−), `in2` (bottom/+), `out`, `vd`, `vs`, `n1`, `n2`,
  `n1a`, `n2a`, `center`. After placement use `op.in1`/`op.out` (Points) or `op.absanchors`.
- Ground/Dot anchors: `start, end, center`; Ground and Dot do not advance the cursor. `Dot(open=True)`,
  `Capacitor(polar=True)`, `Diode(fill=True)`, `Label(label='text')`, `Ground(lead=True)`.
- `label(loc=)` ∈ `'top','bottom','left','right','bot','lft','rgt','T','B','L','R'` or an anchor name.
- `'\n'` in a label makes two lines. Element anchors dicts are empty before the element is added to a drawing.

---

## 5. FastAPI WebSocket + TestClient (+ uvicorn)

```python
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
app = FastAPI()
@app.websocket("/ws/runs/{run_id}")
async def ws_run(websocket: WebSocket, run_id: str, since_seq: int = Query(0)):   # path + query params work
    await websocket.accept()
    try:
        for ev in events_since(run_id, since_seq):
            await websocket.send_json(ev)                  # also send_text/send_bytes; receive_text/receive_json/receive_bytes
        while True:
            msg = await websocket.receive_text()           # raises WebSocketDisconnect when the client leaves
            await websocket.send_text(f"echo:{msg}")
    except WebSocketDisconnect:
        unsubscribe(run_id, websocket)
```
Test (sync TestClient, no pytest-asyncio needed) [run]:
```python
from fastapi.testclient import TestClient
client = TestClient(app)
with client.websocket_connect("/ws/runs/abc?since_seq=1") as ws:   # -> WebSocketTestSession
    assert ws.receive_json() == {"run_id": "abc", "seq": 2, "kind": "PhaseStarted"}
    ws.send_text("ping"); assert ws.receive_text() == "echo:ping"
```
Run: `uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False, log_level="info")` or
`$PY -m uvicorn app.main:app --port $CC_PORT --app-dir backend`. `websockets` 16.1 is installed so uvicorn's `ws="auto"` works.
For a fan-out broadcaster keep `set[WebSocket]` per run and `asyncio.Queue`s; `send_json` on a closed socket raises → drop it.
