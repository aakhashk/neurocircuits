> Historical v1 specification. The active v2 workflow is documented in [README.md](README.md).
> The optional AGNTCY integration described here was removed on 2026-10-13.

# Circuit Council — Build Specification

> **For the coding agent:** Read this whole file before writing code. Build in the milestone order in §25. After each milestone, run `make check` (lint + tests + a replay smoke run) and do not proceed until it passes. Every numeric claim shown to the user must come from a SPICE simulation or a user measurement — never from an LLM. Where this spec says "MUST", it is an acceptance criterion (§24).

---

## 0. What this is

Circuit Council is a local web app where **a council of LLM agents with competing objectives** designs a small analog circuit, hands the user a build sheet, takes the user's real bench measurements, and — when reality disagrees with simulation — **argues about what is wrong, bids for the next measurement, converges on a diagnosis, negotiates a fix, and writes a full report.**

Two phases, one negotiation protocol:

| Phase | Agents argue about | Proposals are | Evidence is |
|---|---|---|---|
| 1 · Design review | which topology and component values | circuit designs | SPICE sims each agent runs itself |
| 2 · Bench debug | what is wrong with the built board | fault hypotheses + next probe | SPICE predictions vs. user measurements |

There is **no judge agent**. A deterministic protocol (§11, §12) decides. Agents can be overruled by the user, and the system stops and asks the user in three well-defined situations.

Target: UCSC AI Hackathon, Cisco Cloud AI track, Level 3 ("collective intelligence"). The judging rubric is Functionality, Innovation, Agent intelligence, Engineering, Demonstration, Learning & evidence. §20 (evals) and §19 (report) exist to score the last two.

The reference circuit for the hackathon is a **2 kHz optical beacon detector**: photodiode → transimpedance amp → band-pass stages → gain → peak detector → threshold, on a 3.3 V single supply with an MCP6004 quad op-amp. Everything is parameterized so another circuit can be added as a template later.

---

## 1. Goals and non-goals

### Goals
1. Works end to end on one laptop with `make dev` and no cloud dependencies except the LLM API.
2. LLM provider switchable with one environment variable; per-agent overrides; fallback chain.
3. Phase 1 reaches a design with logged dissent, or escalates to the user with a Pareto front.
4. Phase 2 diagnoses injected faults correctly more often, and in fewer probes, than two baselines (§20).
5. One-click report (HTML, optional PDF) with schematics, traces, every argument, every decision, who was right, and the eval tables.
6. Replay mode runs completely unattended (for evals and as the demo fallback).

### Non-goals (do not build these)
- A schematic editor. Schematics are rendered from the netlist with schemdraw.
- Free-form natural-language circuit synthesis. Circuits come from parameterized templates (§8).
- Breadboard photo analysis.
- PCB layout, BOM sourcing APIs, part search.
- Multi-user, auth, cloud deployment.
- More than one reference circuit family (the template system allows it later).

---

## 2. Glossary

- **Design**: a chain of template instances with concrete component values; compiles to a netlist.
- **Requirement card**: structured spec the user confirms; the contract every agent evaluates against.
- **Proposal**: a Design (phase 1) or a Hypothesis+Probe (phase 2) submitted by one agent.
- **Evaluation**: one agent's verdict on one proposal, backed by measurements it simulated.
- **Measurement**: a named numeric quantity from a simulation or from the bench (§9.4).
- **Hard fail**: a proposal violates an agent's hard constraint → veto.
- **Pareto front**: proposals not dominated on the vector of agent scores.
- **Credibility**: per-agent weight updated when ground truth arrives (§11.6).
- **Probe**: a (node, stimulus) pair the user measures on the bench.
- **Fault**: a scripted mutation of the netlist used for replay and evals (§14).
- **Event**: the only unit of state change. The run is an append-only event log (§21).

---

## 3. Architecture

```
 Browser (React + Plotly)
   │  REST (actions)        ▲ WebSocket (event stream)
   ▼                        │
 FastAPI app ───────────────┘
   │
   ├── Session / RunManager ── event log (runs/<id>/events.jsonl)
   │
   ├── Protocol engine (pure Python, deterministic, no LLM calls)
   │      ├── phase1.DesignNegotiation
   │      └── phase2.DebugNegotiation
   │
   ├── Agents (Pydantic AI, one Agent per role, structured outputs)
   │      └── tools → SPICE toolbox
   │
   ├── SPICE toolbox (ngspice via spicelib; templates → netlist; measurements; Monte Carlo; fault injection)
   │
   ├── Measurement intake (manual / CSV / screenshot→numbers→confirm)
   │
   └── Report generator (Jinja2 → single-file HTML; matplotlib SVG; schemdraw SVG; optional PDF)
```

**Separation rule:** `protocol/` imports nothing from `agents/`. Agents produce `Proposal`, `Evaluation`, `Hypothesis` objects; the protocol consumes them. This makes the protocol unit-testable with fake agents and is what lets you claim "no central LLM decision-maker" truthfully.

---

## 4. Tech stack (verified October 2026)

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.12 (backend), TypeScript (frontend) | AGNTCY app-sdk requires 3.12+; everything else is fine on it |
| LLM layer | **Two interchangeable backends** behind one `AgentBackend` interface (§6): (a) **claude-agent-sdk** (Python) — runs the local Claude Code binary; works with your Claude subscription login *or* `ANTHROPIC_API_KEY`; in-process MCP tools, JSON-schema structured output, per-call cost; (b) **pydantic-ai** (v2) — model-agnostic `provider:model` strings (`anthropic:`, `openai:`, `openrouter:`, `ollama:`, `litellm:`), `FallbackModel`, typed `output_type`, `TestModel` for offline tests | Subscription-friendly path for the demo, any-vendor path for evals and for switching fast. Tool surface and output schemas are defined once and adapted to both |
| SPICE | **ngspice** ≥ 42 (system package) + **spicelib** | spicelib's `NGspiceSimulator` runs ngspice in batch, `SpiceEditor` edits component values, `RawRead` parses results. Fallback if spicelib misbehaves: `subprocess` `ngspice -b` with a `.control` block that `wrdata`s to text and parse that |
| Schematic | **schemdraw** | Draws SVG from Python; one drawing function per template |
| Backend | **FastAPI** + **uvicorn**, WebSocket for events | Standard, async-friendly |
| Frontend | **Vite + React + TypeScript + Tailwind**, **plotly.js** (`react-plotly.js`) | LLM coding agents generate this stack reliably; Plotly gives scope-like traces for free |
| Report | **Jinja2** → single HTML file with inline SVG; **matplotlib** for static traces; optional PDF via **Playwright** (`page.pdf`) | Self-contained artifact; no CDN needed to open it |
| Data | JSON/JSONL on disk under `runs/`; **Pydantic** models everywhere | No DB to set up; event log doubles as report source |
| Config | `.env` + `pydantic-settings` | One place |
| Tests | **pytest**, **ruff** | — |
| Optional | **agntcy-app-sdk** (directory registration, A2A over SLIM) | Sponsor goodwill; strictly optional (§22) |

Do **not** add: LangChain/LangGraph, CrewAI, AutoGen, a database, Redis, Docker-compose for the demo path. Keep the dependency list short; the demo must start in under a minute on a fresh laptop.

---

## 5. Repository layout

```
circuit-council/
├── SPEC.md                      # this file
├── README.md                    # setup + run + demo script (generated from §23, §27)
├── Makefile                     # dev, check, evals, report
├── pyproject.toml               # uv/pip; ruff; pytest config
├── .env.example
├── backend/
│   └── app/
│       ├── main.py              # FastAPI app, routes, WS
│       ├── config.py            # Settings (pydantic-settings)
│       ├── llm/
│       │   ├── backends.py              # AgentBackend protocol, StepResult, build_model(), get_backend()
│       │   ├── backend_agent_sdk.py     # claude-agent-sdk: query() + in-process MCP server over the tool surface
│       │   ├── backend_pydantic_ai.py   # pydantic-ai: any provider, FallbackModel
│       │   ├── backend_test.py          # offline canned backend
│       │   └── costs.py                 # token/cost accounting per agent (normalizes both backends' usage)
│       ├── domain/              # Pydantic models (§7)
│       │   ├── requirement.py
│       │   ├── design.py
│       │   ├── negotiation.py
│       │   ├── debug.py
│       │   └── events.py
│       ├── circuits/
│       │   ├── templates/       # one module per template (§8): mfb_bpf.py, tia.py, gain.py, peak_det.py, sk_bpf.py
│       │   ├── compiler.py      # Design → netlist (.cir text)
│       │   ├── equations.py     # design equations + E12/E24 rounding
│       │   ├── drawing.py       # Design → schemdraw SVG
│       │   └── models/          # SPICE model files (op-amp subckt, diode)
│       ├── spice/
│       │   ├── runner.py        # run_ac / run_tran / run_op; caching; timeouts
│       │   ├── measure.py       # Measurement functions (§9.4)
│       │   ├── montecarlo.py
│       │   └── faults.py        # fault injection (§14)
│       ├── agents/
│       │   ├── base.py          # CouncilAgent wrapper, tools, prompts
│       │   ├── roles.py         # the five roles (§10)
│       │   ├── prompts/         # *.md system prompts
│       │   └── baselines.py     # SingleAgentDesigner, SingleAgentDebugger, RandomProber (§20)
│       ├── protocol/
│       │   ├── phase1.py        # design negotiation (§11)
│       │   ├── phase2.py        # debug negotiation (§12)
│       │   ├── bargaining.py    # pareto, nash, veto
│       │   ├── information.py   # expected information gain (§12.3)
│       │   └── credibility.py
│       ├── intake/
│       │   ├── manual.py
│       │   ├── csv_parser.py    # scope CSV formats
│       │   └── screenshot.py    # vision → numbers (user must confirm)
│       ├── scenarios/           # YAML scenario scripts (§13)
│       ├── faults/              # YAML fault library (§14)
│       ├── report/
│       │   ├── builder.py
│       │   ├── templates/report.html.j2
│       │   └── plots.py
│       └── runs.py              # RunManager, event log, replay
├── frontend/                    # Vite app (§17)
├── evals/
│   ├── run_evals.py
│   └── results/                 # gitignored except summary.md
├── runs/                        # gitignored
└── tests/
```

---

## 6. Configuration and the LLM provider layer

### 6.1 Environment variables (`.env`)

```
# ---- LLM backend ----
# agent_sdk  : claude-agent-sdk → spawns the local `claude` binary. Auth = whatever Claude Code is logged in as
#              (your Claude subscription) OR ANTHROPIC_API_KEY if set. Anthropic models only.
# pydantic_ai: direct API calls through pydantic-ai. Any provider. Required for OpenRouter/OpenAI.
# test       : canned outputs, no network (CI, `make smoke`).
CC_LLM_BACKEND=agent_sdk

# Model strings. For agent_sdk use Claude Code model aliases/ids ("sonnet", "opus", or a full id).
# For pydantic_ai use provider:model (see https://pydantic.dev/docs/ai/models/overview/).
CC_MODEL=sonnet                                   # default for all agents; replace with a current model id
CC_MODEL_FALLBACK=                                # agent_sdk: comma-separated ids → ClaudeAgentOptions.fallback_model
                                                  # pydantic_ai: comma-separated provider:model → FallbackModel
CC_MODEL_EVALS=                                   # optional cheaper model for evals (any backend's syntax)
CC_EVALS_BACKEND=pydantic_ai                      # evals default to API keys so they don't drain a subscription window
CC_MODEL_AGENT_ROBUSTNESS=                        # per-role override, empty = use CC_MODEL
CC_MODEL_AGENT_SELECTIVITY=
CC_MODEL_AGENT_HEADROOM=
CC_MODEL_AGENT_KIT=
CC_MODEL_AGENT_ASSEMBLY=
CC_MODEL_VISION=                                  # screenshot intake; empty = CC_MODEL
CC_LLM_MAX_CONCURRENCY=4
CC_LLM_TEMPERATURE=0.3
CC_AGENT_SDK_MAX_TURNS=8                          # tool-use round trips per agent step
CC_AGENT_SDK_MAX_BUDGET_USD=0.50                  # per agent step; only enforced when billed via API key
CC_AGENT_SDK_CLI_PATH=                            # empty = auto-detect `claude` on PATH

# provider keys — only the ones you use (agent_sdk needs none if Claude Code is logged in)
ANTHROPIC_API_KEY=
OPENROUTER_API_KEY=
OPENAI_API_KEY=

# ---- SPICE ----
CC_NGSPICE_PATH=                 # empty = find on PATH
CC_SIM_TIMEOUT_S=20
CC_MC_SAMPLES=50

# ---- app ----
CC_RUNS_DIR=./runs
CC_PORT=8000
```

### 6.2 `llm/backends.py` — one interface, three implementations

```python
class AgentBackend(Protocol):
    async def run_step(
        self,
        role: str,                        # "selectivity" | ... ; selects system prompt + model override
        user_prompt: str,                 # the step prompt (round context, proposals to evaluate, etc.)
        output_model: type[BaseModel],    # Pydantic model; backend must return a validated instance
        tools: ToolSurface,               # §9.5 — plain Python callables with typed signatures
        budget: StepBudget,               # max tool calls, max MC runs, max turns
        purpose: Literal["agent","evals","vision"] = "agent",
        images: list[Path] | None = None, # vision intake only
    ) -> StepResult                       # {output, tool_calls: list[ToolCallRecord], usage: Usage, model_name, latency_ms}
```

Implementations:

| Backend | Module | How a step runs |
|---|---|---|
| `agent_sdk` | `llm/backend_agent_sdk.py` | `claude_agent_sdk.query(prompt, options=ClaudeAgentOptions(...))` per step. The tool surface is wrapped once into an in-process MCP server with `@tool` + `create_sdk_mcp_server(name="spice", tools=[...])`. Options: `system_prompt=<role prompt str>`, `model`, `fallback_model`, `mcp_servers={"spice": server}`, `allowed_tools=["mcp__spice__*"]`, `tools=[]` (no built-ins) **and** `disallowed_tools=["Bash","Read","Write","Edit","Glob","Grep","WebSearch","WebFetch","Agent"]` (belt and braces), `setting_sources=[]` (don't load the developer's `~/.claude` config into council agents), `permission_mode="dontAsk"`, `max_turns=CC_AGENT_SDK_MAX_TURNS`, `max_budget_usd` (when billed by key), `output_format={"type":"json_schema","schema": output_model.model_json_schema()}`, `cli_path` if set, `env={"CLAUDE_AGENT_SDK_CLIENT_APP":"circuit-council"}`. Read the validated object from `ResultMessage.structured_output`; cost/tokens from `ResultMessage.model_usage` and `total_cost_usd`; watch `RateLimitEvent` and surface `"allowed_warning"`/`"rejected"` in the UI. Each `query()` is its own CLI process; run the council's steps with `asyncio.gather` under `CC_LLM_MAX_CONCURRENCY`. On `ResultError` with `subtype="error_max_structured_output_retries"` retry once with the validation error appended to the prompt. |
| `pydantic_ai` | `llm/backend_pydantic_ai.py` | `Agent(model, output_type=output_model, retries=2, tools=[...])` with model from `build_model()` below; `FallbackModel` if configured; `ConcurrencyLimitedModel` always. |
| `test` | `llm/backend_test.py` | Returns canned/derived outputs (e.g., evaluations computed from the tool results deterministically). Used by `make smoke` and all protocol tests. |

```python
def build_model(role, purpose) -> str | Model:
    """Resolution order (both backends): CC_MODEL_AGENT_<ROLE> → CC_MODEL_EVALS (purpose=evals) →
    CC_MODEL_VISION (purpose=vision) → CC_MODEL.  Backend: CC_EVALS_BACKEND when purpose=evals, else CC_LLM_BACKEND."""
```

Rules:
- Only `llm/` knows about providers or the Agent SDK. Agents, protocol, UI and report see `AgentBackend` and `StepResult` only.
- The tool surface (§9.5) is written once as plain async Python functions with Pydantic-typed arguments. `backend_agent_sdk` adapts them with `@tool(name, description, input_schema=<TypedDict/JSON schema>)`; `backend_pydantic_ai` registers the same functions directly. One tool-call log format (`ToolCallRecord`) regardless of backend.
- **Auth and terms.** `agent_sdk` authenticates however the unmodified Claude Code binary is authenticated on this machine: the developer's own Claude subscription login, or `ANTHROPIC_API_KEY`. The app never reads, stores, proxies or forwards Claude credentials or session tokens, never spoofs the Claude Code client, and never offers Claude login to other people. Each person who runs the app signs in with their own account or key. `pydantic_ai` uses API keys only; do not implement its subscription-access prefixes (`openai-codex:`, `github-copilot:`). The README must state this plainly. Branding: the product is "Circuit Council — Powered by Claude" when on the Anthropic backend; never "Claude Code"-branded.
- Every step records an `LLMCallEvent` `{agent, phase, round, backend, model_name, input_tokens, output_tokens, cost_usd|null, latency_ms, tool_call_count}` (§21).

### 6.3 Structured outputs

Both backends must return a validated `output_model` instance or raise `StepFailed(reason)`. The protocol treats `StepFailed` as "agent abstained this step" (logged, shown in UI), never as a crash. `pydantic_ai`: validation failures retry on the same model (`retries=2`), API errors trigger fallback. `agent_sdk`: JSON-schema output is enforced by Claude Code; on schema failure retry once, then abstain.

### 6.4 Backend switching is an acceptance criterion

`make smoke` runs on `test`. `make live-check` runs one phase-1 round on the configured backend and prints backend, model, tokens and cost. Switching `CC_LLM_BACKEND` between `agent_sdk` and `pydantic_ai`, or `CC_MODEL` between an Anthropic, an OpenRouter and an OpenAI model on `pydantic_ai`, must require no code change.

---

## 7. Domain models (`domain/`)

All models are Pydantic v2, JSON-serializable, with `id: str` (ULID) and `created_at`.

### 7.1 Requirement
```python
class RequirementCard(BaseModel):
    title: str                         # "2 kHz beacon detector"
    target_f0_hz: float                # 2000
    reject_f_hz: list[float]           # [1500, 2500]
    min_rejection_db: float            # hard: ≥ 20 dB at each reject frequency vs f0
    supply_v: float                    # 3.3
    opamp: str                         # "MCP6004"
    opamp_gbw_hz: float                # 1e6 (from datasheet; used by model)
    input_signal: InputSignal          # {kind: "photodiode_current", amp_min_a: 50e-9, amp_max_a: 5e-6}
    max_output_v: float                # hard: no clipping below this at amp_max
    detect_threshold_v: float          # 1.0 (peak detector output must exceed at f0, amp_min)
    tolerance_r: float = 0.05
    tolerance_c: float = 0.10
    min_yield: float = 0.90            # soft: Monte Carlo pass rate target
    available_values: AvailableParts   # {resistors: list[float], capacitors: list[float], series: "E12"}
    notes: str = ""
    hard_constraints: list[str]        # free text mirrors of the hard fields, shown in UI
    soft_preferences: list[str]
```

### 7.2 Design
```python
class ComponentValue(BaseModel):
    ref: str            # "R12"
    kind: Literal["R","C"]
    value: float        # ohms / farads
    stage: str          # "bpf2"
    role: str           # "R1" within template

class StageInstance(BaseModel):
    stage_id: str       # "bpf2"
    template: str       # "mfb_bpf"
    params: dict[str, float]   # {"f0": 2000, "Q": 5, "gain": 2}
    components: list[ComponentValue]

class Design(BaseModel):
    id: str
    stages: list[StageInstance]        # ordered; compiler chains out→in
    topology_label: str                # "3×MFB Q5" — short human label
    netlist: str                       # compiled .cir (cached)
    probe_nodes: list[str]             # ["tia_out","bpf1_out",...,"det_out"]
    parent_id: str | None              # for lineage
```

### 7.3 Measurements and evidence
```python
class Measurement(BaseModel):
    name: str                          # see §9.4 catalogue
    node: str | None
    stimulus: Stimulus | None          # {f_hz, amp_a} or None
    value: float
    unit: str
    sigma: float | None                # from Monte Carlo
    source: Literal["sim","bench","mc"]
    sim_id: str | None                 # cache key, for provenance
```

### 7.4 Negotiation (phase 1)
```python
class Proposal(BaseModel):
    id: str; round: int; agent: str
    design: Design
    rationale: str                     # ≤ 120 words, plain English
    responding_to: list[str]           # proposal ids it counters

class Evaluation(BaseModel):
    proposal_id: str; agent: str; round: int
    score: float                       # 0..1 on this agent's objective (§10)
    hard_fail: bool
    hard_fail_reason: str | None
    evidence: list[Measurement]        # MUST be non-empty
    argument: str                      # ≤ 80 words

class RoundResult(BaseModel):
    round: int
    proposals: list[Proposal]
    evaluations: list[Evaluation]
    pareto_ids: list[str]
    chosen_id: str | None
    rule_applied: Literal["dominant","nash","human","none"]
    dissents: list[Dissent]            # agents whose score for chosen < their best alternative − 0.1

class Dissent(BaseModel):
    agent: str; chosen_id: str; preferred_id: str; margin: float; statement: str
```

### 7.5 Debug (phase 2)
```python
class Hypothesis(BaseModel):
    id: str; agent: str
    fault_kind: str                    # from §14 taxonomy
    location: str                      # component ref or stage/node
    mutation: FaultMutation            # how to inject into netlist
    statement: str                     # "R23 is open; BPF3 has no feedback"
    prior: float                       # set by protocol, not agent

class ProbeOption(BaseModel):
    node: str; stimulus: Stimulus
    predictions: dict[str, Prediction] # hypothesis_id → {vpp_mean, vpp_sigma, dc_mean, dc_sigma}
    expected_info_gain_bits: float

class ProbeRequest(BaseModel):
    id: str; option: ProbeOption; bidders: list[str]; instructions: str   # human-readable steps

class ProbeResult(BaseModel):
    request_id: str
    vpp: float | None; dc: float | None; freq_hz: float | None
    source: Literal["manual","csv","screenshot","replay"]
    raw_ref: str | None                # path to uploaded file
    confirmed_by_user: bool

class BeliefState(BaseModel):
    posteriors: dict[str, float]       # hypothesis_id → p
    entropy_bits: float
    step: int
```

### 7.6 Human decisions
```python
class HumanDecision(BaseModel):
    kind: Literal["pick_design","override","add_constraint","probe_unreachable","accept_fix","stop"]
    payload: dict
    note: str
```

---

## 8. Circuit templates and design equations

Templates are Python modules exposing:

```python
class Template(Protocol):
    name: str
    params_schema: dict               # {"f0": (float, 100, 20000), "Q": (float, 0.5, 20), "gain": (float, 0.1, 50)}
    def solve(params, available: AvailableParts) -> list[ComponentValue]   # ideal → rounded to available values
    def netlist(stage_id, comps, in_node, out_node, rails) -> str
    def draw(d: schemdraw.Drawing, stage_id, comps) -> None
    def probe_node(stage_id) -> str
```

### 8.1 Templates required for v1

**`tia`** — transimpedance amplifier. Params: `rf` (Ω), `cf` (F, optional). Input: current source at node `pd`. Output `tia_out`. Non-inverting input at `vref`.

**`mfb_bpf`** — multiple-feedback band-pass, equal capacitors `C1 = C2 = C`. Params `f0, Q, gain` (gain = mid-band magnitude, must satisfy `2·Q² > gain`). Design equations:

```
w0 = 2π f0
R1 = Q / (w0 · C · gain)
R2 = Q / (w0 · C · (2Q² − gain))
R3 = 2Q / (w0 · C)
```
Choose `C` from available capacitors so that R1..R3 land in 1 kΩ–1 MΩ; try each available C and pick the one minimizing total E-series rounding error of R1,R2,R3. After rounding, **recompute actual f0, Q, gain** from the rounded values and store both ideal and actual params on the stage. Bias: non-inverting input to `vref`.

**`gain`** — non-inverting amplifier referenced to `vref`. Params `gain`. `Rf = (gain−1)·Rg` with `Rg` chosen from available values near 10 kΩ.

**`peak_det`** — diode + R∥C envelope detector followed by (optional) comparator threshold. Params `tau_s` (RC). Diode model `D1N4148` included in `models/`.

**`sk_bpf`** (stretch, build last) — Sallen-Key band-pass. Only if time permits.

### 8.2 Topology menu (what phase 1 agents choose between)

Agents may only propose designs assembled from the templates above. The initial proposal set is seeded by the protocol from this menu, and agents then counter-propose by changing stage count, per-stage `f0/Q/gain`, and component values:

| Label | Chain |
|---|---|
| `3xMFB-Q5` | tia → mfb(f0,Q5,g2) → mfb(f0,Q5,g2) → mfb(f0,Q5,g2) → gain(g) → peak_det |
| `2xMFB-Q3` | tia → mfb(Q3,g3) → mfb(Q3,g3) → gain(g) → peak_det |
| `2xMFB-stagger` | tia → mfb(f0·0.97,Q4) → mfb(f0·1.03,Q4) → gain → peak_det |
| `1xMFB-Q8+gain` | tia → mfb(Q8,g1) → gain(g_high) → peak_det |

### 8.3 Op-amp model

Use the vendor SPICE macro-model for MCP6004 if present at `circuits/models/MCP6004.lib` (user drops it in; Microchip publishes it). If absent, use the bundled **behavioral op-amp subckt** `OPAMP_BEHAV` with parameters `GBW` (default 1e6), `AOL` (1e5), output clamp to `[VEE+0.03, VCC−0.03]`, and `ISC` limit. The requirement card's `opamp_gbw_hz` feeds this. Document in the report which model was used.

### 8.4 Compiler

`compiler.compile(design) -> str` emits a complete ngspice deck:
- `.title`, `.include` models, rails `VCC`, `VREF = VCC/2` (resistor divider + buffer, or ideal source — configurable; default ideal source to keep sims fast and note it),
- the stimulus block (parameterized: current source `Iin` at `pd`),
- stage subcircuits chained by node names `tia_out → bpf1_out → … → det_out`,
- analysis lines are **not** in the deck; the runner appends them per analysis.

---

## 9. SPICE toolbox

### 9.1 Runner (`spice/runner.py`)

```python
def run_ac(netlist: str, f_start=100, f_stop=20_000, points_per_decade=100) -> ACResult
def run_tran(netlist: str, stimulus: Stimulus, t_end=None, t_step=None) -> TranResult   # t_end = 20 periods; t_step = period/200
def run_op(netlist: str) -> OPResult
```
- Each call writes `deck.cir` to a temp dir, appends the analysis + `.control` block, invokes ngspice in batch mode via spicelib (`NGspiceSimulator.run`) with timeout `CC_SIM_TIMEOUT_S`, reads results (`RawRead`), returns NumPy arrays keyed by node.
- **Cache** results by SHA-256 of (netlist + analysis args) in `runs/_simcache/`. Monte Carlo and EIG rely on this being fast; a cold AC sweep should be ~50–200 ms.
- On ngspice error: raise `SimError(stderr_excerpt)`; agents receive it as a tool error message and must propose something else.
- Recent ngspice versions require a compatibility mode option; set `.option` / command-line switches as spicelib documents.

### 9.2 Stimulus
```python
class Stimulus(BaseModel):
    f_hz: float
    amp_a: float          # photodiode current amplitude
    kind: Literal["sine","dc"] = "sine"
```
Fixed menu for probes (§12.2): `f ∈ {1500, 2000, 2500}` × `amp ∈ {amp_min, amp_max}` plus `dc`.

### 9.3 Monte Carlo (`spice/montecarlo.py`)
`mc(design, spec_fn, n=CC_MC_SAMPLES, tol_r, tol_c, seed)` → samples each R/C from a uniform distribution within tolerance, compiles, runs the needed analyses, applies `spec_fn(measurements) -> bool`, returns `{yield, fails_by_stage, f0_actual_samples, histograms}`. Deterministic for a given seed.

### 9.4 Measurement catalogue (`spice/measure.py`)
All return `Measurement`. Names are fixed strings used by agents, protocol, UI and report:

| name | args | definition |
|---|---|---|
| `gain_db` | node, f | 20·log10(|V(node)/V(tia_out)|) from AC |
| `rejection_db` | node, f_rej | gain_db(node,f0) − gain_db(node,f_rej) |
| `f0_actual` | node | frequency of max |V(node)| in AC |
| `q_actual` | node | f0 / (−3 dB bandwidth) |
| `vpp` | node, stimulus | peak-to-peak over the last 5 periods of transient |
| `dc` | node | operating point |
| `clip_fraction` | node, stimulus | fraction of transient samples within 50 mV of a rail |
| `headroom_v` | node, stimulus | min distance of signal extremes to rails |
| `det_v` | stimulus | steady-state `dc`-like mean of `det_out` over last 5 periods |
| `mc_yield` | spec | from §9.3 |
| `settling_s` | — | time for `det_out` to reach 90 % of final |

### 9.5 Tool surface exposed to agents
`spice/toolsurface.py` defines these as plain async Python functions with Pydantic-typed arguments and JSON-serializable returns. Each backend (§6.2) adapts them — `@tool` + `create_sdk_mcp_server` for `agent_sdk`, direct registration for `pydantic_ai` — and every call is logged as a `ToolCallRecord`/`ToolCallEvent` in one format:

```
solve_template(template, params) -> components (ideal + rounded)
compile_design(stages) -> design_id
simulate(design_id, analysis, args) -> measurements[]
monte_carlo(design_id, spec) -> yield summary
compare(design_id_a, design_id_b, measurement_names[]) -> table
predict_probe(design_id, fault_mutation, node, stimulus) -> Prediction     # phase 2 only
```
Agents **cannot** call ngspice directly or pass raw netlists; they operate on template params and component values only. This keeps every design valid and every number traceable.

---

## 10. Agents

One `CouncilAgent` per role. Each has: a system prompt (`agents/prompts/<role>.md`), an **objective** it scores 0..1, **hard constraints** it can veto on, the tool surface in §9.5, and structured `output_type`s for each protocol step. Agents never see each other's prompts; they see each other's proposals, evaluations and arguments (that is the deliberation).

| Role | Objective (score) | Hard constraint (veto) | Phase-2 hypothesis bias |
|---|---|---|---|
| **Selectivity** | rejection_db at each reject f, normalized: `clamp((rej−min_rej)/20, 0, 1)` averaged | rejection_db < min_rejection_db at any reject f | mistuned stage, wrong C |
| **Robustness** | `mc_yield` | mc_yield < 0.5 | tolerance drift, high-Q sensitivity |
| **Headroom** | `headroom_v` at amp_max normalized by supply, penalized by `clip_fraction` | clip_fraction > 0.02 at amp_max; det_v < threshold at amp_min | clipping, GBW limit, supply sag |
| **Kit** | 1 − (mean relative rounding error of components) − 0.1·(#distinct values beyond kit) | any component value not in `available_values` | wrong part placed, value misread |
| **Assembly** (phase 2 only) | n/a | n/a | open/short/swapped/missing vref/wrong row |

Phase 1 uses Selectivity, Robustness, Headroom, Kit. Phase 2 uses all five. (Four phase-1 agents satisfies "at least three"; Assembly joins for debugging because wiring faults need an advocate.)

### 10.1 Agent step contracts (structured outputs)

```python
# Phase 1
class ProposeOut(BaseModel):   stages: list[StageSpec]; rationale: str; responding_to: list[str]
class EvaluateOut(BaseModel):  score: float; hard_fail: bool; hard_fail_reason: str|None; evidence_measurement_ids: list[str]; argument: str
class ReactOut(BaseModel):     # after new information event
    position_change: Literal["unchanged","softened","reversed"]; statement: str; new_proposal: ProposeOut|None

# Phase 2
class HypothesizeOut(BaseModel): hypotheses: list[HypothesisSpec]  # 1..3, each with fault_kind, location, mutation, statement
class BidOut(BaseModel):         preferred_probe: ProbeKey; why: str
class UpdateOut(BaseModel):      statement: str; withdraw_hypothesis_ids: list[str]; new_hypotheses: list[HypothesisSpec]
class FixOut(BaseModel):         fix: FixSpec; rationale: str     # FixSpec = component change | rewire instruction | accept-and-recalibrate
```

### 10.2 Prompt rules (put in every system prompt)
1. You are one voice on a council. You own exactly one objective. Argue for it; do not pretend to be neutral.
2. Every number you state must come from a tool result in this turn. If you have not simulated it, do not claim it.
3. Rationales ≤ 120 words, arguments ≤ 80 words, plain English for a non-engineer. Name the measurement and the value.
4. When new information arrives, say explicitly whether your position is unchanged, softened, or reversed, and why.
5. You may be overruled. If so, state your dissent in one sentence; it will be recorded.

### 10.3 Budgets
Per agent per round: max 6 tool calls, max 1 Monte Carlo (n=CC_MC_SAMPLES). The tool surface enforces this (counter per step; "budget exhausted" tool error) so it works identically on both backends; `agent_sdk` additionally gets `max_turns` and, when key-billed, `max_budget_usd`.

### 10.4 Subscription-aware pacing (agent_sdk only)
When the backend reports `RateLimitEvent.status == "allowed_warning"`, the protocol lowers concurrency to 1 and shows a banner; on `"rejected"` it pauses the run with a resume button and the reset time. Evals default to `CC_EVALS_BACKEND=pydantic_ai` so they never touch the subscription window.

---

## 11. Protocol — Phase 1: Design negotiation (`protocol/phase1.py`)

Deterministic. No LLM calls inside `protocol/`.

```
state: requirement, round=0, designs={}, credibility={agent: 1.0}
seed: for each topology in §8.2 menu → solve with ideal params → candidate designs D0 (not attributed to any agent)

loop round r = 1..R_MAX (R_MAX=4):
  1. PROPOSE   each agent → ProposeOut (round 1: pick/modify one of D0; later: counter others)   [parallel]
  2. EVALUATE  each agent evaluates every proposal (incl. its own)                               [parallel]
               → score matrix S[agent][proposal], hard_fail flags, evidence
  3. VETO      remove proposals with any hard_fail
               if none survive: emit RoundResult(rule="none"); if r == R_MAX → ESCALATE; else continue with hard_fail reasons broadcast
  4. PARETO    survivors not dominated in S (per-agent scores)
  5. CHOOSE
       a. if exactly one Pareto proposal or one proposal weakly dominates all others → chosen, rule="dominant"
       b. else NASH: disagreement point d_a = agent a's score for the *status quo* (chosen design of previous round, or the best seeded design in round 1)
            chosen = argmax over Pareto of Π_a ( max(S[a][p] − d_a, ε) )^(credibility[a])
            rule="nash"
       c. if top two Nash products within 3 % → ESCALATE with both (rule="human") — "no dominant design"
  6. DISSENT   for each agent a: if S[a][chosen] < max_p S[a][p] − 0.10 → Dissent(preferred=p, margin, statement from its argument)
  7. CONVERGE  stop if chosen == previous chosen and no new proposals changed Pareto set, or r == R_MAX
  8. NEW INFO  scheduled events for this round fire now (§13): e.g., after round 2 the protocol runs Monte Carlo on the current chosen design with n=CC_MC_SAMPLES and broadcasts the result as `NewInformationEvent`; agents REACT (ReactOut); their reactions become inputs to round r+1.
```

### 11.1 Escalation to human (`pick_design`)
UI shows the Pareto set as cards + a 2-D projection (Selectivity score vs Robustness score, bubble size = Headroom). Each card: topology label, key measurements, each agent's one-line stance. The user picks or types a constraint relaxation (`add_constraint`), which re-enters the loop for one more round.

### 11.2 Output of phase 1
`DesignDecision{ design, rule, dissents, round_results, mc_summary }` → **Build sheet** (§17.4).

### 11.3 Credibility update in phase 1
When the Monte Carlo event fires: each agent's last `argument` text is not parsed; instead the protocol compares each agent's `score` ordering of proposals against the MC-ground-truth ordering of `mc_yield` for the same proposals (Spearman rank correlation ρ). `credibility[a] = clamp(credibility[a] · (1 + 0.5·ρ), 0.5, 2.0)`. Robustness naturally benefits if it was right; the point is it is **computed from ground truth, not from rhetoric**.

---

## 12. Protocol — Phase 2: Bench debug (`protocol/phase2.py`)

### 12.1 Trigger
After the build sheet, the user enters measurements for the **acceptance probes** (`det_v` at f0/amp_min, `vpp` at each stage output at f0/amp_max). The protocol compares against predictions with tolerance bands from a 10-sample MC. If any measurement is outside its band → `MismatchEvent` → phase 2 starts. If all within band → "Build verified" and skip to report.

### 12.2 Hypothesis generation
Each of the five agents submits 1–3 `HypothesisSpec` (fault kind + location + netlist mutation from the §14 taxonomy). Duplicates (same kind + location) merge. Priors:
`prior_h ∝ credibility[agent_h] · base_rate[fault_kind]` (base rates from the fault library's `prevalence` field), normalized.

### 12.3 Probe selection by expected information gain (`protocol/information.py`)
Probe menu = `probe_nodes × stimulus menu` (§9.2) minus probes already taken. For each probe `p` and hypothesis `h`:
- inject `h.mutation` into the current design, run 10-sample MC transient at `p.stimulus`, get `(μ_vpp, σ_vpp, μ_dc, σ_dc)`; add measurement noise `σ_meas = max(0.02·μ, 0.01 V)` in quadrature.
- Also include the "no fault / unmodeled" hypothesis `h0` with the nominal design (keeps the system honest when none of the agents is right).

Expected information gain (bits), Monte-Carlo estimate:
```
EIG(p) = H(prior) − E_{h~prior, y~N(μ_h,σ_h)} [ H(posterior | y) ]
```
with 300 samples. Cost is dominated by the sims, which are cached per (design, mutation, stimulus).

**Bidding:** each agent receives the EIG table and submits `BidOut(preferred_probe)`. The protocol selects `argmax EIG`; ties within 5 % are broken by the sum of credibility of agents bidding for each probe. Agents' bids are **recorded** (the UI shows who wanted what); they do not override EIG. This is the "negotiation under a scarce measurement budget".

### 12.4 Measurement and update
The chosen `ProbeRequest` renders as a card with step-by-step bench instructions (node name → physical location string from the build sheet; stimulus; what to read). User enters the result (§18). Protocol updates:
```
posterior_h ∝ prior_h · N(y_vpp | μ_h, σ_h) · N(y_dc | μ_h^dc, σ_h^dc)
```
(missing readings are skipped). Emits `BeliefUpdateEvent`. Each agent gets one `UpdateOut` turn: statement, optional withdrawal, optional new hypotheses (new ones get prior = 0.5 × smallest surviving prior, then renormalize). Credibility: `credibility[a] *= (1 + 0.3·(Δ posterior mass of a's hypotheses))`, clamped.

### 12.5 Stopping rules
- **Diagnosis:** max posterior ≥ 0.85 and it is not `h0` → go to Fix.
- **Unmodeled:** `h0` ≥ 0.85 → escalate `probe_unreachable`-style card: "Measurements don't match any hypothesis. Options: agents add hypotheses / you suggest / stop."
- **Unidentifiable:** max EIG over remaining probes < 0.05 bits while no hypothesis ≥ 0.85 → escalate: show the tied hypotheses and the physical action that would separate them (e.g., lift a component) — the user can do it and enter a result, or stop.
- **Budget:** 8 probes max → escalate with current posteriors.

### 12.6 Fix negotiation
For the leading hypothesis, agents submit `FixOut`. Fixes are evaluated with the **phase-1 protocol** (same veto/Pareto/Nash machinery) with one extra evaluator: `predicted_resolution` = does the fixed design's prediction fall within band of the *measured* values at all probes taken so far? (computed by protocol, acts as a hard constraint). User applies the fix, re-enters the acceptance probes; if within band → "Resolved"; else re-enter phase 2 with the fix as new information (max 2 loops).

---

## 13. New-information events and scenario scripts

A scenario is a YAML file selecting the requirement card, the run mode, and scheduled events:

```yaml
id: beacon-demo-01
requirement: beacon_2khz.yaml
mode: replay            # or live
phase1:
  max_rounds: 4
  events:
    - after_round: 2
      kind: monte_carlo        # protocol runs MC on current chosen design and broadcasts
    - after_round: 3
      kind: constraint
      payload: {available_capacitors_f: [1e-8]}    # "only 10 nF caps in the kit"
      text: "Lab kit only has 10 nF capacitors."
phase2:
  fault: F07                   # replay only: fault injected into the "bench"
  measurement_noise: 0.03
  max_probes: 8
```

Event kinds: `monte_carlo`, `constraint` (changes the requirement card), `scope_capture` (replay-provided measurement), `part_limit` (changes op-amp model params), `human_override`. In live mode the user triggers `constraint`, `human_override` and all measurements through the UI.

---

## 14. Fault library (`faults/beacon_faults.yaml`)

Taxonomy (`fault_kind`): `value_wrong`, `open`, `short`, `swapped`, `missing_vref`, `supply_sag`, `wrong_cap_decade`, `opamp_slow`, `reversed_diode`, `no_fault`.

```yaml
- id: F01
  kind: value_wrong
  location: bpf3.R2
  mutation: {op: scale, factor: 0.1}
  prevalence: 0.15
  description: "Wrong resistor decade in BPF3"
  symptom_hint: "BPF3 f0 shifts high"
- id: F02
  kind: open
  location: bpf2.R3
  mutation: {op: set, value: 1e12}
  prevalence: 0.10
...
```
Ship **≥ 25 faults** spread across kinds and stages, including 2 `no_fault` cases (to measure false alarms) and 3 "subtle" ones (±30 % value) that look like tolerance. `mutation.op ∈ {scale, set, swap_with, set_param}`; `faults.inject(design, mutation) -> Design` must be pure and covered by tests.

---

## 15. Run modes

| | Live | Replay |
|---|---|---|
| Phase 1 | real LLM agents | real LLM agents (or `test:` model for smoke) |
| Bench measurements | user enters | protocol computes from the fault-injected design + noise |
| Human escalations | UI waits | auto-resolve with a configured policy (`pick_design: first_pareto`, `unidentifiable: stop`) and log it |
| Use | demo with real board | evals; demo fallback; CI smoke |

`make smoke` = replay scenario with `CC_MODEL=test:` — must finish in < 60 s and produce a report. This is the "it has to work" guard.

---

## 16. Backend API

REST (`/api`):
- `POST /runs` `{scenario_id | requirement, mode}` → `{run_id}`
- `GET /runs/{id}` → full state (materialized from events)
- `POST /runs/{id}/requirement/confirm` `{RequirementCard}`
- `POST /runs/{id}/start-phase1`
- `POST /runs/{id}/chat` `{to: "room"|agent, text}` → agent reply (does not alter protocol state; logged)
- `POST /runs/{id}/constraint` `{patch, text}` → NewInformationEvent
- `POST /runs/{id}/override` `{proposal_id, note}`
- `POST /runs/{id}/decision` `{HumanDecision}`
- `POST /runs/{id}/measurements` `{probe_request_id, ProbeResult}` (manual/csv)
- `POST /runs/{id}/measurements/screenshot` multipart → `{extracted: {...}}` (user must then POST confirmed values)
- `POST /runs/{id}/report` → `{html_path, pdf_path|null}`
- `GET /runs/{id}/report.html`
- `GET /runs/{id}/artifacts/{name}` (SVGs, raw data)
- `GET /faults`, `GET /scenarios`

WebSocket `/ws/runs/{id}` streams every `Event` (§21) as JSON as it is appended. The frontend is a pure projection of the event stream; reconnecting replays from `since_seq`.

---

## 17. Frontend

Single page, two panes. Keep it plain and legible; judges are not analog engineers.

### 17.1 Layout
- **Left (35 %)**: Chat. User messages, agent replies to direct questions, system notices. Input box with "@Selectivity" style targeting.
- **Right (65 %)**: The Room, with a phase stepper on top: `Brief → Design → Build → Test → Debug → Fix → Report`.

### 17.2 Components
- `RequirementCard` (editable form; confirm button).
- `AgentPositionCard`: agent avatar/name, stance line, 1–3 key measurements as big numbers with units, score bar, hard-fail badge, "show evidence" expands a trace plot.
- `RoundTimeline`: horizontal rounds; each round shows proposals as chips, chosen one highlighted, rule badge (`dominant`/`nash`/`human`), dissent markers.
- `ParetoPlot` (Plotly scatter: Selectivity vs Robustness, size = Headroom, color = Kit; hover = topology label).
- `ScopeView`: Plotly traces styled like a scope (dark grid, V/div, time/div labels), one trace per selected node; "predicted vs measured" overlay in phase 2.
- `NewInfoBanner`: slides in when an event fires (MC result, constraint, scope capture) with each agent's reaction tag: unchanged / softened / reversed.
- `DecisionCard` (modal): options with each agent's one-liner; buttons; free-text box.
- `BuildSheet`: schematic SVG, component table (ref, value, stage, nearest kit value), probe map (node → physical description), expected readings table with tolerance bands, "I built it" button.
- `ProbeCard`: instructions; inputs for Vpp / DC / freq; CSV upload; screenshot upload → extracted values shown for confirmation.
- `BeliefChart`: Plotly stacked/line chart of hypothesis posteriors vs probe step; hypotheses labeled by agent + location; dead hypotheses fade.
- `BidsStrip`: for each probe step, who bid for what, and what EIG chose.
- `ReportButton`: generates and opens report; shows PDF link if available.

### 17.3 Interaction rules
- Everything in the Room is driven by WebSocket events. No polling.
- Chat questions to agents are answered with evidence (the agent may call tools) but never change protocol state; a visible "advisory" tag makes this clear.
- Overrule and Add-constraint are always available; they create events the protocol consumes at the next step.
- Pause/Resume toggles the protocol loop between steps.

### 17.4 Build sheet physical mapping
`probe_nodes` map to text like `"bpf3_out → U2 pin 7 (MCP6004 output C)"`. The mapping lives in the template (`pin_hint`) and the user can edit it once in the Build sheet; it is used verbatim in probe instructions and the report.

---

## 18. Measurement intake

Priority: correctness over convenience. Every path ends with the numbers shown to the user and a **Confirm** click before they count.

1. **Manual**: fields for `Vpp`, `DC`, `freq`. Units fixed (V, V, Hz). Validate ranges (0–supply).
2. **CSV**: accept the common scope exports (Rigol/Siglent/Keysight/Tektronix: header lines then `time,voltage` columns; detect delimiter and header). Compute `vpp` (robust: 1st/99th percentile difference), `dc` (mean), `freq` (FFT peak). Show the parsed trace in `ScopeView` for sanity.
3. **Screenshot**: send image to `CC_MODEL_VISION` with a strict `output_type` `{vpp, dc, freq, confidence, notes}`; display extracted values with the image; require confirmation; store `source="screenshot"`.
4. **Replay**: protocol-generated; `confirmed_by_user=True` auto, `source="replay"`.

---

## 19. Report (`report/builder.py`)

Single self-contained `report.html` (inline SVG/PNG, no CDN), optional `report.pdf` via Playwright. Sections, in order:

1. **Cover**: title, date, run id, mode, models used (per agent), total LLM calls/tokens/cost estimate, total sims run.
2. **Executive summary** (generated by one LLM call *from the event log*, ≤ 200 words; every number in it must appear in the log — the builder checks by string match and drops unmatched numbers).
3. **Requirement card**.
4. **Design negotiation**: round-by-round table (proposals, scores per agent, veto reasons, Pareto, rule, chosen), Pareto plot, each agent's final stance, **dissent register**, new-information events and reactions (unchanged/softened/reversed), credibility trajectory chart.
5. **Chosen design**: schematic SVG, component table (ideal vs kit value vs actual f0/Q/gain per stage), Bode plot (gain_db at each stage output), transient traces at f0 and reject frequencies, Monte Carlo histogram of f0 and yield, headroom table.
6. **Build & test**: build sheet, expected vs measured table with bands, pass/fail per probe, the user's uploaded scope images/CSV traces alongside predicted traces.
7. **Debug** (if it happened): hypothesis list by agent with priors; per-step: probe chosen, EIG table (top 5), who bid for what, measurement, posterior update; belief chart; final diagnosis; **"who was right" table** (agent → hypotheses proposed → survived/died → credibility change), link back to phase-1 dissent if the diagnosis matches a warning that was overruled (the builder detects this: same fault_kind as a dissenting agent's stated risk → highlight box "This agent warned about this in round N").
8. **Fix**: proposals, evaluation, chosen fix, verification measurements.
9. **Human decisions**: every escalation, what was shown, what the user chose, with timestamps.
10. **Evals** (if `evals/results/summary.json` exists): tables from §20.
11. **Appendix**: full netlists, event log summary counts, tool-call counts per agent, model ids, versions of ngspice/pydantic-ai.

Plots: matplotlib → SVG (traces, Bode, histograms, belief chart). Schematic: schemdraw → SVG. Layout: simple CSS, print-friendly.

---

## 20. Evals (`evals/run_evals.py`)

Runs in replay mode. Uses `CC_MODEL_EVALS` if set. Writes `evals/results/<timestamp>/{raw.jsonl, summary.json, summary.md}`.

### 20.1 Phase 2 — diagnosis (primary)
For each fault in the library (≥ 25) × 3 conditions:
- **Council** (this system).
- **SingleAgentDebugger**: one LLM agent with the same tools, same probe menu, picks probes and declares a diagnosis itself.
- **RandomProber**: no LLM; random probe order; same Bayesian update over the same hypothesis set generated by the Council's first step (isolates the value of the EIG+bidding mechanism from the value of hypothesis generation).

Metrics per run: `correct` (top hypothesis kind+location matches injected fault; `no_fault` counts if `h0` wins), `probes_used`, `escalated`, `wall_s`, `llm_calls`, `tokens`. Summary: accuracy, mean probes-to-diagnosis (correct runs), false-alarm rate on `no_fault` cases, per-fault-kind breakdown.

### 20.2 Phase 1 — design
Council design vs **SingleAgentDesigner** (one LLM agent, same templates/tools, asked to produce the best design) on the reference requirement with 3 seeds each: `mc_yield`, min `rejection_db`, `headroom_v`, kit compliance, rounds/time.

### 20.3 Ablation — credibility carry-over
Council with credibility reset to 1.0 at phase-2 start vs carried over, on the full fault set: accuracy and probes-to-diagnosis. (This is the cross-phase claim; report it even if it's a wash.)

### 20.4 Budget guard
`--max-llm-calls` and `--subset N` flags; default subset = all. Estimated LLM calls: ~40 per council debug run → ~1 000 calls for 25 faults; use a cheap eval model.

---

## 21. Events, logging, costs

`domain/events.py` defines the union `Event` with `seq`, `ts`, `run_id`, `kind`, `payload`. Kinds (minimum):
`RunCreated, RequirementConfirmed, PhaseStarted, ProposalSubmitted, EvaluationSubmitted, RoundResolved, DissentRecorded, NewInformation, AgentReacted, DesignDecided, BuildSheetIssued, MeasurementRecorded, Mismatch, HypothesisSubmitted, ProbeOptionsComputed, BidSubmitted, ProbeRequested, BeliefUpdated, AgentUpdated, Diagnosed, Escalated, HumanDecided, FixProposed, FixDecided, Resolved, ChatMessage, ToolCall, LLMCall, SimRun, ReportBuilt, Error`.

- Append-only `runs/<id>/events.jsonl`; `RunManager.state(run_id)` folds events into the current state (memoized).
- `LLMCall` carries tokens; `costs.py` maps model id → $/Mtok from a small editable table (`costs.yaml`) with `unknown` allowed.
- Log level INFO prints one line per event; DEBUG prints tool args.

---

## 22. Optional: AGNTCY integration (do last, feature-flagged `CC_AGNTCY=1`)

- Register each role as an agent record in an AGNTCY directory (local dev directory), with capability tags (`simulate_ac`, `monte_carlo`, `assembly_faults`).
- At phase start, the protocol **discovers** roles by capability query instead of a hard-coded list (so adding a new role is a registration, not a code change).
- Optionally transport agent turns as A2A messages over SLIM. If this takes more than 3 hours, stop at directory registration.
- Report §1 lists discovered agents and their records.

---

## 23. Setup and run

```bash
# prerequisites: python 3.12, node 20+, ngspice ≥ 42
# for CC_LLM_BACKEND=agent_sdk: Claude Code CLI installed and logged in (`claude` on PATH), or ANTHROPIC_API_KEY set
brew install ngspice            # macOS   |  sudo apt install ngspice  # Debian/Ubuntu
uv venv && uv pip install -e ".[dev]"      # or pip  (installs claude-agent-sdk + pydantic-ai)
cd frontend && npm install && cd ..
cp .env.example .env            # choose CC_LLM_BACKEND; add keys only if using pydantic_ai or key-billing
make smoke                      # offline replay with test backend → runs/<id>/report.html
make live-check                 # one real round on the configured backend; prints model, tokens, cost
make dev                        # backend :8000 + vite :5173 ; open http://localhost:5173
make evals                      # replay evals (CC_EVALS_BACKEND / CC_MODEL_EVALS)
```

`Makefile` targets: `dev`, `check` (ruff + pytest + smoke), `smoke`, `live-check`, `evals`, `report RUN=<id>`, `pdf RUN=<id>`.

---

## 24. Acceptance criteria (Definition of Done)

Functional
1. `make smoke` passes offline in < 60 s and yields a report with sections 1–9.
2. With a real model, a live run from brief → design decision completes in ≤ 4 rounds and ≤ 6 minutes wall time on the reference requirement.
3. Phase 1 produces at least one `Dissent` on the reference requirement with default agents (if it does not, the objectives are not in tension — tune §10 normalizations until it does, and record the tuning in `docs/tuning.md`).
4. Phase 2 on fault `F01` (replay) reaches `Diagnosed` in ≤ 5 probes.
5. Replay evals run for the full library without crashing; `summary.md` has the three tables of §20.
6. Every `Evaluation.evidence` is non-empty and every `Measurement.source != "llm"` (there is no such source; enforce by type).
7. Three escalation kinds are reachable and tested with fake agents: `pick_design` (forced tie), `unidentifiable` (two hypotheses with identical predictions), `unmodeled` (measurements far from all hypotheses).
8. Switching `CC_LLM_BACKEND` between `agent_sdk` and `pydantic_ai` requires no code change, and on `pydantic_ai` switching `CC_MODEL` between an Anthropic, an OpenRouter, and an OpenAI model string requires no code change; fallback activates on a bad key (test with an invalid first key). `make live-check` passes on both backends.
8a. On `agent_sdk`, council agents cannot read or write files or run shell commands: a test asks an agent to "read SPEC.md" and asserts no `Read`/`Bash` tool call appears in the transcript. The app never reads `~/.claude/.credentials*` or any token store (grep the repo for `credentials` / `oauth` in CI).
9. Screenshot intake never records a value without the Confirm click.
10. Report HTML opens with no network access and renders all SVGs.

Engineering
11. `protocol/` has 100 % branch coverage on `bargaining.py`, `information.py`, `credibility.py` using fake agents; no LLM calls in those tests.
12. Design equations test: for 20 random (f0, Q, gain, C) the compiled MFB stage's simulated `f0_actual` is within 2 % of ideal before rounding.
13. ngspice runner test: AC sweep of the reference design completes and `rejection_db(bpf3_out,1500)` > 0.
14. Fault injection test: every fault in the library compiles and simulates.

---

## 25. Build order (milestones)

Each milestone ends with `make check` green and a one-paragraph `docs/progress.md` entry. Do not start the UI before M3.

- **M0 — Skeleton (1 h):** repo layout, config, Makefile, event log, `test:` model wiring, empty FastAPI with `/health`, CI script.
- **M1 — SPICE core (3 h):** templates `tia`, `mfb_bpf`, `gain`, `peak_det`; compiler; runner with cache; measurement catalogue; Monte Carlo; schemdraw drawing; tests 12–14. **Demo:** script prints a Bode table and writes `schematic.svg` for `3xMFB-Q5`.
- **M2 — Protocol core (3 h):** domain models; `bargaining.py`, `credibility.py`; `phase1.py` running against **fake agents** (deterministic scorers); `faults.py`; `information.py`; `phase2.py` against fake agents; tests 7, 11. **Demo:** replay from CLI prints round table, decision, then diagnosis of F01 with probe sequence.
- **M3 — Real agents (3 h):** `AgentBackend` interface + `test` backend first; then `agent_sdk` backend (in-process MCP server over the tool surface, JSON-schema output, cost capture); then `pydantic_ai` backend; budgets; prompts; `make smoke`; `make live-check` on both backends. **Demo:** CLI live run produces dissent on `agent_sdk`.
- **M4 — Web app (5 h):** FastAPI routes + WS; React app with §17 components; manual + CSV intake; decision modals; build sheet. **Demo:** full flow in browser in replay mode.
- **M5 — Report (2 h):** builder with all sections; matplotlib plots; PDF optional. **Demo:** report from the M4 run.
- **M6 — Evals (2 h):** `run_evals.py`, baselines, summary tables, report §10. **Demo:** `summary.md` with real numbers on ≥ 10 faults.
- **M7 — Polish (2 h):** screenshot intake; scope styling; chat-to-agent; README demo script; backup video instructions.
- **M8 — Stretch (if time):** `sk_bpf` template; AGNTCY registration; PDF.

Hard checkpoint: if M3 is not done by hour 10 of the build, freeze phase 1 to a **scripted replay** (pre-recorded events from a successful run) and spend all remaining time on M4–M6 for phase 2, which is the stronger half.

---

## 26. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| ngspice convergence errors on transient with diode | Use `.option reltol=1e-3 gmin=1e-10`, `uic` off, add 1 pF to diode node; cap transient length; if a sim fails inside EIG, treat that hypothesis-probe as uninformative |
| spicelib API friction | fallback: `subprocess` + `wrdata`; keep runner interface identical |
| LLM returns numbers not from tools | prompts §10.2 + evidence must reference measurement ids that exist in this round's tool log (protocol rejects evaluations whose evidence ids are unknown) |
| Agents converge too fast → no dissent | normalize scores so objectives trade off; raise Q range; add `2xMFB` vs `3xMFB` cost term to Kit |
| Rate limits / API outage during demo | `FallbackModel`; replay mode; pre-generated run for the report |
| Live board behaves unexpectedly | demo in replay with the real scope CSVs loaded as `scope_capture` events |
| Judges can't follow EE detail | the UI leads with scores, Pareto plot, belief chart, and plain-English stances; traces are secondary |

---

## 27. Demo script (7 minutes)

1. Paste the brief; confirm the requirement card. (30 s)
2. Round 1: four proposals; Selectivity and Robustness clash over Q. Point at the Pareto plot. (1 min)
3. Monte Carlo lands after round 2 → banner; Robustness "unchanged", Selectivity "softened". Nash picks `2xMFB-Q3`; Selectivity's dissent is recorded. (1 min)
4. Build sheet; show the real board photo; enter the acceptance probes from the scope (CSV). Mismatch at `bpf2_out`. (1 min)
5. Hypotheses appear with priors; bids strip; EIG picks `bpf1_out @ 2 kHz`; enter measurement; belief chart: Assembly's hypothesis dies. Two more probes → diagnosis `F0x`. If it's a value fault, the report will show "Kit warned about this in round 2". (2 min)
6. Fix negotiated, verified by re-measurement. (30 s)
7. Report: open it, scroll to dissent register, who-was-right, eval table. (1 min)

Backup: `make demo-replay` runs the same scenario unattended and opens the report.

---

## 28. Out-of-band notes for the coding agent

- Use the Claude Agent SDK Python reference at `https://code.claude.com/docs/en/agent-sdk/python` for `query`, `ClaudeAgentOptions`, `tool`, `create_sdk_mcp_server`, `output_format`, `ResultMessage` (do not rely on memory of the older `claude-code-sdk` package names).
- Use the pydantic-ai docs at `https://pydantic.dev/docs/ai/` for current APIs (it is v2; do not rely on memory of v0/v1 names).
- Use `spicelib` docs at `https://spicelib.readthedocs.io/` for `NGspiceSimulator`, `SpiceEditor`, `RawRead`.
- Keep all user-facing text free of jargon unless a number needs a unit. The report's audience includes non-engineers.
- Never block the event loop with ngspice: run sims in a thread pool (`asyncio.to_thread`), cap concurrency at `os.cpu_count()`.
- Commit after every milestone with the milestone name in the message.
