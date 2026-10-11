# Circuit Council

Describe a circuit in plain English and say how many agents you want and which model they run on. The agents
each design one, simulate it on ngspice, argue with the numbers, settle on one by a fixed bargaining rule,
verify it, fix it when a check fails, and write a clean report (PDF, plus LaTeX source) with the schematics,
oscilloscope and Bode plots, the scores, the disagreements, the revisions and the final design and why it works.
The full debate and transcript stay with the run under `runs/`.

Every number anywhere comes from a simulation. The agents only ever propose, evaluate and fix; the deterministic
council rules decide.

## Setup

Prerequisites: Python 3.12, ngspice 42 or newer. For the `agent_sdk` backend: the Claude Code CLI logged in
(`claude`), or `ANTHROPIC_API_KEY`.

```bash
brew install ngspice                         # macOS   |  sudo apt install ngspice   # Debian/Ubuntu
conda create -n circuit-council python=3.12 && conda activate circuit-council
pip install -e ".[dev]"
python -m playwright install chromium        # only for PDF reports and screenshots
cp .env.example .env                         # choose CC_LLM_BACKEND and CC_MODEL
```

The `Makefile` defaults `PY` to the developer's conda interpreter; pass `PY=python` when yours lives elsewhere.

## Run

```bash
python -m circuit_council.cli                # interactive: describe the circuit, pick agents and model, watch, open the PDF
make run REQ="blink an LED at 2 Hz from a 9 V battery"      # one-line version of the same
make serve                                   # web app on http://localhost:8080
make smoke                                   # offline demo on the canned test backend (no network)
make check                                   # ruff + tests + smoke
make report RUN=<run id>                     # rebuild the report of an earlier run
```

The report lands in `reports/<date>_<name>/report.pdf` (with `report.tex` and `figures/` for Overleaf). The run
itself lives under `runs/<id>/`: `events.jsonl` (everything that happened), `artifacts/` (schematics, plots),
`report.html` (the detailed debate page) and `transcript.md`.

## Backends

- `agent_sdk` (default): each agent step is one Claude Code CLI call through the Agent SDK, with only the four
  circuit tools and no file or shell access. It authenticates however your Claude CLI is logged in. The app never
  reads or stores your credentials. Branding: **Circuit Council — Powered by Claude**.
- `pydantic_ai`: API keys only (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`), model as
  `provider:model`.
- `test`: a deterministic canned council (low-pass, high-pass, amplifier, LED blinker). No network. Used by
  `make smoke`, the tests and the UI demo.

## How a run works

1. **Brief.** One model call turns your request into node names, test sources, analyses and measurable checks
   (hard ones veto, soft ones score). It asks you something only when the goal itself is unclear (at most two
   questions, each with a suggested answer); how to build the circuit is never your problem.
2. **Design rounds.** Every agent writes a netlist, simulates it, renders a schematic and submits. Everyone
   runs the brief's checks on every proposal and scores it on overall engineering merit with measurement ids.
   Vetoes remove designs; Pareto dominance, then the Nash bargaining product, picks the leader; a near-tie goes
   to the highest product, then the fewer parts (you are never asked to pick). Round 2 lets agents revise or
   back another design. Dissent is recorded.
3. **Verification.** The chosen design runs through every analysis; scope and Bode plots are made.
4. **Fix rounds.** If a check fails, every agent proposes a fix; the same rules choose one; it is verified again.
5. **Report.** `runs/<id>/report.html`, self-contained.

## AGNTCY (Cisco Internet of Agents)

The council's agents talk to each other through a message fabric. Every proposal, evaluation, decision,
dissent, verification and fix travels as an envelope signed with its sender's Ed25519 key, and each run keeps
the wire record in `runs/<id>/fabric.jsonl`. An agent evaluates the proposals it actually received: each
evaluate step's context is built from that agent's inbox.

- **Default: in-process bus.** Offline, no services. `make check` uses it. It is always called "in-process bus"
  and never AGNTCY.
- **AGNTCY SLIM** (`CC_FABRIC=slim` or `run --fabric slim`): each run opens a SLIM group session
  `circuit_council/council/<run>`. A moderator App invites one App per agent (`circuit_council/agents/agentN`),
  and every agent publishes under its own SLIM identity.
- **AGNTCY Directory** (`CC_DIRECTORY_ENDPOINT=localhost:8888`): each agent is published as an OASF 1.1.0 record
  with its role, model, tools and public key. Registration is idempotent, so a repeat run reuses the same CIDs.
- **AGNTCY Observe** (`CC_OBSERVABILITY=otlp` or `file`): `council.run`, `council.phase`, `council.step`,
  `council.tool` and `council.decision` spans are exported. The trace context rides in each envelope.

To set it up:

```bash
make install-agntcy   # slim-bindings 2.2.0, agntcy-dir 1.5.0, ioa-observe-sdk, opentelemetry
docker compose up -d  # SLIM 3.0.1 :46357, Directory v1.5.0 :8888, OTel collector :4318
make agntcy-smoke     # cli check, then the canned council over SLIM with Directory records and traces
```

The compose stack uses the same ports as hackroute's, so if hackroute's stack is already running it serves
Circuit Council as well. Never run both at once.

The models still never touch the network. The engine drives the transport on the agents' behalf, and the
prompts, tools and model backends are the same on every fabric. Identities are development keys
(deterministic, from a seed). The SLIM node is plaintext on localhost with no authentication; the development shared secret only signs
identity tokens between the council's own Apps.
See [docs/agntcy.md](docs/agntcy.md).

## Layout

`backend/circuit_council` is the package (`domain`, `sim`, `agents`, `llm`, `council`, `fabric`, `report`, `ui`, `runs.py`,
`service.py`, `main.py`, `cli.py`); `tests_cc` the tests; `docs/` progress notes and screenshots. `backend/app`,
`tests`, `evals`, `frontend` and `docs/archive` are the retired first version, kept for history.
