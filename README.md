# Neuro Circuits

**Describe the circuit. The agents argue the rest.**

Describe a circuit in plain English and say how many agents you want and which model they run on. The agents
each design one, simulate it on ngspice, argue with the numbers, settle on one by a fixed bargaining rule,
verify it, fix it when a check fails, and write a clean report (PDF, plus LaTeX source) with the schematics,
oscilloscope and Bode plots, the scores, the disagreements, the revisions and the final design and why it works.
The full debate and transcript stay with the run under `runs/`.

Every number anywhere comes from a simulation. The agents only ever propose, evaluate and fix; deterministic
rules decide. The agents talk to each other over AGNTCY (SLIM messaging, Directory records, Observe traces).

## Setup

Prerequisites: Python 3.12, ngspice 42 or newer. For the `agent_sdk` backend: the local agent CLI logged in,
or `ANTHROPIC_API_KEY`.

```bash
brew install ngspice                         # macOS   |  sudo apt install ngspice   # Debian/Ubuntu
conda create -n circuit-council python=3.12 && conda activate circuit-council
pip install -e ".[dev]"                      # installs the `neurocircuits` command
python -m playwright install chromium        # only for PDF reports and screenshots
cp .env.example .env                         # choose CC_LLM_BACKEND and CC_MODEL
```

The `Makefile` defaults `PY` to the developer's conda interpreter; pass `PY=python` when yours lives elsewhere.

## Run

```bash
neurocircuits                                # interactive: describe the circuit, pick agents and model, watch, open the PDF
neurocircuits run "blink an LED at 2 Hz from a 9 V battery" --agents 3 --model opus
neurocircuits serve                          # web app on http://localhost:8080
neurocircuits report <run id>                # rebuild the report of an earlier run
neurocircuits check                          # ngspice, backend, PDF support, AGNTCY services
make smoke                                   # offline demo on the canned test backend (no network)
make check                                   # ruff + tests + smoke
```

The report lands in `reports/<date>_<name>/report.pdf` (with `report.tex` and `figures/` for Overleaf). The run
itself lives under `runs/<id>/`: `events.jsonl` (everything that happened), `fabric.jsonl` (every message the
agents exchanged), `artifacts/` (schematics, plots), `report.html` (the detailed debate page) and `transcript.md`.

## Backends

- `agent_sdk` (default): each agent step is one call to the local agent CLI through its SDK, with only the four
  circuit tools and no file, shell or network access. It authenticates however that CLI is logged in. The app
  never reads or stores your credentials.
- `pydantic_ai`: API keys only (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`), model as
  `provider:model`.
- `test`: a deterministic canned panel of agents (low-pass, high-pass, amplifier, LED blinker). No network. Used
  by `make smoke`, the tests and the UI demo.

## How a run works

1. **Brief.** One model call turns your request into node names, test sources, analyses and measurable checks
   (hard ones veto, soft ones score). It asks you something only when the goal itself is unclear (at most two
   questions, each with a suggested answer); how to build the circuit is never your problem.
2. **Design rounds.** Every agent writes a netlist, simulates it and submits. The engine runs the brief's checks
   on every proposal, and every agent scores every proposal it received on engineering merit, citing measurement
   ids. Vetoes remove designs; Pareto dominance, then the Nash bargaining product, picks the leader; a near-tie
   goes to the highest product, then the fewer parts (you are never asked to pick). Round 2 lets agents revise or
   back another design. Dissent is recorded.
3. **Verification.** The chosen design runs through every analysis; scope and Bode plots are made.
4. **Fix rounds.** If a check fails, every agent proposes a fix; the same rules choose one; it is verified again.
5. **Report.** A paper-style PDF and LaTeX source in `reports/`, the debate page and transcript in `runs/<id>/`.

Schematics are laid out automatically from the netlist (signal path left to right, shunts down, supplies as
rails, feedback above), so every design is drawn the same way and the drawing never drifts from what was simulated.

## AGNTCY

The agents talk to each other through a message fabric. Every proposal, evaluation, decision, dissent,
verification and fix travels as an envelope signed with its sender's Ed25519 key, and each run keeps the wire
record in `runs/<id>/fabric.jsonl`. An agent evaluates the proposals it actually received: each evaluate step's
context is built from that agent's inbox, and a message that never arrives is recorded as missing, never guessed.

- **Default: in-process bus.** Offline, no services. `make check` uses it. It is always called "in-process bus"
  and never AGNTCY.
- **AGNTCY SLIM** (`CC_FABRIC=slim` or `run --fabric slim`): each run opens one SLIM group session. A moderator App
  invites one App per agent, and every agent publishes under its own SLIM identity, with ack and retransmit on.
- **AGNTCY Directory** (`CC_DIRECTORY_ENDPOINT=localhost:8888`): each agent is published as an OASF 1.1.0 record
  with its role, model, tools and public key. Registration is idempotent, so a repeat run reuses the same CIDs.
- **AGNTCY Observe** (`CC_OBSERVABILITY=otlp` or `file`): run, phase, step, tool and decision spans are
  exported. The trace context rides in each envelope.

To set it up:

```bash
make install-agntcy   # slim-bindings 2.2.0, agntcy-dir 1.5.0, ioa-observe-sdk, opentelemetry
docker compose up -d  # SLIM 3.0.1 :46357, Directory v1.5.0 :8888, OTel collector :4318
make agntcy-smoke     # neurocircuits check, then the canned run over SLIM with Directory records and traces
```

If another project's AGNTCY stack is already running on the same ports, it serves this one as well; never run
both stacks at once.

The models still never touch the network. The engine drives the transport on the agents' behalf, and the
prompts, tools and model backends are the same on every fabric. Identities are development keys (deterministic,
from a seed). The SLIM node is plaintext on localhost with no authentication; the development shared secret only
signs identity tokens between the project's own Apps. See [docs/agntcy.md](docs/agntcy.md).

Measured on one three-agent run of a 2 kHz tone detector over the live fabric: 24 signed messages, 72 of 72
deliveries verified, 128 simulations, 13 model calls, every check passing, 5.6 minutes.

## Presentation

`docs/deck/` holds the ten-slide deck source, the example runs' statistics, and a 30-second animation of the
architecture replaying a real run (`docs/deck/video/`, rebuildable from any run's event log).

## Layout

`backend/circuit_council` is the Python package (`domain`, `sim`, `agents`, `llm`, `council`, `fabric`, `report`,
`ui`, `runs.py`, `service.py`, `main.py`, `cli.py`); `tests_cc` the tests; `docs/` notes, screenshots and the deck.
`backend/app`, `tests`, `evals`, `frontend` and `docs/archive` are the retired first version, kept for history.
