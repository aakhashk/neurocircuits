# Neuro Circuits

**Describe the circuit. The agents argue the rest.**

Describe a circuit in plain English and say how many agents you want and which model they run on. The agents
each design one, simulate it on ngspice, argue with the numbers, settle on one by a fixed bargaining rule,
verify it and fix it when a check fails. Add `--report` to write a clean report (PDF, plus LaTeX source) with
the schematics, oscilloscope and Bode plots, the scores, the disagreements, the revisions and the final design
and why it works. Every run keeps its simulation artifacts and full debate in the event log under `runs/`.

Every number anywhere comes from a simulation. The agents only ever propose, evaluate and fix; deterministic
rules decide. The agents exchange signed messages through an in-process bus; no messaging services are needed.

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

The `Makefile` defaults `PY` to `python` from your active environment; pass `PY=<interpreter>` to override it.

## Run

```bash
neurocircuits                                # interactive: describe the circuit, pick agents and model, watch
neurocircuits --report                       # interactive run with report generation
neurocircuits run "blink an LED at 2 Hz from a 9 V battery" --agents 3 --model opus
neurocircuits run "RC low-pass filter with 1 kHz cutoff" --report  # generate reports after this run
neurocircuits serve                          # web app on http://localhost:8080
neurocircuits report <run id>                # generate or rebuild a report from a saved run
neurocircuits check                          # ngspice, backend, PDF support, local message signing
make smoke                                   # offline demo on the canned test backend (no network)
make check                                   # ruff + tests + smoke
```

Report generation is off by default. Use `--report` to enable it; add `--no-pdf` for HTML and LaTeX only, or
`--open` to open the finished report. Both options require `--report` when starting a run. In the web app,
select **Generate report**; API callers send `"report": true` to `POST /api/runs`.

Every run lives under `runs/<id>/` with `events.jsonl` (everything that happened), `fabric.jsonl` (every message
the agents exchanged) and `artifacts/` (schematics, plots). When requested, the report lands in
`reports/<date>_<name>/report.pdf` (with `report.tex` and `figures/` for Overleaf); `report.html` (the detailed
debate page) and `transcript.md` are also written in the run folder. Saved runs can generate these later with
`neurocircuits report <run id>`, without rerunning the agents or simulations.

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
5. **Report (optional, `--report`).** A paper-style PDF and LaTeX source in `reports/`, the debate page and
   transcript in `runs/<id>/`.

Schematics are laid out automatically from the netlist (signal path left to right, shunts down, supplies as
rails, feedback above), so every design is drawn the same way and the drawing never drifts from what was simulated.

## Agent communication

The engine delivers proposals, evaluations, decisions, dissent, verification and fixes through an in-process
message bus, with one inbox per agent. Each envelope is signed with the sender's deterministic development
Ed25519 key and recorded in `runs/<id>/fabric.jsonl`. Evaluation contexts contain the proposals an agent
actually received; signatures and netlist hashes are checked, and missing messages are recorded.

No external transport, agent directory, tracing SDK or Docker services are required. The model backends,
circuit tools and deterministic decision rules use the same workflow. Event logs, transcripts and message
records still capture the debate, and existing runs can still be loaded and their reports rebuilt.

AGNTCY SLIM, Directory and Observe support has been removed, along with the `agntcy` dependency extra,
`--fabric` option, service settings and setup targets. Old AGNTCY environment entries are ignored; new runs
always use the local bus. `CC_FABRIC_INBOX_TIMEOUT_S` still bounds local inbox waits (capped at 0.25 s).

## Presentation

`docs/deck/` holds the ten-slide deck source, the example runs' statistics, and a 30-second animation of the
architecture replaying a real run (`docs/deck/video/`, rebuildable from any run's event log). These are historical
hackathon snapshots and may describe the former AGNTCY integration; they are not current setup instructions.

## Layout

`backend/circuit_council` is the Python package (`domain`, `sim`, `agents`, `llm`, `council`, `fabric`, `report`,
`ui`, `runs.py`, `service.py`, `main.py`, `cli.py`); `tests_cc` the tests; `docs/` notes, screenshots and the deck.
`backend/app`, `tests`, `evals`, `frontend` and `docs/archive` are the retired first version, kept for history.
