# Build progress

Milestone entries are appended as each milestone's `make check` goes green. Screenshots live in `docs/screenshots/`.

## M0 — Skeleton (started 2026-10-09)

Environment: conda env `circuit-council` (Python 3.12.15), ngspice 47 via Homebrew, Node 24, Playwright Chromium.
Verified before writing any code: ngspice batch mode writes a raw file that `spicelib.RawRead` parses for both AC and
transient; `claude` CLI 2.1.296 is logged in (Max subscription) so the `agent_sdk` backend needs no API key.
Library APIs were checked against the live docs for claude-agent-sdk 0.2.165, pydantic-ai 2.55 and spicelib 1.6.

Built: `app/domain` (requirement, design, measurement, negotiation, debug, step contracts, events, `RunState` and
the event fold), `app/config.py` (every `CC_*` variable, model/backend resolution), `app/llm/backends.py` +
`costs.yaml` (prices read from the Anthropic pricing page on 2026-10-09), `app/protocol/interfaces.py`
(`CouncilMember`, `EventSink`, `HumanGate`, `ReplayPolicyGate`), `app/runs.py` (JSONL event log with WebSocket
fan-out queues, `RunManager` with memoized fold), `app/main.py` (`/api/health`, `/api/faults`, `/api/scenarios`),
the reference requirement card and two scenario scripts, a 33-fault library, `app/cli.py` stubs and the CI
workflow. 51 tests, ruff clean. `make smoke` exited 2 until the review fixes below.

### M0 review fixes (2026-10-09)

Applied the reviewed findings on the foundation code (see `docs/decisions.md` for every contract decision):
`FaultMutation.target` makes mutations self-contained; one typed payload model per event kind
(`app.domain.events.PAYLOAD_MODELS`) with the fold refusing to mint ids and ignoring re-applied seqs;
`EventLog` survives a crash mid-line, serializes numpy/complex/NaN, fans out under its lock and bounds
subscriber queues; `RunManager.state` is locked; cached loaders hand out fresh copies and the fault library is
frozen; the `test` backend (`app/llm/backend_test.py`), `build_model`, `LLMCallRecord` and the tiered Haiku 5.5
price exist; the protocol seams gained `BatchPredictor`, `MonteCarlo`, `MeasurementRegistry`, `Bench` and
`RunControl`; `app.main:app` is built lazily; `replay` runs the M0 wiring and exits 0 so `make check` is green
(CI now runs `make smoke` too). 87 tests, ruff clean.

### M0 review round 2 (2026-10-09)

Closed the remaining review findings (every contract change is one line in `docs/decisions.md`): typed
`ConstraintPatch` + `apply_patch` with the `constraint` event carrying the amended card so the fold refreshes
`RunState.requirement`; a typed `BuildSheet` (rows ideal/kit/actual per stage, probe map, expected readings
with bands, schematic path, op-amp count, model used) folded into `RunState.build_sheet`; `RateLimited`
events and a typed `RunPaused` payload; `RunState.status` / `current_round` / `current_step` /
`artifacts` folded; `step` on probe requests, hypotheses and call records; `existing_hypotheses` / `beliefs`
on `HypothesizeContext`; typed escalation payload models and `ProbeUnreachable`; `McSummary.histograms`;
documented `MutationParam` values and an optional `FaultMutation.target` in agent schemas; `EventLog.read`
seeks from a remembered byte offset and subscriptions take the lock; `get_backend()` resolves the purpose;
CI runs the make targets with `PY=python` and the token-store grep covers every Python source tree;
README stub; `make smoke` sets both test-backend spellings. 97 tests, ruff clean, `make check` green.

## M2 — Protocol core (2026-10-09)

The deterministic protocol is in `app/protocol/`: bargaining (veto, Pareto, unique weak dominance, Nash with
a status-quo disagreement point that keeps independence of irrelevant alternatives), credibility, phase 1
(rounds, scheduled events, human inbox, pause/resume, rate-limit pacing, a human pick or override that ends
the negotiation), information (Bayes updates with an h0 floored at an "unexplained" density, EIG on common
random numbers), phase 2 (acceptance readings as step-0 evidence, bids, unreachable / blank / unconfirmed
probes, refuted hypotheses that stay refuted, the four SPEC 12.5 stopping rules), acceptance and the build
sheet, and the fix negotiation and fix -> verify -> re-debug loop; two review rounds are recorded in
docs/decisions.md ("M2 review fixes", "M2 review round 2"). `python -m app.cli replay` (the `make smoke`
path) now runs the M2 demo through the real protocol and ngspice with a scripted council of deterministic
stand-ins for the M3 agents (`app/replay.py`): it prints the phase-1 round table and decision, the
acceptance mismatches on the fault-injected board, then the phase-2 probe sequence and diagnosis (about 20 s
on a cold sim cache, 4 s warm). With the reference scenario the scripted council settles on `3xMFB-Q5`
(the two-stage seeds it proposes are vetoed on rejection or yield; the details move with the card tuning in
docs/tuning.md); F07 is then identified from the acceptance readings alone (0 probes, posterior 1.00), while `--fault F01` ends `unidentifiable` at
0.84 / 0.16 between bpf3.R2 a decade low and bpf3.C1 a decade high, with the physical check named: on the
real chain no menu probe can separate them (docs/decisions.md), so SPEC 24.4 holds with the toy model
(tests/test_phase2.py) but not yet on the simulator. Tests 7 and 11 pass (bargaining, information and
credibility at 100 % branch coverage).


## M1 — SPICE core (2026-10-09)

`app/circuits` (templates `tia`, `mfb_bpf`, `gain`, `peak_det` with SPEC 8.1 rounding, compiler with the
deck-safety check and fault overrides, seeded chain sizing, schemdraw drawing) and `app/spice` (subprocess
ngspice runner with a SHA-256 cache under `runs/_simcache`, the SPEC 9.4 measurement catalogue, Monte Carlo,
fault injection, the 10-sample `BatchPredictor`, the agent tool surface); review rounds and the card tuning are
in docs/decisions.md and docs/tuning.md. Measured on this 10-core machine (cold cache, `3xMFB-Q5`): AC sweep
79 ms for the first ngspice process (~30 ms after), 1.8 ms from the cache; the 45-period transient that puts
the 10 ms detector in steady state 269 ms, 3 ms cached; a 50-sample Monte Carlo (150 sims) 3.9 s cold, 0.5 s
warm. SPEC 24.12: simulated f0 within 2 % of the design equations (GBW 1e8) and every seeded filter within 2 %
of its realised `actual` f0 at the card's 1 MHz; 24.13: `rejection_db(bpf3_out, 1500)` 28.1 dB; 24.14: all 33
library faults compile and simulate on `3xMFB-Q5`. Card (sign-off still open on 9 dB): 1–3 µA, threshold
0.05 V, 3.0 V, `3xMFB-Q5` (yield 0.72) and `2xMFB-stagger` (0.60) pass every hard constraint, `1xMFB-Q8+gain`
fails exactly one (yield 0.44), `2xMFB-Q3` fails rejection. Branch coverage: `app/spice` 89–98 % per module,
`app/circuits` 89–100 %. Schematic: `docs/screenshots/schematic_3xMFB-Q5.svg`; Bode plot of the four seeds:
`docs/screenshots/bode_seeds.png`.

## M2 — Protocol core: integration on the real simulator (2026-10-09)

M1 and M2 now run end to end with no LLM (docs/decisions.md "Integration without an LLM"): `app/engine.py`
`RunEngine.run_all()` drives brief -> requirement -> phase 1 -> build sheet (schematic written to
`runs/<id>/artifacts/schematic.svg`, ideal / kit / actual rows, pin-hint probe map, banded expected readings)
-> acceptance on the replay bench -> phase 2 -> fix loop -> `ReportBuilt` (placeholder page until M5), with
every simulation logged as a `SimRun` event and pause / resume at every step boundary; `app/replay.py`
`ReplayMeasurer` reads the fault-injected board at nominal values plus the scenario's noise. Proven on real
sims (`tests/test_integration_*.py`): **SPEC 24.3** — four fakes scoring SPEC 10 on real simulations settle
on `3xMFB-Q5` by Nash in rounds 3–4 and Kit dissents for `2xMFB-stagger` by 0.20 (after SPEC 26's
second-package cost term, docs/tuning.md "Phase 1 tension"; ~4 s cold). **SPEC 24.4** — F01 on `3xMFB-Q5` is
diagnosed from the acceptance readings alone, 0 probes, posterior 1.00, ~11 s cold; with no acceptance
evidence, after 1 probe (`gain_out` at 2 kHz / 3 µA, 2.02 bits), ~22 s cold (limit 90 s). **SPEC 24.7** —
`pick_design` on two builds that differ only in the TIA's 22 / 27 pF compensation capacitor, `unmodeled` on an
F30 board nobody suspected (h0 1.00), `unidentifiable` on the gain stage's `Rf` a decade low vs `Rg` a decade
high (0.50 / 0.50, best probe 1e-6 bits) and on F15 vs F10, each reaching the gate. The engine replays the
reference scenario (F07) to "Resolved" in ~13 s cold (663 `SimRun` events). Branch coverage: `bargaining.py`,
`credibility.py`, `information.py`, `acceptance.py` 100 %, `phase1.py` 97 %, `fixes.py` 96 %, `phase2.py` 95 %,
`engine.py` 88 %, `replay.py` 88 %. Findings for sign-off: the SPEC 12.1 bands on
`3xMFB-Q5` are too wide to see any gain-stage fault, and a diagnosis can rest on the fault library's base
rates when two hypotheses predict the same readings. Full suite: 401 passed, 1 skipped in 140 s (cold sim
cache, machine shared with a parallel build); ruff clean; `make check` green.

## M3 — Demo fault, fault sweep, replay physical check (2026-10-10)

The demo scenarios (`beacon-demo-01`, `beacon-live-01`) now inject **F14**, a stray wire shorting BPF2's R1.
They set `phase2.acceptance_as_evidence: false`, so the debug earns its evidence with probes, and use the new
replay default `unidentifiable: physical_check`: on an unidentifiable card, the replay technician does the
separating check against the injected fault and answers truthfully (docs/decisions.md "Demo fault selection
and replay physical check").

`scripts/fault_sweep.py` replays the whole 33-fault library through the CLI's path (agent council on the test
backend, seed 0, 4 faults at once). On a warm cache it takes 117 s. The results are in `docs/fault-sweep.md`:
- 23 faults diagnosed, every one correct, in 1 to 4 probes (1.6 on average).
- 9 boards pass acceptance: both `no_fault` boards (no false alarms), the 3 subtle faults, and F27 to F30,
  which are acceptance-band blind spots listed for sign-off.
- F22 ends unmodeled, because no agent proposes a missing reference pin in the gain stage.
- The physical check settles all 8 unidentifiable twins. Under SPEC 15's `stop`, 3 of those 8 would end with
  the wrong hypothesis leading.

**F14 on the demo:** mismatch at `bpf2_out`, diagnosed `short at bpf2.R1` (0.94) in 2 probes, fixed and
verified. With seeds 1 to 3 it takes one probe instead of two, and the CLI always uses seed 0. **SPEC 24.4:**
`python -m app.cli replay --scenario beacon-demo-01 --fault F01` ends resolved, diagnosed F01 after 1 probe
plus the physical check.

`tests/test_integration_engine.py` passes F07 explicitly (the scripted council has no short hypothesis). Ruff is
clean. Full suite: 523 passed, 5 skipped in 277 s.

## M3 review fixes and live acceptance (2026-10-10)

The M3 review's findings are fixed or recorded (docs/decisions.md "M3 review fixes"). Security first: council
prompts are now delivered verbatim (no `@path` file-mention expansion), the CLI runs `--restricted` without
session transcripts, any `@` outside a probe key is neutralised, the SDK's bundled CLI is used instead of
whatever `claude` is on PATH, and a parent Claude session's ids and token are blanked. Robustness now scores every
proposal by its own Monte Carlo yield (no estimates), evidence citing any unknown id discards the verdict,
rate-limit warnings reach the protocol and a rejection no longer hangs the terminal. **Live on agent_sdk**
(subscription, `claude-sonnet-5-5`): the 4 `CC_LIVE=1` tests pass (SPEC 24.8a included); `make live-check` is OK
(4 of 4 proposals, 16 of 16 evidenced evaluations, 8 calls, 296,560 input / 10,606 output tokens, cost null on a
subscription, 35.8 s). **M3 demo:** `CC_LLM_BACKEND=agent_sdk python -m app.cli replay --scenario beacon-demo-01`
decided `2xMFB-Q5-10nF+gain8` by Nash in 4 rounds with 5 `DissentRecorded` events and diagnosed F14 in 1 probe
(0.98), in 233 s; its fix step exposed missing part refs in the fix prompt (fixed, re-checked live). pydantic_ai
cannot be checked live here: no provider key exists on this machine (its offline wiring runs end to end with
TestModel). Offline: `make smoke` resolves F14 in 30 s on a cold cache with 5 dissents; the fault sweep on the new
phase-1 decision (`2xMFB-Q5`) diagnoses 26 of 33 faults correctly, 6 pass acceptance, 1 unmodeled.

---

# Version 2 (2026-10-10): any circuit from language

The spec-driven build above was retired on the person's request (CPU-heavy per-proposal Monte Carlo, one fixed
circuit family, no free-form requests). The new product: describe any circuit; a council of agents with
different objectives each design one, simulate it, argue with numbers, settle on one, verify it, fix it and
write a report. Pure Python (FastAPI + NiceGUI), no JavaScript build. Code in `backend/circuit_council`, tests in
`tests_cc`; v1 is kept untouched under `backend/app` for history (tag `old-spec-m3`).

## V2 M1 — simulation layer, council engine, offline backend, web app, report (2026-10-10)

Built in one pass and reviewed by the test suite (45 tests, ruff clean, `make check` green, whole suite 70 s):

- **Part library** (`sim/models`): behavioural op-amps (generic, TL072, LM358, LM741, MCP6002, OPA2134), a
  comparator, a behavioural NE555, fixed regulators, diodes, LEDs, zeners, BJTs, MOSFETs, a JFET. Every entry was
  simulated on ngspice 47 before shipping (RC, follower, 555 astable, LED, NPN switch, comparator, regulator,
  MOSFET: all converge).
- **Netlist policy** (`sim/deck.py`): agents write raw ngspice; the parser records parts and nodes, drops output
  commands, refuses control blocks and includes, and names unknown models before ngspice ever runs.
- **Checks** (`domain/brief.py`, `sim/checks.py`): the brief fixes node names, test sources, analyses and
  measurable checks (23 metrics over tran/ac/op); every proposal is measured the same way. Transient means and
  rms are taken over whole periods.
- **Council** (`council/engine.py`): intake with questions -> design rounds (propose, everyone evaluates everyone,
  veto / Pareto / dominance / Nash, dissent) -> verification with scope and Bode plots -> fix rounds -> report.
  The bargaining maths is v1's, unchanged and re-tested.
- **Offline backend** (`llm/backend_test.py`): a canned council for low-pass, high-pass, amplifier and LED
  blinker requests, with a `test:flawed` mode whose lazy first round makes verification fail so the fix loop runs
  (`make smoke`: passive RC wins round 1, the soft roll-off check fails, the fix round picks a Sallen-Key, resolved
  in 1.7 s).
- **Web app** (`main.py`, `ui/pages.py`): home page with the request box, agent picker and past runs; run page
  with the phase stepper, the brief, questions to answer, proposal cards (schematic, check badges, every agent's
  argument and score), round outcomes with Nash products and dissent, verification plots, the final design and
  the transcript. A near-tie asks the person to pick in the page.
- **Report** (`report/`): one self-contained HTML per run with every section above plus the version history
  and an appendix with token and simulation counts; PDF through Playwright.

Screenshots (offline backend, taken through the browser by `make screenshots`):

- `docs/screenshots/ui_home.png`: the home page.
- `docs/screenshots/ui_run_questions.png`: the brief's question waiting for an answer.
- `docs/screenshots/ui_run_pick.png`: a Nash near-tie handed to the person.
- `docs/screenshots/ui_run_done.png`: a finished run, proposals with schematics, arguments, verification plots.
- `docs/screenshots/report_top.png`, `docs/screenshots/report_full.png`: the report.

## V2 M1 live check — real agents on the Claude login (2026-10-10)

`CC_LLM_BACKEND=agent_sdk CC_MODEL=sonnet python -m circuit_council.cli run "A circuit that blinks an LED at about
2 Hz from a 9 V battery" --auto --rounds 1 --fix-rounds 1` (run `01M4KC3VRRBJ351GQ2CF8FBCSP`): resolved in 1 min
25 s, 9 model calls, 347k input / 20k output tokens (subscription, cost not billed per call), 76 simulations, 0
problems. The brief had 5 checks (rate within 1.7 to 2.3 Hz, output high above 6 V, low below 0.5 V, duty 0.3 to
0.7, battery current under 30 mA). The four agents wrote four different 555 circuits (single-resistor astable,
classic RA/RB astable, diode-steered 50 percent, single-resistor E12 version); Robustness first tried an op-amp
relaxation oscillator, saw it fail to converge on the simulator and dropped it. In the evaluation Robustness
re-simulated every design with the timing capacitor 10 percent low and vetoed two of them, its own included
("my own estimate of staying inside the window was wrong"), because the rate crossed 2.3 Hz. Practical objected
that the winner's 290 kohm is not an E12 value. The Nash product chose Minimalist's single-resistor astable; the
verification measured 2.0 Hz, 7.7 V high, 0.10 V low, duty 0.59, 1.1 mA. Report and plots:
`docs/screenshots/live_blink_report_top.png`, `live_blink_report_full.png`, `live_blink_scope.png`. The agents
returned no schemdraw code on this run, so the report has no schematics; `schematic_code` is now required in the
output schema.

## V2 M2 — generic agents, goal-only questions, interactive CLI, paper report, review fixes (2026-10-10)

Changed on the person's direction: no more personas. The person picks how many agents (2 to 6) and which model
(one for all, or one per agent); every agent is the same independent designer and weighs margins, simplicity,
robustness, buildability and power itself. The intake asks at most two questions and only about the goal
(never how to build the circuit); everything technical becomes a recorded assumption.

- **CLI** (`python -m circuit_council.cli`): describe the circuit, pick agents and model, watch short status
  chips ("Designing, round 1: Agent 1 designing, Agent 2 designing", "Verifying...", "Writing the report..."),
  answer a goal question only when there is one, open the PDF. `run`, `serve`, `report`, `runs`, `check` stay
  as subcommands. Screenshot: `docs/screenshots/cli_wizard.png` (offline backend).
- **Report**: a clean paper-style document in `reports/<date>_<slug>/` (`report.pdf`, `report.html`,
  `report.tex`, `figures/`): summary, requirements, one subsection per candidate with schematic and check table,
  the scores table and the recorded disagreements, verification with scope and Bode figures, revisions, the final
  design with its bill of materials and why it works, netlist in an appendix. The transcript and the detailed
  debate page stay in `runs/<id>/`. No LaTeX toolchain is installed on this machine, so the PDF is printed by
  Chromium from a LaTeX-styled page; the `.tex` compiles on Overleaf. Screenshots:
  `docs/screenshots/paper_report_p1.png`, `paper_report_full.png`.
- **Review fixes**: three Opus reviewers confirmed 26 defects (see `docs/decisions.md`, "Review fixes"); all are
  applied: fix adoption only when the fix verifies no worse, failed analyses trigger fixes, Stop cancels in-flight
  steps, usage limits end the run cleanly, status quo matched by netlist, validated answers, XSPICE and
  file-reading devices refused, schematic code in a `python -I` subprocess, corrected -3 dB reference and edge
  times, source currents reported as delivered, supply currents through the IC models' supply pins, corrected
  canned blinker designs, scope centred on the signal.
- **Live check** (3 agents on sonnet, `--rounds 1 --fix-rounds 1`): "A circuit that switches a 12 V fan on when
  a temperature sensor voltage rises above 2.5 V, with some hysteresis so it does not chatter". The intake asked
  no question (the goal was clear) and wrote 5 checks (fan node high when off, low when on, off at the operating
  point, one switching cycle per sensor cycle, standby current). All three agents independently chose a
  Schmitt trigger driving a low-side MOSFET (one on an LM358, two on the comparator); the council chose Agent 3's
  comparator Schmitt + MOSFET; verification passed all 5 checks. 7 model calls, 48 simulations. Report:
  `docs/screenshots/live_fan_report_p1.png`, `live_fan_report_full.png`.
- `make check` green (46 tests), smoke with PDF in about 7 s.

## V2 M3 — second review pass: 22 confirmed defects fixed (2026-10-10)

- Three independent Opus reviewers (runtime, security, physics) raised 23 findings; adversarial verifiers
  confirmed 22. All 22 are applied (one line each in `docs/decisions.md`, "Review fixes, second pass").
- **Run control**: a usage limit mid-council keeps the finished proposals and reports the latest earlier choice;
  Stop answers a pending "pick a design" question at once; Stop cancels the intake call; the first Ctrl-C in the
  CLI stops the run cleanly and the second quits; a run killed outside the app reads as `interrupted` (advisory
  lock on `runs/<id>/.live`); every ending except a user Stop writes the report and transcript.
- **Council**: a fix equal to the current or an already-tried netlist is skipped, rejected fixes are shown to
  the next fix round with what became of them, the fix loop ends when nothing new is offered; a design vetoed in
  a later round is never adopted from an earlier one.
- **Sandbox**: schematic code is allowlisted (element classes, drawing methods, one-hop anchors only), runs on
  proxies in a `python -I` child with lowered resource limits and, on macOS, under `sandbox-exec` (no network,
  no processes, writes only in the output directory). Schematic SVGs are rebuilt through an allowlist sanitiser
  before they reach the debate page, the UI or the paper; Chromium prints with JavaScript off and may load only
  files under the report directory.
- **Physics**: op-amps slew at their datasheet rate and clip at per-part, per-supply output limits (and do not
  amplify below their minimum supply); AC corners past the sweep settle `>`/`<` checks as bounds instead of
  failing; rise/fall against settled levels; overshoot inside the measurement window; flat traces no longer read
  as oscillations; signed source current and power; phase anchored whatever the sweep start; notch and shelf
  responses measured correctly; scope centred on the signal; canned blinker and amplifier briefs well posed.
- `make check` green: ruff clean, 95 tests passed (1 live test skipped), smoke run resolved with PDF. The
  smoke report renders all 8 figures through the sanitised path (screenshot checked).

## V2 M3.1 — no design question, evidence from the shown checks, quiet terminal (2026-10-10)

- From the first live run on the post-review build (2 kHz tone detector, 3 agents on opus): the person was asked
  to pick between near-tied designs, evaluators lost verdicts for citing the check ids they were shown, library
  warnings scrolled through the status chips, and the report failed because the run had started while the
  review's fix agent was editing the templates on disk (old code in memory, new templates). The report was
  rebuilt from the event log with `cli report <id>`.
- **Ties**: the council settles a near tie itself (highest Nash product, then fewer parts, then the earlier
  submission; `engine.break_tie`) and says so in the debate. The pick question is gone from the CLI and the UI.
  The only question a run asks is the intake's goal question.
- **Evidence**: a verdict may cite the `measurement_id`s listed with the proposals' checks in its prompt (the
  engine's own run_checks, in the run store) as well as its own tool calls.
- **Terminal**: library warnings go to `runs/<id>/run.log` (also printed with `--verbose`); a run that ends
  without its report prints the rebuild command. `make report` / `make pdf` flags fixed.
- `make check` green: ruff clean, 102 tests passed (1 live test skipped), smoke resolved with PDF; the smoke's
  terminal output carries no warning lines and its `run.log` exists.

## V2 M4 — schematics drawn from the netlist (2026-10-10)

- The user found the report's schematics ugly: agents wrote schemdraw code and placed every part by hand, so
  labels collided and wires wandered. No Python-only tool lays out an analog schematic from a SPICE netlist
  (ASG writes Xschem/KiCad files, netlistsvg needs Node, lcapy needs LaTeX), so `sim/autoschematic.py` does it:
  rails and ground as symbols on each pin; the signal chain left to right through every active device it can
  reach (op-amps enter at an input and leave at the output, transistors at the base/gate, ICs as boxes with
  named pins); shunts to ground hang down, pull-ups go up, feedback parts sit on tracks above; nets the chain
  never reaches (bias dividers, timing networks, the other op-amp input) get rows of their own joined by net
  labels; a chain wider than one row wraps where no feedback crosses. Rows are drawn separately, measured and
  stacked. Values read like a datasheet (22 kΩ, 10 nF, 200 mV 2 kHz sine).
- Verified by eye on five circuits: the user's 2 kHz tone detector (3 op-amps, 25 parts), the fan switch
  (comparator + MOSFET), the 555 blinker, a Sallen-Key filter on a split supply, and a common-emitter stage.
- The agents no longer write drawing code; the paper redraws schematics from each version's parts, so
  `cli report <id>` upgrades older runs. The user's report was rebuilt and sent.
- `make check` green (112 tests, 1 live test skipped, smoke resolved with PDF).

## V2 M5 — AGNTCY fabric: SLIM transport, Directory records, Observe tracing, signed envelopes (2026-10-11)

- New package `fabric/`:
  - `Envelope`: nine message types.
  - Ed25519 development identities.
  - In-process `LocalBus` and the `fabric.jsonl` message log.
  - AGNTCY SLIM transport: a moderator plus one App per agent in a GROUP session `circuit_council/council/<run>`.
  - AGNTCY Directory OASF 1.1.0 records, idempotent with a local cache.
  - AGNTCY Observe spans.
  - `CouncilFabric`: open, publish, inbox, stats, close.
- The engine opens the fabric before any model call; with `CC_FABRIC=slim`, an unreachable SLIM fails fast. It
  then publishes on the agents' behalf:
  - proposals, evaluations, dissents and fixes under each agent's identity;
  - control, checks, decisions, verifications and fix decisions as the moderator.
- Evaluate contexts are built from each agent's inbox. A dropped proposal becomes a non-fatal
  `fabric: ... did not receive ...` problem.
- `FabricOpened` and `FabricClosed` are folded into `RunState.fabric`, which these show:
  - the CLI header (`fabric: AGNTCY SLIM group session ... · N agents invited · Directory: N records`, or
    `fabric: in-process bus (CC_FABRIC=slim for AGNTCY SLIM)`);
  - `cli check` (packages, SLIM, Directory and OTLP probes);
  - the run page;
  - the paper's Run details;
  - the debate page's appendix.
- `docker-compose.yml` and `deploy/` (SLIM 3.0.1, dir-apiserver v1.5.0, otel collector) use the same ports as
  hackroute's stack.
- New make targets: `install-agntcy` and `agntcy-smoke`. `make check` stays offline.
- Tests: `tests_cc/test_fabric.py`.
  - Offline: envelope sign, verify and tamper; bus fan-out; inbox backlog; the engine's wire record with counts
    and verified signatures; the dropped-proposal context; SLIM fail-fast; `cli check` without the packages.
  - Live, behind `CC_AGNTCY_LIVE=1`: SLIM round trip, Directory register and discover, OTLP mode.
  - All pass against the running containers.

## V2 M5.1: review fixes for the AGNTCY fabric

- `make check` and the tests are pinned offline whatever `.env` or the shell says: `CC_ENV_FILE=none` makes the
  settings ignore `.env`, and the suite and smoke force `CC_FABRIC=local`, `CC_OBSERVABILITY=off`, no Directory.
- One SLIM council per process: the slot is reserved before the first await, so two runs starting together can
  no longer both open and cross-wire their sessions.
- `cli check` no longer says the node accepted "the shared secret": the SLIM node is plaintext with no auth, and
  the secret only signs App-to-App identity tokens (docs and `deploy/slim/server-config.yaml` say so too).
- Tracing says `otlp` only after the collector accepted an empty OTLP/HTTP export; a bare `host:port` gets
  `http://`; a malformed port is "unreachable", not a crash. File traces go to each span's own run.
- Anything that fails after the fabric opens ends the run with a fatal error and closes the fabric. Stop is
  honoured while the fabric opens and the Directory registers; Directory calls have gRPC deadlines and a cancel
  flag, so a given-up registration neither keeps running nor writes the cache.
- Lost or late proposals are counted (`missed`) and shown as "X of Y deliveries verified, Z missing or late" in
  the CLI and both reports, instead of "0 dropped".
- A run that ends at fabric open no longer prints "the report could not be written".
- `docker-compose.yml`: the collector writes to a bind mount `./data/otel` (the image runs as uid 10001).

## Remove AGNTCY (2026-10-13)

The external SLIM, Directory and Observe integration described above has been removed. All new runs use the
in-process message bus; the earlier integration entries and deck assets remain historical records.

Validation used Python 3.12, ngspice 46 and spicelib 1.6.4 in Ubuntu WSL:

- Unchanged baseline: 124 passed, 5 skipped. After removal: 123 passed, 2 skipped (external-service tests removed
  or replaced; the remaining skips are opt-in live model tests). Ruff and `git diff --check` pass.
- The CLI smoke run on `test:flawed` resolved after one fix round: all 6 checks passed, 87 simulations,
  26 signed messages, 78 of 78 deliveries verified, no signature failures or missing messages. Generated
  schematics, plots, HTML and LaTeX reports, debate and transcript; PDF generation was not exercised.
- Regression checks cover local delivery, dropped proposals, concurrent-run isolation, startup cleanup,
  ignored legacy environment settings, offline diagnostics and rebuilding historical HTML/LaTeX reports.
- On Windows with the existing ngspice 41 executable and spicelib 1.6.4, both versions had the same 18 failures
  (SPICE output parsing and Windows file locking); no new failures. ngspice 42 with this reader also failed
  the unchanged baseline's simulation test. No simulator or dependency-compatibility code was changed.

## Make reports opt-in (2026-10-13)

- CLI and interactive runs now require `--report` to generate reports; `--no-pdf` and `--open` require it
  when starting a run. API requests default to `report: false`, and the web app's report checkbox starts off.
- The engine also defaults to no report. Event/message logs, final designs, schematics and simulation plots
  remain available on every run. Debate HTML, transcript, paper HTML, PDF and LaTeX are generated on request.
- `neurocircuits report <run id>` can generate reports later without repeating the circuit workflow and
  records the generated paths in the run's event log for the API and web app.
- Validation: 132 tests passed, 2 opt-in live model tests skipped in the existing Python 3.12/ngspice 46
  Linux environment; Ruff and `git diff --check` passed. Tests cover CLI and engine defaults, interactive
  flags, API opt-in, skipped report files/phases, explicit reports and deferred report generation.
