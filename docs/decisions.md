# Decisions (v2)

- **2026-10-10 pivot.** The spec-driven v1 (one circuit family, fault library, probe selection) is retired; the
  person asked for any circuit from language, debating agents, scope plots and a full-transcript report, as a
  pure-Python app. v1 stays under `backend/app`, `tests`, `evals`, `frontend`, `docs/archive` for history.
- **Netlists, not templates.** Agents write ngspice netlists directly (Claude is fluent in SPICE). The app parses
  them, refuses anything that is not a simulation, inlines the bundled part library and runs the brief's analyses.
- **The brief is the contract.** Node names, test sources, analyses and checks are fixed before any design, so
  every proposal is measured the same way and the fix loop has an objective definition of "fixed".
- **Decision rules kept from v1.** Veto, Pareto, unique weak dominance, Nash product against the previous
  round's choice, near-tie to the person, dissent above 0.10. They are pure functions in `council/bargaining.py`.
- **Fix loop on any failing check.** Soft failures start a fix round too (the agents may well fix them), but the
  run is "resolved" as soon as every hard check passes; remaining soft failures are reported, never hidden.
- **Lazy evaluators in `test:flawed`.** The offline backend's flawed mode skips `run_checks` in round 1 so the
  verification step catches the problem and the fix loop is exercised in `make smoke` and the tests.
- **NiceGUI in the same process** as the engine: the human gate is an asyncio Future resolved by a button; no
  WebSocket contract to maintain. Runs are background tasks; a question left unanswered for 15 minutes gets
  its default so a run never hangs.
- **Behavioural ICs.** The 555, comparator, regulators and op-amps are behavioural subcircuits (`sim/models`),
  verified on ngspice 47 (`docs/progress.md`). They draw no input current and ignore temperature; good enough
  to see a circuit work, and said so in the catalogue.
- **Old runs in `runs/`** written by v1 fold with errors and are hidden from the run list.

## Review fixes (v2, 2026-10-10)

Three Opus reviewers (runtime, security, numbers) confirmed 26 findings; the workflow's fix agent landed most of
them before the session limit and the rest were applied by hand:
- engine: a fix is adopted only when it verifies no worse (`Verification.rank`); a failed analysis is a hard
  failing row so the fix loop runs; Stop cancels the agent steps in flight and never asks a new question; a
  usage limit is a `RateLimited` event and the run ends with a clear outcome; the Nash status quo is matched by
  netlist hash; malformed answers are skipped; consensus needs at least two proposals.
- gates: decisions are validated against the question; a question cannot be answered twice.
- deck: `.model` types are an allowlist, `file=`/`wavefile` arguments and A/U/O/T/W/Y/Z/N devices are refused,
  titles are one line, and the assembled deck is scanned again before ngspice runs it.
- schematic: `save`, `format`, `file=` and friends are denied; the code runs in a fresh `python -I` subprocess.
- metrics: the -3 dB reference is the flat passband level (dc for a peaked low-pass), the generic corner picks
  the more attenuated side, rise/fall times are interpolated crossings, duty is time-weighted, overshoot is
  relative to the step, values outside the sweep are "not measured".
- checks/models: `i` of a source is the current it delivers (positive = supplying); op-amps, the 555, the
  comparator and the regulators draw their output current from the supply pins and have a quiescent current.
- canned backend: the symmetric 555 and the comparator oscillator now give the rate they claim.
- plots: the scope centres on the signal instead of 0 V.

## Generic agents, goal-only questions, CLI, paper report (2026-10-10)

- Personas are gone: the person picks the number of agents (2 to 6) and the model(s); every agent is the same
  independent designer and weighs the trade-offs itself.
- The intake may ask at most two questions and only about the goal; technical choices become assumptions.
- The clean report (`reports/<date>_<slug>/report.pdf` + `.tex` + figures) holds requirements, candidates,
  scores, disagreements, verification, revisions and the final design. The debate page and transcript stay in
  `runs/<id>/`. No LaTeX toolchain is installed here, so the PDF is printed from a LaTeX-styled page by Chromium.
- `python -m circuit_council.cli` with no arguments is the interactive flow with status chips.

## Review fixes, second pass (2026-10-10)

Second review pass (22 confirmed findings), one line each:
- engine, usage limit: a limit in a later design round keeps the proposals that finished, ends the rounds and verifies and reports the latest earlier choice instead of discarding it.
- service, Stop: `RunService.stop` answers an open question with `WaitingGate.stop_pending()`, and `check_decision` accepts the stopped decision for every kind, so a pending "pick a design" never hangs the run.
- engine, fix loop: a fix equal to the current netlist or to one already tried is skipped; every rejected fix goes to the next round's `previous_fixes` with what became of it (`ProposalView.outcome`); the loop ends when a round brings no new netlist, and only a different netlist that verifies no worse counts as adopted.
- engine, reports: every ending except a user Stop (resolved, unresolved, failed, including intake failure, infeasible brief and usage limit) writes the report and transcript; the CLI points at `st.transcript_path` only when it exists.
- CLI, Ctrl-C: the first Ctrl-C stops the run through its `RunControl` (it ends "stopped"), a second one quits with a one-line message; a run with no ending that no process holds (advisory lock on `runs/<id>/.live`, owned by `runs.py`) reads as `interrupted`.
- engine, later vetoes: netlist hashes vetoed in a later round are tracked; an earlier round's choice that a later round vetoed is not adopted (the latest unvetoed choice is, or the run is unresolved and says why).
- engine, Stop during the brief: the intake calls (draft and revision) run through `_steps`, so Stop cancels them.
- state fold: `HumanAnswered` returns to the status of the current phase (a tie answered in a fix round reads "fixing").
- schematic sandbox: the deny list is replaced by an allowlist (`elm.<Element class>` only, drawing/chaining method calls only, one-hop anchor reads, no `schemdraw` name, no aliasing/reassigning builtins, no attribute assignment, no `key=`/`**kwargs`); the child gets proxies (element classes and a Drawing factory), lowers its own limits (CPU, file size, files, no new processes) and on macOS runs under `sandbox-exec` (no network, no exec, writes only in the output directory, nothing readable under the home directory except Python, the package and the output directory).
- report SVGs: schematics are sanitised through an allowlist (`report/svgsafe.py`) before they are inlined (debate page, UI) or copied into the paper, the paper shows them through `<img>`, and Chromium prints and rasterises with JavaScript off and only files under the report directory loadable.
- op-amp slew: the gm stage current is clamped to SR*Cp (tanh), so each part slews at its datasheet rate (LM741 0.5, LM358 0.3, TL072 13, OPA2134 20, MCP6002 0.6 V/us; generic OPAMP 10 V/us, settable), listed in the catalogue.
- ac corners beyond the sweep: a corner the sweep shows to lie past an end is a bound (`metrics.Bound`, `CheckResult.bound`, shown ">= 100 kHz"), and `Check.passes_bound` settles ">"/"<" (and fails impossible targets) from it instead of a hard "not measured".
- op-amp swing: the output is a smooth clip at VCC-VOH / VEE+VOL per part (LM741/TL072 1.5 V, OPA2134 1 V, LM358 1.5 V high / 20 mV low, MCP6002 25 mV, generic 30 mV) on any supply, the anti-windup clamp follows those limits, and below VSMIN (LM741 10 V, TL072 7 V, OPA2134 5 V, LM358 3 V, MCP6002 1.8 V) a part does not amplify; the catalogue says so.
- rise/fall: the 0 %/100 % references are the settled levels (time-weighted histogram plateaus of a periodic wave, first and final level of a step), and an edge starts at the last 10 % crossing before the 90 % one.
- f_3db_hz: not measured (with a reason naming f_3db_low_hz / f_3db_high_hz / bandwidth_hz) when both ends of the sweep are stopbands; the canned amplifier brief and the intake prompt use f_3db_high_hz for bandwidth.
- flat traces: period, duty, rise, fall and overshoot need a swing above max(1 uV, 1e-4 of the level), else NaN with "the trace is flat (vpp x V)"; freq_hz stays 0 ("no periodic signal") so "does not oscillate" checks still work.
- overshoot: measured inside the brief's window, against the settled levels after the last rising edge of a periodic wave (a sine reads about 0 %) or against the final level of a step; NaN with a reason when the window holds no step.
- source sign: `i` of a voltage source is -I(+->-) * sign(V+ - V-) and `power_w` is -I(+->-) * (V+ - V-), both positive when the source supplies power whatever its polarity; documented in intake.md and `where_text`.
- scope: the screen is centred on the signals in the measurement window (`plots.scope_scale`, 8 divisions, centre snapped to a whole division and printed in the axis label), restoring the earlier fix.
- phase: `ac_at` wraps phase into (-180, 180], phase checks compare the turn closest to the target, and the Bode plot shifts the unwrapped curve so the phase at the peak lies in (-180, 180].
- notch and shelf: a flat end is the passband only when the other end is not more than 3 dB above it; a notch (two flat in-band ends, a dip 6 dB below) is measured around its dip (`f_notch_hz`, `notch_depth_db`, -3 dB edges and width).
- canned backend: the blinker's timing capacitor scales with the rate (resistors stay 10 k to 1 M, RB never negative), and the gain check is a dB range for 0.95 g to 1.05 g instead of a relative tolerance on a dB value.

## The council settles its own ties; evidence from the shown checks counts (2026-10-10)

- The person is never asked to pick a design. A near tie (Nash products within the tie margin) is settled by
  the council: highest Nash product, then fewer parts, then the earlier submission (`engine.break_tie`), and
  the statement says so. The only question a run can ask is the intake's goal question. (The user: "if its
  already close, just pick something".)
- An evaluator may cite, besides its own tool calls, the `measurement_id`s listed with the proposals' checks in
  its prompt (the engine's `run_checks` on every proposal, in the run-wide store). Live runs showed evaluators
  citing exactly those ids and losing their verdicts to the stricter rule.
- The CLI keeps the terminal to status chips: library warnings go to `runs/<id>/run.log` (printed too with
  `--verbose`). A run that ends without its report says so and prints the `report <id>` command to rebuild it.

## Schematics are drawn from the netlist, not by the model (2026-10-10)

- The report's schematics were schemdraw code written by the agents, placed by hand: labels collided and
  wires wandered. Now `sim/autoschematic.py` lays every drawing out from the parsed netlist: rails and ground
  become symbols on each pin, the signal chain runs left to right through every active device it can reach,
  shunts hang down, pull-ups go up, feedback parts sit on tracks above, nets the chain never reaches get rows of
  their own joined by net labels, and chains wider than one row wrap at a point no feedback crosses. Each row is
  drawn on its own, measured, and stacked.
- No Python-only tool did this already: ASG writes Xschem/KiCad files, netlistsvg needs Node, lcapy needs LaTeX.
- The agents no longer have to write drawing code (`schematic_code` is optional and the prompt says to leave it
  empty); their code is used only if the automatic layout fails. The paper draws its schematics afresh from each
  version's parts, so `cli report <id>` on an older run gets the new drawings too.

## The council talks over AGNTCY; the in-process bus stays the offline default (2026-10-11)

- Council messages travel as signed envelopes on a fabric (`backend/circuit_council/fabric`):
  - The default is the in-process bus. It is offline and keeps `make check` green.
  - `CC_FABRIC=slim` uses an AGNTCY SLIM group session per run.
  - `CC_DIRECTORY_ENDPOINT` publishes OASF records to the AGNTCY Directory.
  - `CC_OBSERVABILITY` sends spans through the AGNTCY Observe SDK.
  - The packages are an optional extra and are imported lazily.
- The engine publishes on the agents' behalf, each message under the sender's own SLIM App and Ed25519 key. The
  models still never touch the network, and prompts, tools and backends are unchanged.
- The fabric is not decoration. Each agent's evaluate context is built from its own inbox (verified signature,
  consistent sender name, netlist hash matching the engine's record). A proposal that did not arrive is left
  out with a non-fatal problem rather than silently added back.
- The event log stays the single source of truth for the fold. `fabric.jsonl` is the wire record, and the fold
  gets `FabricOpened` and `FabricClosed`.
- The labels are honest: the bus is always "in-process bus", never AGNTCY. Identities are deterministic
  development keys and are labelled that way.
- Ported from hackroute's fabric. Signing is re-implemented on `cryptography`, because hackroute's modified
  `agntcy_extensions` is not a dependency. Directory CIDs are matched on the full annotations, because the
  public key alone matched an older record with another model. Close timeouts are longer, because deleting an
  empty group session takes about 6 s.

## Remove the external agent fabric (2026-10-13)

- Supersedes the 2026-10-11 AGNTCY decision above: SLIM, Directory and Observe are removed.
- Keep the in-process bus, signed envelopes, per-agent inboxes, netlist-hash checks and `fabric.jsonl`.
- Remove service settings, CLI selection and probes, optional packages, Docker deployment and tracing hooks.
- Keep historical message and event fields readable so existing runs and reports remain usable.
- Circuit tools, model backends, bargaining, verification, fix rounds and report generation are unchanged.
