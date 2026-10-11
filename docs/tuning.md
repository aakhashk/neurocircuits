# Tuning the reference requirement (SPEC §24.3, CLAUDE.md "SPICE facts")

Status after the M1 review fixes, round 2 (2026-10-09). Numbers come from `scripts/demo_m1.py`,
`tests/test_spice_tuning.py` and `app.spice.montecarlo.mc` (5 % resistors / 10 % capacitors) on the four
seeded topologies of SPEC §8.2, with the behavioral op-amp `OPAMP_BEHAV` (GBW 1 MHz, output clamp at the
rails ∓ 30 mV, 25 mA current limit) and the `D1N4148` detector diode. Transients run until the detector is
in steady state (45 periods at 2 kHz for the 10 ms detector).

**The verdicts are tuned for the configuration the app runs**: `CC_MC_SAMPLES` = 50 (its default) with seed
0 (the tool surface's `mc_seed` and the protocol's `mc(..., seed=0)`), checked on every test run by
`test_yields_at_the_runtime_monte_carlo_configuration`; n = 200 on two other Monte Carlo seeds (100, 101)
confirms they are not a lucky draw (`CC_SLOW_TESTS=1`).

## The card

| field | SPEC §0 / M0 card | M1 review (superseded) | now | why |
|---|---|---|---|---|
| photodiode current | 50 nA – 5 µA (100 : 1) | 1.5 – 3 µA (2 : 1) | **1 – 3 µA (3 : 1)** | the widest range the detect / no-clip window allows (below) |
| `detect_threshold_v` | 1.0 V | 0.12 V | **0.05 V** | the 1N4148 loses ~0.3 V; 1.0 V above mid-rail is out of reach on 3.3 V |
| `max_output_v` | 3.0 V | 3.0 V | **3.0 V** (SPEC) | |
| `min_rejection_db` | 20 dB | 9 dB | **9 dB — needs sign-off** | only `3xMFB-Q5` reaches 20 dB; see below |
| kit capacitors | 1 nF … 10 µF | + 10/22/47/100 pF | **1 nF … 10 µF** (SPEC) | the TIA's pF compensation capacitor is kit-exempt now (docs/decisions.md) |
| interferer check | — | hard (Monte Carlo spec) | **advisory** | not one of SPEC §10's hard constraints; with 3 : 1 it would leave one passing seed |

### Why `min_rejection_db` cannot be 20 dB (sign-off needed)

With E12 parts the menu's two-stage topologies give, at 1500 / 2500 Hz: `2xMFB-stagger` 15.2 / 12.0 dB,
`1xMFB-Q8+gain` 13.8 / 10.5 dB, `2xMFB-Q3` 12.6 / 8.6 dB; only `3xMFB-Q5` (28.1 / 25.4 dB) clears 20 dB.
This is physics, not rounding: two ideal Q 3 stages exactly at 2 kHz give 9.0 dB at 2500 Hz, two Q 4 stages
12.5 dB, one Q 8 stage 11.4 dB; a two-stage filter needs Q ≈ 6.7 per stage for 20 dB. The kit grid also
cannot centre them better: the best E12 triple for the 2060 Hz stagger stage lands at 2078–2100 Hz and Q 8 at
2068 Hz, and that upward drift is what costs the 2500 Hz rejection. 20 dB would leave `3xMFB-Q5` as the only
admissible seed, against CLAUDE.md's "at least two seeds pass every hard constraint", and no amplitude or
threshold (the levers CLAUDE.md names) changes a rejection ratio. 9 dB is kept from the previous tuning: at
10 dB the stagger's runtime yield falls to about 0.5 (0.46–0.50 at thresholds 0.04–0.06 V), on the veto line. **SPEC 27 step 3 ("Nash picks 2xMFB-Q3")
cannot happen under any card that lets two seeds pass** — two Q 3 stages give 8.6 dB at 2500 Hz; the demo
should name `2xMFB-stagger`, or SPEC 8.2's two-stage entry should change (e.g. Q 4).

### The detect / no-clip window

With `U = max_output_v − supply/2` (1.35 V) the largest amplitude any op-amp output may have at `amp_max`,
and `L = (detect_threshold_v + V_diode) · 1.05` (0.37 V at 0.05 V) the amplitude the detector needs at
`amp_min`, a linear chain works only if `amp_max / amp_min ≤ U / L` (3.67 here). A 3 : 1 range leaves a
factor 1.22 of slack for the part spread of the chain gain at f0, which is wide: 5th–95th percentile of
`vpp(gain_out, 2 kHz, amp_min)` relative to nominal, simulated (n = 400) / from the design equations
(`chain_spread`, 400 draws): `3xMFB-Q5` 0.547–1.081 / 0.557–1.041, `2xMFB-stagger` 0.675–1.183 /
0.682–1.177, `1xMFB-Q8+gain` 0.552–1.112 / 0.563–1.203, `2xMFB-Q3` 0.782–1.127 / 0.776–1.115. The spread is
what limits every yield; a threshold above ~0.06 V shrinks the window enough that `3xMFB-Q5` (skewed down)
and the stagger lose more boards to "det_v below threshold" than the threshold gains elsewhere
(0.04 V: 0.84 / 0.64 / 0.52, 0.06 V: 0.66 / 0.60 / 0.44, 0.08 V: 0.52 / 0.52 / 0.44 for
Q5 / stagger / Q8 at n = 50, seed 0, 9 dB). At 0.04 V `1xMFB-Q8+gain` clears the yield veto too (three
passing seeds, nothing fails exactly one constraint); 0.05 V keeps the clearest margins on both sides.

### The interferer check is advisory

SPEC §0 ends the chain in "peak detector → threshold", so ideally the strongest interferer (3 µA at 1500 or
2500 Hz) keeps the detector below the threshold. That needs roughly
`min_rejection_db > 20·log10(amp_max / amp_min) + 20·log10(A_min / (threshold + V_diode))` ≈ 9.5 + 1–2 dB at
3 : 1 (rough: the diode drop grows with the current), and only `3xMFB-Q5` has it (the stagger reads 0.073 V, Q8 0.126 V, Q3 0.175 V at 2500 Hz against
0.05 V). As a hard constraint it forced a 2 : 1 range (previous tuning); with 3 : 1 at most one seed could
pass. SPEC §10's veto table does not contain it, so it is now **advisory**: `default_spec_fn` reports it in
`SpecVerdict.advisories` when the interferer transients were run (`analyses` with `tran_rej`; Monte Carlo
counts it in `notes["advisories"]`), the yield ignores it, and the card lists it under `soft_preferences`
("once settled", i.e. in steady state: at the onset of a 2500 Hz, 3 µA interferer the filter rings and the
10 ms detector holds that peak for several milliseconds, measured on the previous card as 7.8 ms above the
threshold for Q8). It gives Selectivity an argument the hard constraints do not settle.

## The four seeds against the card

Hard constraints (`default_spec_fn`): rejection ≥ 9 dB at 1500 and 2500 Hz on the last filter output;
`clip_fraction ≤ 0.02` (samples within 50 mV of a rail) and `headroom_v ≥ 0.3 V` at amp_max on every op-amp
output (from the transient at f0); `det_v ≥ 0.05 V` at f0 / amp_min; Monte Carlo yield ≥ 0.5 (Robustness
veto); every part in the kit (the TIA's compensation capacitor excepted).

| seed | TIA Rf · gain | rejection 1500 / 2500 | worst headroom @ 3 µA | det_v @ 1 µA | interferer det_v 1500 / 2500 @ 3 µA (advisory) | yield, runtime (n = 50, seed 0) | yield n = 200 (seeds 100 / 101) | verdict |
|---|---|---|---|---|---|---|---|---|
| `3xMFB-Q5` | 10 k · 3.55 | 28.1 / 25.4 dB | 0.46 V | 0.128 V | 0.001 / 0.002 V | **0.72** | 0.735 / 0.750 | **passes all** |
| `2xMFB-stagger` | 33 k · 3.13 | 15.2 / 12.0 dB | 0.41 V | 0.138 V | 0.028 / 0.073 V | **0.60** | 0.625 / 0.605 | **passes all** |
| `1xMFB-Q8+gain` | 56 k · 7.96 | 13.8 / 10.5 dB | 0.32 V | 0.161 V | 0.050 / 0.126 V | **0.44** | 0.340 / 0.385 | passes every nominal check, fails **exactly one**: yield |
| `2xMFB-Q3` | 15 k · 3.61 | 12.6 / 8.6 dB | 0.40 V | 0.142 V | 0.064 / 0.175 V | 0.32 | 0.235 / 0.235 | fails rejection at 2500 Hz (and yield) |

Why the samples fail (n = 200, MC seeds 100 + 101, 400 samples; a sample can fail several checks):
`3xMFB-Q5` 97 × det_v at amp_min (the detuned-filter tail), 6 × headroom; `2xMFB-stagger` 84 × rejection at
2500 Hz, 57 × headroom, 17 × det_v, 12 × rejection at 1500 Hz; `1xMFB-Q8+gain` 151 × rejection at 2500 Hz,
86 × headroom, 34 × det_v, 20 × rejection at 1500 Hz; `2xMFB-Q3` 272 × rejection at 2500 Hz, 36 × headroom,
17 × rejection at 1500 Hz.

Which stage is to blame (`fails_by_stage`, the culprit: the most detuned filter for rejection / detection
failures, the clipping stage for swing failures; the same 400 samples): `3xMFB-Q5` bpf1 34, bpf2 29,
bpf3 34, gain 6; `2xMFB-stagger` bpf2 64, bpf1 34, gain 56; `1xMFB-Q8+gain` bpf1 171, gain 84;
`2xMFB-Q3` bpf1 160, bpf2 129, gain 17. (`notes["fails_by_check_node"]` keeps where the first failing check
was measured: for `3xMFB-Q5` that is `det` 97 times.)

Selectivity (wants `3xMFB-Q5`, and the interferer advisory backs it), Robustness (vetoes `1xMFB-Q8+gain` on
yield) and Kit (5 op-amps = two MCP6004s for `3xMFB-Q5`, 3 for `1xMFB-Q8+gain`) have something to argue about.

## Seeded chain sizing (`app/circuits/seeds.py`)

1. Solve the filters (SPEC §8.1 rounding, ties within 2 % of the best rounding error broken by realised
   f0 / Q) and evaluate each one's realised gain **at the target f0** (`mfb_gain_at`; the staggered stages
   are detuned from it): product `K_bpf`, running maximum `K_peak`.
2. Window: `L = (detect_threshold_v + 0.30 V) · 1.05`, `U = max_output_v − supply/2`.
3. Placement: `chain_spread` draws 400 tolerance samples of the filter parts, the TIA `Rf` and the gain
   stage's `Rf` / `Rg` (design equations, fixed seed) and `place_chain` picks the nominal amplitude at
   amp_min that keeps the most draws inside `L ≤ A·k` and `A·k·amp_max/amp_min ≤ U`, with the nominal design
   itself at least 8 % inside the window. Three Q 5 stages (spread skewed down) sit near the top of the
   window, the stagger (spread skewed up) lower. `G_total = A_min / amp_min`.
4. TIA: `Rf ≤ min(G_total / (K_bpf · 3), U / (amp_max · K_peak), 0.15 V / amp_max)`, 10 kΩ–1 MΩ, chosen among
   the kit values next to the ideal one together with the gain stage's realised E12 gain so the product
   lands closest to `G_total`; `Cf = 22 pF` (above the stability floor `sqrt(Cpd / (2π Rf GBW))`, an E12
   ceramic, kit-exempt).
5. Gain stage: `G = G_total / (Rf · K_bpf)`, at least ~3 so its faults are visible (a 1.01 follower made
   F04 / F10 / F15 / F18 / F22 / F29 indistinguishable from a good board); `Rg` is the kit value near 10 kΩ
   that realises `G` best. `1xMFB-Q8+gain` gets the high gain stage (8).
6. Detector: `tau_s = 10 ms` → 1 MΩ ‖ 10 nF (largest kit resistor, lowest diode current).

**The seeds only roughly match their labels** (E12 grid; simulated per-stage response `|V(out)/V(in)|`):
`2xMFB-stagger` realises its stages at 1910 / 2083 Hz (Q 4.31 / 3.96), i.e. −4.5 % / +4.1 % instead of
−3 % / +3 % (equations: 1925 / 2100 Hz), so the pair is ~45 % further apart than designed; brute-force E12
search finds closer triples (1938.5 Hz from 27 k / 2.2 k / 150 k at 4.7 nF, 2078 Hz from 100 k / 4.7 k / 270 k
at 2.2 nF) because SPEC §8.1's least-total-rounding-error rule weights R1 (which mostly sets the gain) as much
as R2 and R3. `3xMFB-Q5` stages sit 1.8 % low (1965 Hz, Q 5.17) and carry gain 2.28 instead of 2;
`1xMFB-Q8+gain` sits 1.8 % high (2036 Hz, Q 8.14). The template path at the card's 1 MHz GBW lands within 2 %
of each stage's reported `actual` f0 (`test_template_path_at_the_cards_gbw_matches_the_realised_params`).
Not changed: the chain sizing re-sizes the gain downstream, and the rounding rule is SPEC §8.1's.

A slower detector is a settling-time trade, not a diode-drop one: with R fixed at 1 MΩ the diode current is
set by R, so 1 MΩ ‖ 100 nF reaches the same steady state as 10 nF but needs ~200 ms to get there.

## Fault visibility on the seeds

Every library fault moves some probe reading (2 kHz at both amplitudes, or the DC probe) by more than the
SPEC §12.3 measurement noise on every seed it applies to, except the subtle F08 (`det.R1` +30 %) and the
two `no_fault` entries (`test_every_non_subtle_fault_is_visible_on_some_probe`); F27 (`tia.Cf` ×100 =
2.2 nF) depends on `Rf`: the TIA corner `1/(2π Rf · 2.2 nF)` is 7.2 kHz with 10 kΩ (−0.3 dB at 2 kHz on
`3xMFB-Q5`), 2.2 kHz with 33 kΩ (−2.6 dB, stagger) and 1.3 kHz with 56 kΩ (−5 dB, Q8); its hint says so.
F10 and F15 (gain stage `Rg` open / `Rf` shorted) read the same by design (both give a follower); F29 is a
10 kHz micropower op-amp.

## Timing (this machine, 10 cores)

- cold AC sweep (100 pts/decade, 100 Hz–20 kHz): ≈ 30 ms; a cache hit ≈ 3 ms.
- transient: 20 periods ≈ 160 ms, the 45-period default for a 10 ms detector ≈ 250 ms (one ngspice process).
- 50-sample Monte Carlo (AC + 2 transients per sample = 150 sims): ≈ 3–4 s cold, < 1 s warm.
- `scripts/demo_m1.py` (~640 sims): ≈ 15 s cold, 2 s warm.
- n = 200 on two MC seeds for all four seeds (4800 sims): ≈ 4 min cold, 15 s warm.

## Phase 1 tension (SPEC §24.3, real simulations, no LLM)

`tests/test_integration_phase1.py` runs phase 1 on the reference card and the four seeds with fake members
whose scores are SPEC §10's formulas on real simulations (10-sample Monte Carlo, seed 0, scores to two
decimals; definitions in the test's docstring) and the scenario's Monte Carlo event after round 2.

| seed | Selectivity | Robustness (yield, n = 10) | Headroom (`headroom_v / supply`) | Kit without / with the package term | vetoed by |
|---|---|---|---|---|---|
| `3xMFB-Q5` (5 op-amps, 2 × MCP6004) | 0.89 | 0.80 | 0.14 | 0.98 / **0.78** | — |
| `2xMFB-stagger` (4) | 0.23 | 0.60 | 0.13 | 0.98 / 0.98 | — |
| `1xMFB-Q8+gain` (3) | 0.16 | 0.40 | 0.10 | 0.99 / 0.99 | Robustness (yield < 0.5) |
| `2xMFB-Q3` (4) | 0.09 | 0.40 | 0.12 | 0.99 / 0.99 | Selectivity (8.6 dB < 9), Robustness |

**Without a cost for the second chip there is no dissent**: Selectivity, Robustness and Headroom all prefer
`3xMFB-Q5`; Kit's favourites (the single-chip `2xMFB-Q3`, then `1xMFB-Q8+gain`) are vetoed in rounds 1 and 2,
and a vetoed design is not an alternative an agent can dissent for (docs/decisions.md); in round 3 Kit
rates `3xMFB-Q5` and the stagger the same (0.98) and phase 1 ends `dominant`. Headroom normalised by the
supply cannot produce a dissent on these seeds either (0.10–0.14 spread, the margin is 0.10).

**Tuning applied (SPEC §26 "add 2xMFB vs 3xMFB cost term to Kit"; CLAUDE.md "penalise designs that need a
second chip")**: Kit subtracts 0.2 per MCP6004 package beyond the first (`ceil(opamp_count / 4) - 1`). Then:
round 1 Kit proposes `2xMFB-Q3` (vetoed), round 2 `1xMFB-Q8+gain` (vetoed), Monte Carlo event, round 3 the
stagger survives: Pareto {`3xMFB-Q5`, `2xMFB-stagger`}, Nash keeps `3xMFB-Q5` (the status quo: every agent
gains 0.10 over its disagreement point, the stagger costs Selectivity 0.66 and Robustness 0.20), and **Kit
dissents, preferring `2xMFB-stagger` by 0.20** (0.98 vs 0.78); round 4 repeats it and converges. No
escalation. The M3 Kit prompt should carry the same cost of a second package. (SPEC §27 step 3's "Nash picks
`2xMFB-Q3`" still cannot happen: `2xMFB-Q3` fails the rejection limit, see above.)
