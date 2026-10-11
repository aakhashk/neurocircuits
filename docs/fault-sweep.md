# Fault sweep: the whole fault library on `beacon-demo-01` (2026-10-10)

Every fault in `backend/app/faults/beacon_faults.yaml` (33 of them) replayed through the code path that
`python -m app.cli replay --scenario beacon-demo-01 --fault <id>` runs. That is `RunEngine` with the five
`CouncilAgent`s on the rule-based `test` backend (no network), the CLI's tool surface and step budget, 12 Monte
Carlo boards per design, 4-sample phase-2 predictions and seed 0. Each run includes phase 1, the build sheet,
acceptance on the fault-injected replay bench, phase 2 and the fix loop. The scenario settings are the demo's:
measurement noise 0.03, at most 8 probes, `phase2.acceptance_as_evidence: false`, and the replay policy
`unidentifiable: physical_check`, `unmodeled: stop`, `budget: stop`. The diagnosis threshold (0.85) and all
prior and likelihood maths are unchanged.

```
CC_LLM_BACKEND=test $PY scripts/fault_sweep.py --json sweep.json                 # the table below
CC_LLM_BACKEND=test $PY scripts/fault_sweep.py --set phase2.acceptance_as_evidence=true
CC_LLM_BACKEND=test $PY scripts/fault_sweep.py --policy unidentifiable=stop
```

Up to 4 faults run concurrently in one event loop, sharing the warm simulation cache (`runs/_simcache`). The
whole library took **117 s** wall, between 5.7 and 20.9 s per fault while three others ran alongside it. The
two variant sweeps took 81 s and 82 s.

Phase 1 always picks **`2xMFB-Q7`** (Nash, Monte Carlo yield 67 % of 12 boards). Three faults (F01, F13,
F26) are on `bpf3`, a stage that design does not have. They are replayed on the first seed that has it
(`3xMFB-Q5`), as the engine does (`app.replay.board_for`), and the run log says so ("Applicable" column).

## Result

**Outcomes:** 23 diagnosed, 9 pass acceptance (no mismatch, so phase 2 never starts), 1 unmodeled. All 23
diagnoses name the injected fault, with no wrong diagnoses. Both `no_fault` boards pass acceptance, so there
are no false alarms. On average a diagnosis takes 1.6 probes (37 probes for 23 diagnoses, at most 4).

Columns: *Applicable*: `yes`, or the seed the fault was replayed on. *Acceptance mismatches*: the stage outputs
outside their SPEC 12.1 band (3 sigma of the phase-2 predictor's Monte Carlo spread plus bench noise; the CLI's
replay predictor uses 4 samples where SPEC 12.1 says 10). *Hyps*: hypotheses on the table,
`h0` included. *True hyp on table*: some agent proposed the injected fault. *Probes*: probes used in the first
phase 2 (acceptance readings not counted). *Leading hypothesis (p)*: the leader when phase 2 stopped.
*Matches*: is the leader the injected fault (correct?). *Physical check*: what the replay technician reported
on an unidentifiable card. *s*: wall seconds for the whole run, phase 1 to the fix.

| Fault | Kind @ location | Applicable | Acceptance mismatches | Hyps | True hyp on table | Probes | Outcome | Leading hypothesis (p) | Matches | Physical check | s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F01 | value_wrong @ bpf3.R2 | seed 3xMFB-Q5 | bpf3_out, gain_out | 5 | yes | 1 | diagnosed | value_wrong @ bpf3.R2 (1.00) | yes | confirmed value_wrong @ bpf3.R2 | 16.1 |
| F02 | open @ bpf2.R3 | yes | bpf2_out, gain_out | 6 | yes | 1 | diagnosed | open @ bpf2.R3 (1.00) | yes | - | 15.9 |
| F03 | value_wrong @ bpf1.R1 | yes | bpf1_out, bpf2_out, gain_out | 6 | yes | 1 | diagnosed | value_wrong @ bpf1.R1 (1.00) | yes | - | 15.9 |
| F04 | value_wrong @ gain.Rf | yes | gain_out | 6 | yes | 1 | diagnosed | value_wrong @ gain.Rf (1.00) | yes | - | 16.9 |
| F05 | value_wrong @ tia.Rf | yes | tia_out, bpf1_out, bpf2_out, gain_out | 4 | yes | 1 | diagnosed | value_wrong @ tia.Rf (1.00) | yes | - | 14.9 |
| F06 (subtle) | value_wrong @ bpf2.R2 | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 8.5 |
| F07 | value_wrong @ bpf2.R1 | yes | bpf2_out, gain_out | 6 | yes | 1 | diagnosed | value_wrong @ bpf2.R1 (1.00) | yes | - | 16.5 |
| F08 (subtle) | value_wrong @ det.R1 | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 8.4 |
| F09 | open @ bpf1.R1 | yes | bpf1_out, bpf2_out, gain_out | 5 | yes | 2 | diagnosed | open @ bpf1.R1 (0.87) | yes | - | 13.6 |
| F10 | open @ gain.Rg | yes | gain_out | 6 | yes | 3 | diagnosed | open @ gain.Rg (1.00) | yes | confirmed open @ gain.Rg | 14.7 |
| F11 | open @ tia.Rf | yes | det_out, tia_out, bpf1_out, bpf2_out, gain_out | 5 | yes | 1 | diagnosed | open @ tia.Rf (1.00) | yes | - | 12.8 |
| F12 | open @ det.C1 | yes | det_out | 4 | yes | 2 | diagnosed | open @ det.C1 (1.00) | yes | confirmed open @ det.C1 | 12.8 |
| F13 | short @ bpf3.C1 | seed 3xMFB-Q5 | bpf3_out, gain_out | 5 | yes | 2 | diagnosed | short @ bpf3.C1 (1.00) | yes | confirmed short @ bpf3.C1 | 14.5 |
| F14 | short @ bpf2.R1 | yes | det_out, bpf2_out, gain_out | 5 | yes | 2 | diagnosed | short @ bpf2.R1 (0.94) | yes | - | 14.0 |
| F15 | short @ gain.Rf | yes | gain_out | 6 | yes | 4 | diagnosed | short @ gain.Rf (1.00) | yes | refuted open @ gain.Rg, swapped @ gain.Rf; confirmed short @ gain.Rf | 15.2 |
| F16 | swapped @ bpf1.R1 | yes | det_out, bpf1_out, bpf2_out, gain_out | 6 | yes | 2 | diagnosed | swapped @ bpf1.R1 (1.00) | yes | - | 14.2 |
| F17 | swapped @ bpf2.R1 | yes | bpf2_out, gain_out | 6 | yes | 1 | diagnosed | swapped @ bpf2.R1 (0.95) | yes | - | 12.9 |
| F18 | swapped @ gain.Rf | yes | gain_out | 6 | yes | 3 | diagnosed | swapped @ gain.Rf (1.00) | yes | confirmed swapped @ gain.Rf | 13.3 |
| F19 | swapped @ tia.Rf | yes | tia_out, bpf1_out, bpf2_out, gain_out | 5 | yes | 1 | diagnosed | swapped @ tia.Rf (0.99) | yes | - | 11.6 |
| F20 | missing_vref @ bpf2.vref | yes | bpf2_out, gain_out | 6 | yes | 1 | diagnosed | missing_vref @ bpf2.vref (1.00) | yes | - | 15.0 |
| F21 | missing_vref @ tia.vref | yes | tia_out, bpf1_out, bpf2_out, gain_out | 4 | yes | 1 | diagnosed | missing_vref @ tia.vref (1.00) | yes | - | 15.9 |
| F22 | missing_vref @ gain.vref | yes | det_out, gain_out | 6 | no | 1 | unmodeled | h0 (no modelled fault) (1.00) | no | - | 16.6 |
| F23 | supply_sag @ supply | yes | det_out | 4 | yes | 1 | diagnosed | supply_sag @ supply (1.00) | yes | - | 18.2 |
| F24 | supply_sag @ supply | yes | det_out | 4 | yes | 1 | diagnosed | supply_sag @ supply (1.00) | yes | - | 17.3 |
| F25 | wrong_cap_decade @ bpf1.C1 | yes | bpf1_out, bpf2_out, gain_out | 5 | yes | 3 | diagnosed | wrong_cap_decade @ bpf1.C1 (1.00) | yes | confirmed wrong_cap_decade @ bpf1.C1 | 18.3 |
| F26 | wrong_cap_decade @ bpf3.C2 | seed 3xMFB-Q5 | bpf3_out, gain_out | 5 | yes | 1 | diagnosed | wrong_cap_decade @ bpf3.C2 (1.00) | yes | confirmed wrong_cap_decade @ bpf3.C2 | 20.9 |
| F27 | wrong_cap_decade @ tia.Cf | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 7.5 |
| F28 | opamp_slow @ bpf1.opamp | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 5.7 |
| F29 | opamp_slow @ gain.opamp | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 10.9 |
| F30 | reversed_diode @ det.D1 | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 13.3 |
| F31 | no_fault @ none | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 14.3 |
| F32 | no_fault @ none | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 11.3 |
| F33 (subtle) | value_wrong @ bpf1.R3 | yes | - | - | no | 0 | verified-no-mismatch | - | - | - | 9.7 |

### Probe sequences (demo settings)

Each line gives the probe, its expected information gain, the reading (vpp / dc), and the leading hypothesis
after the belief update. Diagnoses that took more than one probe:

```
F09  1. gain_out@2000Hz/min (1.23 bits, 0.000/1.649 V -> open @ bpf1.R1 0.76)
     2. gain_out@1500Hz/max (0.17 bits, 0.000/1.646 V -> open @ bpf1.R1 0.87)
F10  1. gain_out@2000Hz/min (0.81 bits, 0.073/1.649 V -> open @ gain.Rg 0.44)
     2. gain_out@2500Hz/max (0.15 bits, 0.018/1.646 V -> open @ gain.Rg 0.54)
     3. gain_out@1500Hz/max (0.09 bits, 0.018/1.648 V -> open @ gain.Rg 0.56)   then check: confirmed open @ gain.Rg
F12  1. det_out@2500Hz/max (0.47 bits, 0.015/1.650 V -> value_wrong @ det.R1 0.50)
     2. det_out@1500Hz/max (0.18 bits, 0.012/1.648 V -> open @ det.C1 0.61)     then check: confirmed open @ det.C1
F13  1. gain_out@2000Hz/min (0.62 bits, 0.000/1.646 V -> value_wrong @ bpf3.R2 0.60)
     2. gain_out@2500Hz/max (0.19 bits, 0.000/1.648 V -> short @ bpf3.C1 0.45)  then check: confirmed short @ bpf3.C1
F14  1. gain_out@1500Hz/max (1.44 bits, 3.009/1.648 V -> h0 (no modelled fault) 0.67)
     2. bpf2_out@1500Hz/min (0.87 bits, 3.114/1.635 V -> short @ bpf2.R1 0.94)
F15  1. gain_out@2000Hz/min (0.81 bits, 0.073/1.649 V -> open @ gain.Rg 0.44)
     2. gain_out@2500Hz/max (0.15 bits, 0.018/1.646 V -> open @ gain.Rg 0.54)
     3. gain_out@1500Hz/max (0.09 bits, 0.018/1.648 V -> open @ gain.Rg 0.56)   then check: refuted open @ gain.Rg,
     4. gain_out@2500Hz/min (0.02 bits, 0.006/1.655 V -> short @ gain.Rf 0.76)       swapped @ gain.Rf; later confirmed short @ gain.Rf
F16  1. gain_out@2000Hz/min (1.51 bits, 3.007/1.650 V -> h0 (no modelled fault) 0.55)
     2. det_out@1500Hz/max (0.99 bits, 0.051/2.930 V -> swapped @ bpf1.R1 1.00)
F18  1. gain_out@2000Hz/min (0.81 bits, 0.083/1.649 V -> value_wrong @ gain.Rf 0.42)
     2. gain_out@2500Hz/max (0.21 bits, 0.020/1.646 V -> open @ gain.Rg 0.41)
     3. gain_out@1500Hz/max (0.13 bits, 0.021/1.648 V -> open @ gain.Rg 0.43)   then check: confirmed swapped @ gain.Rf
F25  1. gain_out@2000Hz/min (1.23 bits, 0.010/1.649 V -> open @ bpf1.R1 0.55)
     2. gain_out@1500Hz/max (0.24 bits, 0.012/1.646 V -> wrong_cap_decade @ bpf1.C1 0.63)
     3. gain_out@2500Hz/max (0.08 bits, 0.007/1.648 V -> wrong_cap_decade @ bpf1.C1 0.67)  then check: confirmed
```

The one-probe diagnoses were F01, F02, F03, F04, F05, F07, F11, F17, F19, F20, F21, F23, F24 and F26 (F01 and
F26 then needed a physical check). Most used `gain_out@2000Hz/min`. The TIA faults (F05, F19, F21) used
`tia_out@1500Hz/max` and the supply faults (F23, F24) used `det_out@2500Hz/max`.

### The same library under two other settings

The middle column turns the acceptance readings back into step-0 evidence (`acceptance_as_evidence: true`,
which is the code default). The right column replaces the physical check with SPEC 15's plain replay rule
`unidentifiable: stop`. Each cell gives the outcome and the number of probes. "check" means the replay
technician's physical check settled the case. "leader right" or "leader wrong" says whether the hypothesis
leading at the stop was the injected fault.

| Fault | Demo (`false`, `physical_check`) | Acceptance as evidence (`true`) | `unidentifiable: stop` |
|---|---|---|---|
| F01 | diagnosed, 1 + check | diagnosed, 0 (posterior 0.85) | unidentifiable, 1, leader right |
| F02, F03, F04, F05, F07, F11, F17, F19, F20, F21, F23, F24 | diagnosed, 1 | diagnosed, 0 | diagnosed, 1 |
| F09 | diagnosed, 2 | diagnosed, 0 | diagnosed, 2 |
| F10 | diagnosed, 3 + check | diagnosed, 2 + check | unidentifiable, 3, leader right |
| F12 | diagnosed, 2 + check | diagnosed, 0 | unidentifiable, 2, leader right |
| F13 | diagnosed, 2 + check | diagnosed, 0 | unidentifiable, 2, leader right |
| F14 | diagnosed, 2 | diagnosed, 0 | diagnosed, 2 |
| F15 | diagnosed, 4 + 2 checks | diagnosed, 2 + check | unidentifiable, 3, **leader wrong** (open @ gain.Rg) |
| F16 | diagnosed, 2 | diagnosed, 0 | diagnosed, 2 |
| F18 | diagnosed, 3 + check | diagnosed, 3 + check | unidentifiable, 3, **leader wrong** (open @ gain.Rg) |
| F22 | unmodeled, 1 | unmodeled, 0 | unmodeled, 1 |
| F25 | diagnosed, 3 + check | diagnosed, 0 | unidentifiable, 3, leader right |
| F26 | diagnosed, 1 + check | diagnosed, 0 + check | unidentifiable, 1, **leader wrong** (value_wrong @ bpf3.R2) |
| F06, F08, F27-F33 | passes acceptance | passes acceptance | passes acceptance |
| **Totals** | 23 diagnosed, 9 pass, 1 unmodeled | 23 diagnosed, 9 pass, 1 unmodeled | 15 diagnosed, 8 unidentifiable, 9 pass, 1 unmodeled |

## Analysis

**Caught by acceptance alone.** When the acceptance readings count as evidence, 19 faults are diagnosed before
any probe: F01, F02, F03, F04, F05, F07, F09, F11, F12, F13, F14, F16, F17, F19, F20, F21, F23, F24, F25. F01
gets there at 0.85, right at the threshold. F26 also has 0 probes, but only after a physical check at step 0. The acceptance
probes cover every stage output at f0 with the strongest input, so any fault that clips or kills a filter
stage is already plain from them. In the demo setting the same 19 cost one or two probes each.

**Need probes even with the acceptance readings.** F10, F15 and F18, all in the gain stage. Acceptance shows
only `gain_out` out of band, and four gain-stage hypotheses explain that reading (Rg open, Rf shorted, Rf/Rg
swapped, Rf a decade low). After the first probe, the `gain_out` readings are about 20 mV and the hypotheses
predict nearly the same values there, so each further probe adds little (0.02 to 0.21 bits).

**Unidentifiable twins (resolved by the physical check).** Eight faults reach the SPEC 12.5 unidentifiable
card (best remaining probe under 0.05 bits, or none left) in the demo setting. Under `unidentifiable: stop`,
these are the 8 runs that end without a diagnosis, and in 3 of them the leading hypothesis is wrong:
- **F10 / F15**: in the non-inverting gain stage (gain = 1 + Rf/Rg), Rg open and Rf shorted are the same
  circuit, a unity-gain follower. No probe can
  tell them apart. F18 (Rf/Rg swapped) reads almost the same. Under `stop`, F15 and F18 end with "Rg open"
  leading, which is wrong for both. With the physical check (lift `R_gain_Rg` or `R_gain_Rf` and measure it),
  all three end correct. F15 needed two checks: the first refuted "Rg open" and "Rf/Rg swapped", and probe 4
  then raised "Rf shorted", which the second check confirmed.
- **F01 / F26 / F13**: BPF3 R2 a decade low, BPF3 C2 a decade low and BPF3 C1 shorted all leave next to
  nothing at `bpf3_out` and `gain_out` at every menu frequency. For F26 the prior favours the R2 twin, so
  `stop` ends on the wrong part.
- **F12**: detector hold capacitor missing versus detector bleed resistor at the wrong value. The two predict
  nearly the same `det_out` readings at every menu probe (0.47 bits, then 0.18, then under 0.05).
- **F25**: BPF1 C1 ten times too large versus BPF1 R1 open. Both leave almost nothing at BPF1's output at
  every menu frequency.

The `physical_check` policy turns all 8 into correct diagnoses without changing any likelihood maths. The
replay technician only answers the check the card names, truthfully, on the fault-injected board. That is
why it is now the replay default (docs/decisions.md).

**Unmodeled.** F22 (gain-stage reference pin at ground) is the one fault no agent proposes, so it was never on
the table. One probe (`gain_out` dc 3.263 V, the output stuck at the rail) sends `h0` to 1.00, and the
`unmodeled: stop` policy ends the run honestly with "the measurements match none of the hypotheses" rather
than a wrong diagnosis.

**Missed by acceptance (no debug).** Nine boards pass every SPEC 12.1 band, so phase 2 never starts:
- **The three subtle faults (expected):** F06 (BPF2 R2 +30 %: `bpf2_out` 0.118 V in 0.065 to 0.336), F08
  (detector R1 +30 %) and F33 (BPF1 R3 -30 %: `bpf1_out` 0.044 V in 0.039 to 0.177).
- **F27** (TIA Cf x100): `tia_out` 0.059 V, where a good board reads 0.061 V (band 0.030 to 0.092).
- **F28** (slow op-amp in BPF1, GBW 100 kHz): `bpf1_out` 0.049 V in 0.039 to 0.177.
- **F29** (slow op-amp in the gain stage, GBW 10 kHz): `gain_out` 0.953 V in 0.671 to 2.577.
- **F30** (detector diode backwards): `det_v` -0.075 V against a band of -0.076 to 0.182 V, which is 1 mV
  inside the band. The DC level at `det_out` with the strong input is -0.586 V (against +0.586 V on a good
  board), but SPEC 12.1 judges only the ripple (vpp) there, and the ripple matches.

These are acceptance-band blind spots, not phase-2 failures. On `2xMFB-Q7`, with the CLI's 4-sample replay
predictions, the 3-sigma bands are wide: `gain_out` 0.67 to 2.58 V, `det_v` -0.08 to 0.18 V. A check that
also judged `det_out` DC at the strong input would catch F30 at no extra cost. That is a SPEC change, so it is
listed for sign-off rather than made.

**False alarms on the two `no_fault` boards.** None. F31 and F32 pass acceptance (`det_v` 0.074 V, every
`vpp` near nominal) and the run ends "Build verified". The replay bench reads the board at nominal part values
plus the scenario's noise, so F32 ("parts near their tolerance limits") reads the same as F31 at seed 0. The
false-alarm check therefore covers measurement noise, not parts at their tolerance limits.

## Demo fault: F14 (BPF2 R1 shorted by a stray wire)

The criteria for the demo fault (SPEC 27 steps 4 and 5):
1. It fits the design phase 1 actually decides (`2xMFB-Q7`) without falling back to a seed.
2. The first stage output out of band is `bpf2_out`.
3. With the demo settings (acceptance not used as evidence), the probes alone find it in 2 to 4 probes, with
   no physical check, so the audience sees the EIG table, the bids and the belief chart move.
4. The fix verifies.

The faults with a `bpf2_out` mismatch are F02, F07, F14, F17 and F20. Only **F14** takes more than one
probe; the others are diagnosed after one. The sweep confirms the choice. The mismatches are `det_v` 1.298 V
(expected 0.053 +- 0.129), `bpf2_out` 3.361 V (expected 0.201 +- 0.135) and `gain_out` 3.167 V (expected
1.624 +- 0.953). `tia_out` and `bpf1_out` are in band. The diagnosis is "short at bpf2.R1", posterior 0.94,
after 2 probes, and the fix ("remove the solder bridge across R_bpf2_R1") verifies. Both scenario YAMLs stay
on F14. The CLI's phase 2:

```
Phase 2 - debug
  Hypotheses (4 + h0), prior: value_wrong at bpf2.R2 (selectivity) 0.45, supply_sag at supply (headroom) 0.02, value_wrong at bpf2.R1 (kit) 0.45, short at bpf2.R1 (assembly) 0.05
  Beliefs before the first probe: value_wrong at bpf2.R2 (selectivity) 0.45, value_wrong at bpf2.R1 (kit) 0.45, short at bpf2.R1 (assembly) 0.05
  step 1: EIG top 3: gain_out@1500Hz/max 1.44, gain_out@2500Hz/max 1.38, gain_out@1500Hz/min 1.37
          bids: selectivity, robustness, headroom, kit, assembly -> gain_out@1500Hz/max
          probe gain_out@1500Hz/max (1.44 bits): vpp 3.009 V, dc 1.648 V -> no modelled fault (h0) 0.67
  step 2: EIG top 3: det_out@2500Hz/max 0.88, det_out@1500Hz/max 0.88, det_out@1500Hz/min 0.88
          bids: selectivity, robustness, headroom, kit, assembly -> bpf2_out@1500Hz/min
          probe bpf2_out@1500Hz/min (0.87 bits): vpp 3.114 V, dc 1.635 V -> short at bpf2.R1 (assembly) 0.94
  Diagnosed: short at bpf2.R1 (assembly), posterior 0.94 (matches the injected F14: short at bpf2.R1)
```

After probe 1, `h0` leads at 0.67 because the clipped 3.0 V reading lies far from every sharp prediction. In
step 2 the council's bid for `bpf2_out` (0.87 bits) wins a near-tie (within 5 %) against the `det_out`
probes (0.88). **Caveat:** the second probe depends on the seed. With seeds 1, 2 and 3 (`--seed`), F14 is
diagnosed after one probe (`gain_out@2000Hz/min`, about 1.54 bits, posterior 0.99). The CLI always uses seed 0,
so the replay demo always shows the two-probe run. A live board may take one probe or two.

## SPEC 24.4: F01 via the CLI

`CC_LLM_BACKEND=test python -m app.cli replay --scenario beacon-demo-01 --fault F01` ends **resolved**. It
reaches the diagnosis F01 (value_wrong at bpf3.R2, posterior 1.00) after **1 probe** plus the SPEC 12.5
physical check, within the limit of 5. The decided `2xMFB-Q7` has no `bpf3`, so the CLI prints "F01 does not
fit the decided 2xMFB-Q7 (bpf3.R2: this design has no stage 'bpf3'); debugging the 3xMFB-Q5 seed instead".
The acceptance mismatches are `bpf3_out` (0.016 V against 0.584 +- 0.471) and `gain_out` (0.056 V against
2.092 +- 1.724). The printed phase 2 (the CLI shortens the long escalation lines):

```
Phase 2 - debug
  Hypotheses (4 + h0), prior: value_wrong at bpf3.R2 (selectivity) 0.69, wrong_cap_decade at bpf3.C2 (selectivity) 0.13, supply_sag at supply (headroom) 0.03, short at bpf3.C1 (assembly) 0.08
  Beliefs before the first probe: value_wrong at bpf3.R2 (selectivity) 0.69, wrong_cap_decade at bpf3.C2 (selectivity) 0.13, short at bpf3.C1 (assembly) 0.08
  step 1: EIG top 3: gain_out@2000Hz/min 0.62, gain_out@2500Hz/max 0.56, bpf3_out@2000Hz/min 0.53
          bids: selectivity, robustness, headroom, kit, assembly -> gain_out@2000Hz/min
          probe gain_out@2000Hz/min (0.62 bits): vpp 0.018 V, dc 1.646 V -> value_wrong at bpf3.R2 (selectivity) 0.82
  Escalated (unidentifiable): The remaining probes cannot separate the leading hypotheses. You can do the physical check and tell the council what ... Physical check: lift one leg of R_bpf3_R2 and measure it out of circuit (expected 820 ohm); or lift one leg of C_bpf3_C2 and measure ....
  Human (policy): continue - replay policy: unidentifiable -> physical_check: value_wrong at bpf3.R2 confirmed (lift one leg o...
  Diagnosed: value_wrong at bpf3.R2 (selectivity), posterior 1.00 (matches the injected F01: value_wrong at bpf3.R2)

Fix - proposals: selectivity: component_change R_bpf3_R2 -> 820; robustness: component_change R_bpf3_R2 -> 820; headroom: component_change R_bpf3_R2 -> 820; kit: component_change R_bpf3_R2 -> 820; assembly: component_change R_bpf3_R2 -> 820
  Chosen: selectivity's fix by rule dominant: Replace R_bpf3_R2 (bpf3.R2) with the 820 ohm part the build sheet lists.
  Predicted resolution: selectivity passes, robustness passes, headroom passes, kit passes, assembly passes
  Applied: selectivity's fix chosen by rule dominant; applied by the user
  Resolved: verified - Resolved: selectivity's fix brought every acceptance probe back within its band

Status: resolved. 1351 events: 65 LLM calls (0 tokens, $0.0000), 130 tool calls, 952 simulations, 0 errors; wall time 2.7 s
```

The council's twin for F01 is "BPF3 C2 a decade low" (selectivity). It detunes BPF3 as much as R2 a decade
low does, and every reading away from f0 is below the noise floor, so after one probe the best remaining probe
is under 0.05 bits. The replay technician does the check the card names for the injected
fault's part ("lift one leg of R_bpf3_R2 and measure it out of circuit, expected 820 ohm"; the faulty part is
82 ohm) and reports that hypothesis confirmed. The run then moves on to the fix, which verifies.
