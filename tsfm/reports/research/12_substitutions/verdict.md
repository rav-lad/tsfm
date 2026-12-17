# Cycle 12 — verdict: no variant passes the pilot; **B is kept** as the reference

Plan: PLAN.md (commit 671961b, written before any cycle-12 result). Numbers: results.md /
results.json (`scripts/summarize_cycle12.py`). Decisions in order: DECISIONS.md. Budget:
budget_ledger.md.

## What was run

`scripts/cycle12.sh` on one preemptible L40S VM (`tsfm-c12-a`, 14:16:58-14:45:22 UTC, no
preemption): D0 (`configs/train_c12_D.yaml`: calendar 25 / CauKer 50 / others 25) and E0
(`configs/train_c12_E.yaml`: calendar 10 / CauKer 35 / others 55), each 1,000,000 episodes /
15,625 updates from `runs/r09/r09_ctx2_s0_long/last.pt` (sha256 identical to the init of T0 and
B0, checked on the VM), new optimizer, lr 3e-4, warmup 200, cosine to 0.1; dev evaluation at max
context 4096, `--full-horizon`. Both runs: 15,625 / 15,625 steps, 0 skipped steps, max grad norm
≤ 0.176, ~1,870 ep/s (same as T and B). Realized family shares match the configuration within
0.0005 (`mix_check.log`). Cost **28.4 min = 0.473 L40S-h**; cumulative cycles 10-12 **3.648 of
4 L40S-h** (the authorized overrun was not needed).

## Results (seed 0, dev, 96 configs; rel. = geometric mean of score / Seasonal Naive)

| arm | mix (calendar / CauKer / others) | dev MASE | dev WQL | short | medium | long |
|---|---|---:|---:|---:|---:|---:|
| T0 | 10 / 50 / 40 | 0.7639 | 0.6082 | 0.724 | 0.809 | 0.829 |
| **B0** | 25 / 35 / 40 | **0.7564** | **0.6019** | 0.722 | 0.793 | 0.812 |
| D0 | 25 / 50 / 25 | 0.7564 | 0.6020 | 0.719 | 0.800 | 0.814 |
| E0 | 10 / 35 / 55 | 0.7621 | 0.6066 | 0.722 | 0.803 | 0.830 |

Seed 1 (dev, existing): T1 0.7620 / 0.6077, B1 0.7567 / 0.6042. Test (existing, B retained in
cycle 11): B 0.7660 / 0.7683 (mean 0.7671), T 0.7702 / 0.7731. No cycle-12 test run (no variant
was confirmed; the test was not used).

**Gate (mechanical, `runs/c12/gate.log`):** D0 0.7564 / 0.6020 and E0 0.7621 / 0.6066 vs the
rule MASE ≤ 0.7534 and WQL ≤ 0.6019 → neither promising → **B kept, no seed-1 run, cycle ended.**

## 1. Improvement over B: none

D0 ties B0 (paired 1.0001 [0.9961, 1.0042], 45/96 configs won, WQL 1.0002). E0 is worse
(1.0075 [1.0006, 1.0162], 39/96, WQL 1.0079). The reference remains B (`runs/c11/c11_B_s{0,1}/last.pt`,
context 4096, test 0.7660 / 0.7683).

## 2. What the substitutions say (seed 0, dev — exploratory, not replicated on seed 1)

| pair | substitution | paired MASE ratio [95 % CI] | won |
|---|---|---|---:|
| D/T | others → calendar, CauKer 50 fixed | 0.9902 [0.9821, 0.9971] | 58/96 |
| B/E | others → calendar, CauKer 35 fixed | 0.9925 [0.9840, 0.9994] | 57/96 |
| B/T | CauKer → calendar, others 40 fixed (cycle 11) | 0.9901 [0.9808, 0.9975] | 62/96 |
| E/T | CauKer → others, calendar 10 fixed | 0.9976 [0.9924, 1.0024] | 51/96 |
| B/D | CauKer → others, calendar 25 fixed | 0.9999 [0.9959, 1.0039] | 51/96 |

2 × 2 interaction exp(mean log(B·T / (D·E))) = 1.0023 (close to additive).

Reading: the three substitutions that **raise calendar from 10 % to 25 %** give the same ~1 %
dev gain whatever share is reduced (CauKer or the other generators: 0.990, 0.9925, 0.990). The two
substitutions that **swap CauKer for the other generators at fixed calendar** do nothing (0.998,
1.000). At this budget and from this checkpoint, the cycle-11 gain is attributable to more
calendar episodes, not to less CauKer — this answers the question left open in cycle 11's verdict,
as an exploratory seed-0 result. These are substitution effects inside this simplex; they do not
measure an absolute effect of calendar independent of the rest of the mix.

## 3. Seeds

Only seed 0 was run for D and E (pre-registered: seed 1 only for a variant passing the pilot).
For B vs T the two seeds agree on sign and size (dev 0.990 / 0.993). B's seed-1 gain on bizitobs
is smaller than seed 0's (dev 10S per-config B/T 0.95-0.97 vs 0.79-1.03), which is a reminder that
per-family seed-0 effects of D and E are noisy.

## 4. Horizons and families (dev, seed 0)

- **Horizon:** the calendar-raising substitutions help medium and long (D/T 0.989 / 0.981) more
  than short (0.994), as B/T did. D vs B: short slightly better (0.996), medium / long slightly
  worse (1.008 / 1.003). E vs B: long 1.022, medium 1.013.
- **Concentration on bizitobs (10S) / Web-CloudOps:** yes, again. D/T: 10S 0.886, Web/CloudOps
  0.966; every other frequency within ±0.6 % except one yearly config. E/T (no calendar change):
  10S 0.972, Web/CloudOps 0.992. E/B: 10S 1.108, Web/CloudOps 1.031 — most of E's deficit against
  B is on bizitobs. 5T / 10T move by < 1 % in every pair (D/T 0.994 / 1.005).
- **B's test regressions, looked for on dev:** `m4_hourly/H/short` is visible on dev (B/T 1.050 /
  1.025) and smaller with D (D/T 1.009), not with E (1.049). `us_births/M/short` is not visible on
  dev (B/T 0.992 / 0.951; D/T 1.010). Healthcare (5 configs) and monthly configs are flat or mixed
  on dev (B/T Healthcare 1.012 / 0.980, M 1.002 / 0.989; D/T 1.001 / 1.004), so B's test
  regressions on these small groups are not reproduced on dev.

## Decision

**Keep B.** No promotion. The substitution comparisons are exploratory (one seed). No recipe per
dataset was selected, no calibration was tuned, the test split was not used in this cycle.

## GluonTS cross-check

Partial: 8 of 97 test configs (the largest ones) × 4 forecast sets (B0, B1, T0, T1) re-scored by
GluonTS on the official windows: max rel. diff MASE 5.5e-9, WQL 4.1e-8; point = 0.5 quantile;
official Seasonal-Naive MASE denominator = GluonTS `SeasonalNaivePredictor` on all 8. The full
97-config pass and its aggregate were stopped twice by the local host's memory-pressure guard and
were not completed; the user chose to launch without waiting. No divergence was seen; the
97-config aggregate check remains to be finished (it does not affect this cycle's decision, which
rests on dev scores computed by the same code for all arms).

## Open

- If the calendar share is pursued: a run with calendar 40 % (taken proportionally from the other
  shares) would test whether the gain continues — new compute (≈ 29 min ≈ 0.48 L40S-h for a pilot + seed 1
  at the measured costs), beyond the current authorization (21 min left).
- Finish the 97-config GluonTS pass (CPU, ~1-2 h, needs enough free memory on the host).
