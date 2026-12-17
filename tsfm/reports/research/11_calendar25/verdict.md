# Cycle 11 — verdict: arm B (calendar_seasonal 25 %) retained

Plan: PLAN.md (commit 7857d33, written before any training). Numbers: results.md / results.json
(`scripts/summarize_cycle11.py`). Decisions in order: DECISIONS.md.

## Hypothesis and change

The gap to the target is largest on intraday data with nested cycles (test, cycle-10 controls vs
Timestral-5M: 5T 1.19, 10T 1.15-1.21, all 1.09), and the only generator producing nested
intraday cycles (`calendar_seasonal`) was 10 % of post-training episodes. Single change:
`generator_mix.calendar_seasonal` 0.10 → 0.25, `generator_mix.cauker` 0.50 → 0.35
(`configs/train_c10_cal25.yaml`; resolved config differs from the control in these two keys and
the stage label only).

The priority hypothesis of the request (pinball before asinh) was not re-run: it is cycle-10 arm C,
whose implementation was audited on synthetic batches (`check_loss_space.log`: formula, decode,
masks, finite gradients below the clip, no clamp hit, nothing dropped) and which failed its pilot
(dev 0.7667 vs 0.7639, paired 1.0037 [1.0013, 1.0064]).

## Commands and budget

```
RUNS=runs/c11 OUT=reports/research/11_calendar25/gift bash scripts/cycle11.sh
# = for s in 0 1 (s = 1 only if the pilot passes):
#   bash scripts/run_cycle10.sh cont c11_B_s$s configs/train_c10_cal25.yaml $s runs/r09/r09_ctx2_s${s}_long/last.pt
#   bash scripts/run_cycle10.sh eval runs/c11/c11_B_s$s/last.pt c11_B_s$s dev 4096
#   python scripts/gate_cycle11.py pilot|confirm
# test of both seeds only after confirmation, then gate_cycle11.py retain
```

Each run: 1,000,000 episodes, 15,625 updates, batch 64, lr 3e-4, warmup 200, cosine to 3e-5, new
optimizer, init = ctx2 long of the same seed, `last.pt`; evaluation `--max-context 4096
--full-horizon --batch-size 256`. Controls T0 / T1 (cycle 10) have the same settings and code.
One preemptible L40S VM (`tsfm-c11-a`), created ~23:35 UTC, queue 23:44-00:14 UTC, deleted 00:19
UTC after sha256-verified pull: **~0.75 L40S-h** (no preemption). Cycle 10 + 11 together: ~3 of the
~4 L40S-h authorized.

## Results (rel. = geometric mean over configs vs Seasonal Naive)

| | dev MASE | dev WQL | test MASE | test WQL | test short / medium / long |
|---|---:|---:|---:|---:|---|
| B0 | **0.7564** | 0.6019 | **0.7660** | 0.5352 | 0.738 / 0.788 / 0.821 |
| T0 | 0.7639 | 0.6082 | 0.7702 | 0.5383 | 0.737 / 0.801 / 0.832 |
| B1 | **0.7567** | 0.6042 | **0.7683** | 0.5381 | 0.736 / 0.802 / 0.825 |
| T1 | 0.7620 | 0.6077 | 0.7731 | 0.5407 | 0.739 / 0.811 / 0.831 |
| B mean | 0.7566 | 0.6031 | **0.7671** | 0.5367 | |
| T mean | 0.7630 | 0.6080 | 0.7717 | 0.5395 | |

Paired B / T (same configs and windows, 95 % bootstrap over configs): dev 0.9901 [0.9808, 0.9975]
and 0.9930 [0.9896, 0.9963]; test 0.9945 [0.9874, 1.0021] and 0.9937 [0.9895, 0.9985]; configs won
on test 71/97 and 68/97. WQL moves with MASE (test paired 0.994 / 0.995).

Gates: pilot pass, confirmation pass, retention pass (test seed mean 0.7671 < 0.7717).

**By horizon:** the gain is on medium and long (test 0.984-0.989 / 0.987-0.993); short is flat
(1.001 / 0.996).

**By family:** largest and most consistent gains on 10S (bizitobs application / service: dev
0.878 / 0.961, test 0.915 / 0.964) and Web/CloudOps (test 0.971 / 0.983). 5T, 10T, 15T, H move
by ≤ 1 % (5T test 0.991 / 0.991). Regressions: `m4_hourly/H/short` on every seed and split
(1.015-1.060), `us_births/M/short` on test (1.22 / 1.16), Healthcare on test (1.039 / 1.019) and
monthly configs on test (M 1.039 / 1.029, 5 configs).

**Stability and cost:** 15,625 / 15,625 steps for both seeds, 0 skipped (non-finite) steps, max
gradient norm 0.178 (clip 1.0), no resume, no stall; 1,880 ep/s (8.8 min of training per run, same
throughput as T). Training losses are not comparable between arms (different mixes).

## What this allows to conclude

- At this post-training budget (1M episodes from ctx2 long), raising the calendar share from 10 %
  to 25 % at the expense of CauKer improves GIFT dev and test MASE and WQL on both seeds by
  ~0.005 rel. MASE (~0.6 %). By the pre-registered rules B is retained and becomes the reference
  (best test seed 0.7660, mean 0.7671; previous reference ctx2 at the same context 0.7703 / 0.7744).
- The effect is small. Two seeds replicate it with the same sign and similar size, but cycle 10
  showed a seed-0 gain of the same size (A, −0.0079) vanishing on seed 1; the seed-1 replication
  here is what distinguishes B. The test CIs of seed 0 cross 1.
- The **mechanism is only partly supported**: the gain is concentrated on intraday data and on
  medium/long horizons, as expected from nested-cycle priors, but mostly on 10S (6 configs, 2
  datasets), not on 5T / 10T where the gap to Timestral is largest. More calendar data does not
  close the 5T / 10T gap at this budget. Whether the gain comes from more calendar episodes or from
  less CauKer cannot be separated by this design (the two weights moved together).
- Nothing is learned about the loss space beyond cycle 10 (C failed its pilot, implementation
  verified). Calibration was not touched (10-90 coverage stays a diagnostic).
- Distance to the target remains large: test 0.767 vs 0.705 MASE, 0.537 vs 0.479 WQL.

## Not done / open

- The GluonTS cross-check on saved model forecasts (cycle 10 step 1, third part) is still empty;
  B's test forecasts are saved in `runs/c11/preds/` and could be used for it.
- Separating "more calendar" from "less CauKer" would need one more arm (e.g. calendar 25 % taken
  proportionally from all other generators).
