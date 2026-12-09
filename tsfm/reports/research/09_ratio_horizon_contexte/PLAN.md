# Experiment 09: horizon / context ratio (roadmap §8.2), pre-registered

Written on 2026-12-09, before any run. Branch `research/synthetic-generators`.

## Why

- Context length and horizon are drawn independently. With the E4 prior (50 % baseline + 50 %
  CauKer), **15.5 % of training episodes have a horizon longer than twice their context**: for
  example 1024 points to forecast from 32 points of history. GIFT-Eval never asks for that:
  medium and long tasks come with long histories.
- Gap analysis of E4 long vs Timestral-5M on GIFT test (geometric mean of MASE ratios, 2 seeds):
  the ratio is **uniform across terms** (short 1.103, medium 1.099, long 1.107). It is largest on
  5T (1.24) and 10T (1.16), driven by medium/long 5T tasks (bizitobs_l2c 1.95 / 1.48, loop_seattle
  1.35 / 1.32). The "long context + short horizon" story that first motivated this experiment is
  therefore **not supported**: the experiment tests instead whether removing near-impossible tasks
  (far more future than history) frees capacity for the realistic ones.
- Hypothesis: forbidding horizon > 2 x context improves GIFT, mostly on medium/long.

## Variants (one change each, on the E4 recipe)

| run | config | change | effect on the training distribution |
|---|---|---|---|
| `r09_ctx2` | `train_r09_ctx2.yaml` | `max_horizon_ratio: 2`, `ratio_mode: context` | horizon distribution unchanged; when H > 2L the context is redrawn above H/2 (mean context 795 -> 953, +14 % tokens) |
| `r09_cap2` | `train_r09_cap2.yaml` | `max_horizon_ratio: 2`, `ratio_mode: horizon` | contexts unchanged; the horizon is drawn below 2L (mean horizon 354 -> 266) |

`ctx2` is the primary variant: `cap2` also shifts horizons shorter, and short-horizon emphasis has
failed three times (1/h, 1/sqrt(h), H1). Both use the same cap in their long post-training config
(`*_long.yaml`, E4 long distribution; inside a per-batch context bucket too short for the horizon,
`ctx2` caps the horizon). In the long stage 9.7 % of E4 episodes have H > 2L.

## Protocol

Same as research 08 stage C (`scripts/run_research08.sh`, `FINAL=1`, `RUN_ROOT=runs/r09`):
4M episodes from scratch, `last.pt`, then 1M episodes of long post-training (lr 3e-4), seeds 0 and
1, tsfm preset 4.25M, batch 64. GIFT-Eval dev and test (`--max-context 2048 --full-horizon`) after
each stage. One preemptible L40S VM, runs in this order: ctx2 s0, ctx2 s1, cap2 s0, cap2 s1
(about 1.5 h each, ≈ 6 L40S-h). No new control: the reference is E4 from research 08, same code
path (the cap is off by default and leaves the random streams unchanged, tested).

Reference (E4, research 08): long **test 0.774 / 0.781 (mean 0.7775)**, long dev 0.774 / 0.776
(0.775); 4M dev 0.794 / 0.799, 4M test in `../08_synthetic_generators/results_test.md`.

## Decision rules (fixed now)

Per variant, on the seed means after long post-training:

- **retained** if test ≤ 0.770 **and** dev ≤ 0.770 (both at least about 0.007 below E4, the
  smallest gap seen beyond seed spread after post-training);
- **rejected** if test ≥ 0.7775 (no gain over E4);
- **neutral** otherwise.

If both variants are retained, the lower test mean wins. The 4M (pre-long) scores and the
breakdowns by term and frequency are reported, but they do not decide. If `ctx2` s0 is worse than
E4 long s0 by more than 0.010 on dev, the cap2 runs still go ahead (independent question).
