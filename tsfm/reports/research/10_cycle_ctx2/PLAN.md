# Cycle 10 — from ctx2 long: measurement, inference context, two training changes (pre-registered)

Written on 2026-12-09, before any step 2 or step 3 result. Reference: `r09_ctx2` long, GIFT test
seed 0 0.7701 / WQL 0.5368, seed 1 0.7745 / 0.5392 (context 2048, full horizon, symmetric
averaging). Synthetic-only training, architecture unchanged (preset `tsfm`, 4,247,904 params).

## Selection data

GIFT-Eval **dev** split (`--split dev`: up to 5 windows per series just before the test region;
96 configs, Seasonal Naive of the same windows as denominator) is the validation set for every
choice below: inference context rule, pilot variants, checkpoints (always `last.pt`). The GIFT
test split was already consulted during development (research 08/09): it is reported, never used to
choose, and only for the planned comparisons (reference contexts, control, confirmed variant).

## Step 1 — evaluator (no training)

`scripts/validate_gluonts.py`, official `gift_eval.data.Dataset` + GluonTS 0.15.1
`evaluate_forecasts` (MASE, MeanWeightedSumQuantileLoss 0.1..0.9, axis=None, mask_invalid_label):
controlled cases, the 97 configs' windows (instances, ids, cuts, values) with a deterministic
probabilistic forecast, then the saved forecasts of ctx2 s0 (test, context 2048). Any mismatch is
fixed before step 3 and the reference recomputed.

## Step 2 — inference context (no training)

ctx2 long s0 and s1 with `--max-context` 2048 / 4096 / 8192, everything else identical; the MASE
denominator always uses the full history (`gift_eval.score`). History lengths per config:
`context_stats_{test,dev}.csv` (test: 68 / 60 / 50 of 97 configs have windows longer than
2048 / 4096 / 8192). 2048 scores exist (research 09) and are re-run for s0 test only (saved
forecasts, time / memory at equal conditions).

**Rule (global, one per experiment):** c* = the cap with the lowest dev rel. MASE seed mean among
{2048, 4096, 8192}, if it beats 2048 by ≥ 0.002 on the seed mean and on each seed; otherwise 2048.
c* is then used for every step 3 evaluation. Test scores of all three caps are reported.

## Step 3 — continuation campaign

Procedure for every run (control and variants): `--init-from runs/r09/r09_ctx2_s{seed}_long/last.pt`,
1,000,000 episodes, batch 64 (15,625 updates), lr 3e-4, warmup 200, cosine to 3e-5, new
optimizer, data seed of the config, same training seed as the checkpoint. Budget per run fixed
here: 15,625 updates; points observed / supervised and GPU time are logged and reported (they
differ between arms when the context distribution changes).

| arm | config / flag | single change vs control |
|---|---|---|
| **T** (control) | `train_r09_ctx2_long.yaml` | none: more training with the current recipe |
| **C** (objective) | same + `--loss-space affine` | pinball on sinh(model-space quantiles) vs (y − loc)/scale, i.e. before asinh |
| **A** (sampling) | `train_c10_longctx.yaml` | post-training contexts 2049-8192 from 30 % to 60 % of episodes |
| **B** (distribution) | `train_c10_cal25.yaml` | calendar_seasonal 10 % → 25 %, CauKer 50 % → 35 % |

**Choice of the two variants (fixed now):**
- **C always.** The probabilistic gap to the target is larger than the point gap (ctx2 s0 vs
  Timestral-5M: WQL ratio 1.121 vs MASE ratio 1.092). Hypothesis: the asinh space compresses large
  deviations that GIFT's linear metrics count fully. Supported if dev MASE and WQL both improve
  over T.
- **A if step 2 selects c* > 2048** (longer context helps at inference, so more long-context
  training should help more); **otherwise B**. B's hypothesis: the gap is largest on 5T / 10T / H
  (nested daily / weekly cycles), and only about 1.2 % of episodes are calendar 5T series.
  Supported if dev improves overall, with gains concentrated on sub-hourly and hourly configs.

**Pilot (seed 0):** T0 and the two variants, scored on dev at c*. A variant is *promising* if dev
rel. MASE ≤ T0 − 0.003 and dev rel. WQL ≤ T0's.
**Confirmation (seed 1):** the best promising variant and T1. **Retained** if its seed-1 dev rel.
MASE is ≤ T1 − 0.003 too and its test seed mean (MASE) is below the control's test seed mean. If no
variant is promising, no seed-1 run is made and the cycle reports the negative result.
Test is run for T0, T1 and the confirmed variant (both seeds) only.

Compute ceiling for the cycle: the remainder of the authorized budget (≈ 4 L40S-h), one
preemptible VM.
