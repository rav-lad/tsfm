# 03 — Two-resolution encoder (native last 512 steps, 4x coarser before): verdict

**Decision: reject** (rule fixed in manifest.json before the results: reject if the pilot gate fails with R >= 1.00).

## Result (seed 0, best.pt, holdout_v2, context <= 2048)

| measure (tr512 / n3ctrl) | geomean ratio | 95 % CI |
|---|---|---|
| R, median MASE (12 suites, 11,000 series) | **1.0292** | [1.0157, 1.0400] |
| mean MASE | 1.0464 | [1.0315, 1.0584] |
| median SQL | 1.0248 | [1.0140, 1.0373] |
| T, targeted suites (long_context, multi_seasonal) | 1.0635 | — |

- The interval lies entirely above 1, and the run-to-run noise measured in experiment 01 is about ±1 %. The model is worse, not just noisy.
- The targeted suites regress the most: long_context 1.081, multi_seasonal 1.047, long_horizon 1.070, seasonal 1.038. Averaging the older past over blocks of 4 steps loses the cycle detail the hypothesis was meant to preserve.
- Only ar (0.995) and short_context (0.991) improve, and they barely use coarse tokens.
- Guard: short_context 0.991 and random_walk 1.017, both within the 1.02 limit. It is not the cause of the failure.
- The pilot gate (R <= 0.99, or T <= 0.97 with R <= 1.00) fails. Seed 1, long post-training and GIFT-Eval are not run.

## Run

Preempted once at about 14:47 UTC. It resumed from last.pt at step 25,000 and finished at step 62,500 (pipeline done 15:04 UTC).

## Cost

About 0.35 L40S-h for the pilot. Median 2,842 ep/s versus 2,346 for the control, so it trains 21 % faster: 56 tokens instead of 128 at a 2048 history. GPU memory 1,479 MiB.

## Levels

- Synthetic gain: no.
- GIFT and Timestral: not evaluated.

## Checkpoints (local `tsfm/runs/`)

| arm | file | SHA-256 |
|---|---|---|
| tr512 s0 | approach1/jepa_e0_n3_tr512/best.pt | 1ceb532426da9cbc37cd8af96ea57060695da3c96f7daad1b8765e9a34914116 |
| tr512 s0 | approach1/jepa_e0_n3_tr512/last.pt | d2d57ca476b4b4955fd2ea84ea022baccfd731e187dd5de6bc7ceeeb6ccf57ee |
| n3ctrl s0 | approach1/jepa_e0_n3_ctrl/best.pt | 69f336b4e9e2e6d7f5ba91700e7b775e7834d2fadb083ee98a73768b2dc7977a |

## Next experiment

The level-persistence prior (protocol experiment 3).
