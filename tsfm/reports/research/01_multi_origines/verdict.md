# 01 — Multi-origin supervision: verdict

**Decision: reject** (pilot gate failed with R >= 1.00, rule fixed in manifest.json before the results).

## Hypothesis

Supervising forecasts from 2 past origins per series (blocks at offsets 1, 4 and 16 patches, weight 0.10, truly truncated and re-normalized prefixes) improves the extraction of local dynamics at a constant data budget.

## Result (seed 0, holdout_v2, 11,000 series, ctx <= 2048, full-horizon, best.pt)

| statistic (mo10 / n3ctrl) | geomean ratio | 95 % CI |
|---|---|---|
| R, median MASE (selection) | **1.0030** | [0.9884, 1.0121] |
| T, targeted {ar, short_horizon} | 0.9870 | [0.9666, 1.0072] |
| mean MASE | 0.9832 | [0.9698, 1.0027] |
| median SQL | 1.0042 | [0.9909, 1.0118] |

Per suite (median MASE ratio):
- gains: short_context 0.949, short_horizon 0.982, ar 0.992, intermittent 0.996;
- losses: regime_shift **1.037** (above the 1.02 regression flag), long_horizon 1.017, random_walk 1.016, long_context 1.015, external 1.014.

Pilot gate: R <= 0.99, or T <= 0.97 with R <= 1.00. Neither held, so seed 1 was not trained. The expected signal was a joint gain on AR and short horizon with long_horizon <= 1.02. That gain is small and its interval includes 1; long_horizon held (1.017).

The mean-MASE ratio (0.983) suggests the auxiliary trims some large errors without moving typical errors. This was not the pre-registered statistic and its CI includes 1. Alone, it does not justify a second seed.

Auxiliary loss at the end: multi_origin 0.206 vs main pinball 0.203. It is learned, but the gain does not transfer to the main forecast.

## Uncertainty and controls

- The retrained control reproduces the 2026-11-26 N3: n3orig / n3ctrl R = 1.0016 [0.9889, 1.0118]. Run-to-run noise at a fixed seed and stream is therefore about ±1 %, the same size as the effect measured here.
- All checks pass (checks.json).

## Cost

- Measured from episodes_per_s (median of metrics.jsonl): control 2,346 ep/s, i.e. 0.47 L40S-h for 4M episodes; mo10 1,516 ep/s, i.e. 0.73 L40S-h.
- The auxiliary therefore costs **+55 % compute**, because each series re-encodes 2 truncated prefixes.
- Wall time was longer because of 6 spot preemptions, all resumed from last.pt (see ../vm_logs/res-c-queue.log).

## Levels (reported separately)

- Synthetic gain: **no**.
- Improvement over tsfm's GIFT score (N3-long 0.790): not evaluated (not a finalist).
- Timestral-5M (0.704905349): not evaluated.

## Checkpoints (recoverable, local `tsfm/runs/approach1/`)

| arm | file | SHA-256 |
|---|---|---|
| n3ctrl s0 | jepa_e0_n3_ctrl/best.pt | 69f336b4e9e2e6d7f5ba91700e7b775e7834d2fadb083ee98a73768b2dc7977a |
| mo10 s0 | jepa_e0_n3_mo10/best.pt | d121ba100b8e90d6e6fd97a7d836a04cb8e0092feafc6ade39af9922320dcca8 |

last.pt hashes are in weights.sha256. Commit: 71e2fd2.

## Next experiment

The two-resolution encoder (protocol experiment 2). Decision 02 also rejects depth alone. The level-persistence prior (experiment 3) follows.
