# 00 — Recovery of the architecture runs: verdict

The 2026-11-27 results are lost. The user judged that arch a/b "brought nothing". Of the retrained decision runs, only causal seed 0 completed. The first-experiment decision (multi-origin) is in decision.md. This file adds the measured causal result.

## Causal encoder, seed 0 (best.pt, step 62,500)

Compared against N3 seed 0 (2026-11-26). holdout_v2, 11,000 series, ctx <= 2048, full-horizon.

| statistic (causal / n3) | geomean ratio | 95 % CI |
|---|---|---|
| R, median MASE | **1.0292** | [1.0189, 1.0418] |
| mean MASE | 1.0497 | [1.0314, 1.0783] |
| median SQL | 1.0187 | [1.0111, 1.0342] |

- Worse on 11 of 12 suites: long_context 1.060, long_horizon 1.054, seasonal 1.051, external 1.050.
- The only exception is intermittent at 0.997.
- The 10–90 % coverage also drops, for example random_walk 75.2 % vs 79.2 %.

**Decision: reject the causal encoder.** R_causal >= 1.02 holds on seed 0. Seed 1 is incomplete (step 7300), so the rule's "both seeds" condition is not formally met. A 2.9 % loss with a CI excluding 1, consistent across suites, makes a second seed poor value. This matches the choice already made: the multi-origin auxiliary used truncated prefixes on the bidirectional N3.

dense10, p8 and p32 were not run to completion (one VM at a time). The two-resolution encoder will be tested directly as experiment 2.

## Checkpoint

runs/approach1/jepa_e0_n3_causal/best.pt — SHA-256 9a9dff9323e836e331dcd5c9a775028ca6e05b833d856409bd4b02f6226e5be5 (last.pt 84542685324800c308890a63a8f42280bc23748a5c96f90063c5522657a3269b).

The control N3 s0 is runs/approach1/jepa_e0_n3/best.pt (series/n3_s0.json).
