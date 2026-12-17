# Cycle 18: one seasonal weight per window from the two past blocks (C18)

Rule and criteria fixed in PLAN.md before scoring. Run on Nebius VM `tsfm-c18` (one preemptible L40S) on 2026-12-13, at the user's request ("run sur la vm"), which replaced the brief's CPU-only rule. Queue 20:55-21:01 UTC, finished normally. VM left STOPPED, not deleted (user request). GIFT test not run. No training. No coefficient from dev targets saved.

## Checks (seed 0)
- `cycle18.py` and `cycle17.py` self-tests pass.
- C16 = `forecast(q, s_now, 0.25*active)` equals the probe's seasonal output on every batch (max diff 0). C16 per config equals the cycle-16 probe CSV (rel 0.0). B on GPU vs CPU reference CSV: 1.18e-6.
- Rejected rows: q18 == q_b exactly. Left padding stripped only, leading NaNs kept.
- Invariance (m4_hourly): every current dev label replaced by noise gives the same alpha, lag and template.
- Bounds: col 0 == C16 for both (0.0). Per window, patch bound <= window bound (max excess 3.7e-16) <= C16 and <= C18 (0 excess). The repo reduction 1/se per window / count reproduces `score()` on every config.

## Scores, seed 0 (rel. MASE / WQL, clean dev, 96 configs, 247,343 instances)

| | B | C16 | C18 | window oracle | patch oracle |
|---|---:|---:|---:|---:|---:|
| MASE | 0.770272 | 0.757485 | **0.755612** | 0.716918 | 0.689001 |
| MASE without 10S (90 configs) | 0.756496 | 0.747272 | 0.750255 | 0.712003 | 0.687555 |
| WQL | 0.610899 | 0.605950 | **0.615789** | n/a | n/a |

Gate (threshold 0.754485):
- **MASE fails:** -0.00187 vs C16, the bar is -0.003.
- **WQL fails:** +0.0098, worse than B too.
- **Without 10S fails:** +0.0030, worse than C16.

**Fails, so C16 is kept.** Seed 1 was not run.

Configs vs C16: 38 better, 53 worse, 5 equal.

| configs | n | B | C16 | C18 | C18 better / worse |
|---|---:|---:|---:|---:|---:|
| C16 regressed vs B | 29 | 0.77887 | 0.78863 | 0.80889 | 1 / 28 |
| C16 improved vs B | 63 | 0.79189 | 0.76754 | 0.75577 | 37 / 25 |

Lead buckets, **raw MASE units**: each config contributes sum over its steps in the bucket of |e|/se / count, and these raw differences are summed over the 96 configs (positive = worse). The total +1.034 is the sum of the 96 raw per-config MASE differences: +0.874 of it comes from covid_deaths/D/short alone (MASE 38.9). It is NOT a contribution to the log score. The log score improves: sum of the 96 log(C18/C16) = -0.23770, geometric ratio 0.997527. The per-config x bucket parts were not saved, so cycle19.log_attribution cannot be applied to C18 (correction made in cycle 19, 2026-12-13).

| lead | C18 - C16 | C16 - B |
|---|---:|---:|
| 0-15 | +0.845 | -0.168 |
| 16-95 | +0.632 | -0.121 |
| 96-383 | -0.205 | -0.429 |
| 384+ | -0.238 | -0.368 |

Active windows by weight (83,694 active; repo-weighted sum of absolute-error changes, raw per-config MASE units summed over configs, not log contributions):

| alpha | windows | sum delta |
|---|---:|---:|
| > 0.25 | 66,431 (79.4 %) | +1.0496 |
| < 0.25 | 2,032 (2.4 %) | -0.0152 |
| = 0.25 | 15,231 (18.2 %) | 0 |

Weight quantiles on active windows: q05 0.25, q25 0.285, q50 0.559, q75 1.0, q95 1.0.

Where the change concentrates (share of the log geo mean, C18 vs C16):
- **Gains:** almost all from bizitobs at 10S/5T. bizitobs_application -0.0039, bizitobs_service -0.0023; best config bizitobs_application/10S/medium -14.5 %.
- **Regressions:** spread over jena_weather (+0.0017; D/short +12.0 %, 10T/short +9.5 %), solar (+0.0012), ett2 (+0.0012), kdd_cup_2018 (+0.0010), then ett1, electricity, m4.

## Reading
- **The window oracle has margin.** A single hindsight weight per window would reach 0.7169, 0.038 below the threshold. Margin is not the reason for the failure.
- **The past-block coefficient fails to predict the future block.**
  - The two past blocks push the weight up in 79 % of active windows (median 0.56). That pays off only on far leads and on 10S bizitobs. It hurts the first 96 steps and the configs where C16 already hurt (28/29 worse).
  - Caveat (cycle 19 audit): the lead-bucket statement above rests on raw MASE sums, which high-MASE configs such as covid_deaths dominate. It is not established on the log score.
  - The larger shift of all nine quantiles degrades WQL, beyond B's own WQL.
  - The improvement on the two past blocks follows from the construction and is not evidence of transfer.

## Cost
- **VM time:** created 20:52:32, queue done 21:01:51, plus a restart of about 2 min to pull. That is ~0.19 L40S-h, or ~5.68 L40S-h cumulative (old ceiling 4.979). The stopped VM keeps its 100 GiB disk, which bills a little.
- **CPU:** dev rebuild 203 s CPU (446,514 rows in the selector callback, already computed by C16, no new B call), peak RSS 2.70 GiB. Evaluation 36 s CPU, peak RSS 2.22 GiB. Smoke test on m4_hourly about 3 s.
