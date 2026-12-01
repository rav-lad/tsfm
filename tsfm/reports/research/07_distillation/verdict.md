# Experiment 07 — verdict

**Decision: gate 07a not passed. 07b (distillation) not run. Common-error diagnostic delivered.**

Protocol: `docs/experience-07.md` (commit a92d7b0). Thresholds frozen in `manifest.json` (commit 280c208)
before any computation. Code run: commit 280c208.

## What was tested

07a measures the practical ceiling of a two-teacher ensemble, without training: does the arithmetic mean of
the quantile forecasts of two independently trained N3-long networks beat each of them clearly enough to be
worth distilling into one N3?

- Teachers: `n3ctrl_long` seed 0 and seed 1 of experiment 06b (4,247,904 parameters each).
  - s0 `runs/approach1/jepa_e0_n3_ctrl_long/best.pt`, sha256 `d02d4b32…715c3b`
  - s1 `runs/approach1/jepa_e0_n3_ctrl_long_s1/best.pt`, sha256 `0d3b1281…256524`
- Ensemble: mean of the two teachers' 9 quantiles, level by level and point by point; its q0.5 is the point
  forecast. No selection of a teacher using the future.
- Two independent draws of the same 12 synthetic suites (11,000 series each):
  `holdout_v2` (the frozen 06b files) and `holdout_v2b` (new draw, `configs/holdout_v2b.yaml`, seeds in the
  `val_ood/v2b_*` namespace, built on the VM).

## How

1. `scripts/dump_quantiles.py`: each teacher, history ≤ 2048, full-horizon queries, symmetric averaging
   (x and −x, q_τ = (q_τ(x) − q_{1−τ}(−x)) / 2). All 9 quantiles saved per point, series and seed
   (`runs/07_distillation/preds/<draw>/teacher_s{0,1}.npz`, plus `targets.npz` with the targets, MASE scales
   and baseline forecasts). SHA-256 of the six files: `predictions.sha256`.
2. Checks (`checks.json`, all passed):
   - checkpoint SHA-256 equal to the manifest, for both teachers on both draws;
   - the single-pass scores of `dump_quantiles.py` reproduce the 06b per-series scores
     (`06b_hebdo/long/series/n3ctrl_s{0,1}.csv`): same 11,000 series, max relative difference 0.0;
   - the two draws differ in split and content for all 12 suites, same sizes.
3. `scripts/analyze_ensemble.py`, from the saved predictions only: per-suite median/mean MASE, median/mean
   SQL, [q0.1, q0.9] coverage (`synthetic.csv`); geometric mean over suites of median-MASE ratios, 95 %
   bootstrap CI over whole episodes (2,000 resamples, the same resample for every comparison)
   (`paired.json`); horizon buckets (`horizon.csv`); gate (`gate_07a.json`); diagnostic
   (`diagnostic.csv`, `diagnostic.json`).

## Results — gate 07a

Ratio ensemble / reference, geometric mean over the 12 suites of median MASE (95 % CI). < 1 = ensemble better.

| draw | vs teacher mean | vs teacher s0 | vs teacher s1 | s1 / s0 |
|---|---|---|---|---|
| holdout_v2  | 0.9906 [0.9858, 0.9955] | 0.9987 [0.9931, 1.0054] | 0.9828 [0.9759, 0.9890] | 1.0162 [1.0082, 1.0257] |
| holdout_v2b | 0.9916 [0.9852, 0.9966] | 1.0006 [0.9926, 1.0081] | 0.9827 [0.9745, 0.9895] | 1.0182 [1.0089, 1.0282] |

Same comparisons on other statistics:

| draw | comparison | mean MASE | median SQL |
|---|---|---|---|
| holdout_v2  | vs teacher mean | 0.9913 | 0.9919 |
| holdout_v2  | vs teacher s0   | 1.0046 | 1.0018 |
| holdout_v2  | vs teacher s1   | 0.9787 | 0.9824 |
| holdout_v2b | vs teacher mean | 0.9912 | 0.9917 |
| holdout_v2b | vs teacher s0   | 0.9978 | 1.0010 |
| holdout_v2b | vs teacher s1   | 0.9848 | 0.9827 |

Criteria (required on each draw):

| criterion | threshold | holdout_v2 | holdout_v2b |
|---|---|---|---|
| ensemble / teacher mean | ≤ 0.98 | 0.9906 — fail | 0.9916 — fail |
| ensemble / teacher s0 | < 1 | 0.9987 — pass | 1.0006 — fail |
| ensemble / teacher s1 | < 1 | 0.9828 — pass | 0.9827 — pass |
| random_walk vs teacher mean | ≤ 1.02 | 0.9979 — pass | 0.9936 — pass |
| short_context vs teacher mean | ≤ 1.02 | 0.9966 — pass | 0.9946 — pass |

The ensemble gain vs the teacher mean is about 0.9 % on both draws, below the 2 % threshold. Against the
better teacher (s0) it is within ±0.15 % with a CI containing 1 on both draws. Most of the gain vs the teacher
mean comes from s1 being 1.6–1.8 % worse than s0.

Per suite, ensemble / reference (median MASE):

| suite | vs mean v2 | vs mean v2b | vs s0 v2 | vs s0 v2b | vs s1 v2 | vs s1 v2b |
|---|---|---|---|---|---|---|
| ar | 0.9988 | 0.9979 | 0.9983 | 0.9986 | 0.9992 | 0.9971 |
| external | 0.9887 | 0.9934 | 1.0084 | 1.0147 | 0.9698 | 0.9730 |
| heavy_tailed | 0.9895 | 0.9970 | 0.9940 | 0.9958 | 0.9849 | 0.9983 |
| intermittent | 1.0003 | 0.9985 | 1.0039 | 1.0031 | 0.9967 | 0.9940 |
| long_context | 0.9807 | 0.9761 | 1.0011 | 0.9932 | 0.9611 | 0.9596 |
| long_horizon | 0.9873 | 0.9960 | 0.9874 | 0.9997 | 0.9872 | 0.9923 |
| multi_seasonal | 0.9933 | 0.9811 | 0.9979 | 0.9968 | 0.9888 | 0.9658 |
| random_walk | 0.9979 | 0.9936 | 0.9944 | 0.9981 | 1.0014 | 0.9891 |
| regime_shift | 0.9986 | 1.0079 | 0.9971 | 1.0073 | 1.0001 | 1.0086 |
| seasonal | 0.9744 | 0.9782 | 1.0009 | 1.0113 | 0.9494 | 0.9472 |
| short_context | 0.9966 | 0.9946 | 1.0087 | 1.0006 | 0.9847 | 0.9887 |
| short_horizon | 0.9818 | 0.9848 | 0.9923 | 0.9888 | 0.9715 | 0.9809 |

Vs the teacher mean, only seasonal is ≤ 0.98 on both draws (0.9744 / 0.9782); long_context is
0.9807 / 0.9761. The gate uses the aggregate, not single suites. Mean MASE, SQL and their CIs per suite: `paired.json`; levels per arm: `synthetic.csv`.

Horizon buckets, ensemble / teacher mean, geometric mean over suites with ≥ 30 series in the bucket:

| steps | holdout_v2 | holdout_v2b | suites |
|---|---|---|---|
| 1–16     | 0.9881 | 0.9938 | 12 |
| 17–64    | 0.9906 | 0.9924 | 11 |
| 65–192   | 0.9917 | 0.9890 | 11 |
| 193–720  | 0.9893 | 0.9734 | 3 |
| 721–1024 | 0.9645 | 0.9861 | 1 |

## Results — common-error diagnostic

Definitions (per series, then median over the suite): disagreement D = mean |m0 − m1| / 2 / scale
(m = teacher medians); common error = ensemble MASE; baselines = naive and seasonal naive on the same windows.

| suite | D / teacher MASE (v2 / v2b) | ensemble gain, median per series (v2 / v2b) | common error / seasonal naive (v2 / v2b) | common error / naive (v2 / v2b) |
|---|---|---|---|---|
| ar             | 0.026 / 0.025 | 0.0002 / 0.0002 | 0.734 / 0.714 | 0.762 / 0.743 |
| external       | 0.119 / 0.112 | 0.0056 / 0.0054 | 0.648 / 0.672 | 0.473 / 0.494 |
| heavy_tailed   | 0.037 / 0.034 | 0.0004 / 0.0003 | 0.701 / 0.736 | 0.680 / 0.697 |
| intermittent   | 0.031 / 0.033 | 0.0000 / 0.0000 | 0.745 / 0.718 | 0.873 / 0.867 |
| long_context   | 0.119 / 0.115 | 0.0059 / 0.0058 | 0.418 / 0.339 | 0.282 / 0.270 |
| long_horizon   | 0.082 / 0.081 | 0.0018 / 0.0022 | 0.550 / 0.549 | 0.447 / 0.483 |
| multi_seasonal | 0.138 / 0.140 | 0.0084 / 0.0090 | 0.465 / 0.523 | 0.316 / 0.314 |
| random_walk    | 0.029 / 0.032 | 0.0001 / 0.0001 | 0.969 / 0.979 | 0.968 / 0.969 |
| regime_shift   | 0.049 / 0.046 | 0.0004 / 0.0004 | 0.895 / 0.872 | 0.893 / 0.894 |
| seasonal       | 0.186 / 0.195 | 0.0144 / 0.0147 | 0.438 / 0.438 | 0.320 / 0.318 |
| short_context  | 0.071 / 0.071 | 0.0016 / 0.0014 | 0.783 / 0.733 | 0.669 / 0.677 |
| short_horizon  | 0.087 / 0.100 | 0.0000 / 0.0000 | 0.715 / 0.709 | 0.627 / 0.603 |

Observations from the table:

- The suites where the teachers disagree most relative to their error (seasonal, multi_seasonal, external,
  long_context: D / MASE 0.11–0.20) are those where the ensemble gains most, and where the common error is
  already lowest vs seasonal naive (0.34–0.67).
- On random_walk and regime_shift the teachers disagree little (D / MASE 0.03–0.05) and their common error
  stays close to the simple baselines: 0.969 / 0.979 (random_walk) and 0.895 / 0.872 (regime_shift) of
  seasonal naive, about the same vs naive.
- Two capabilities with the highest common error vs seasonal naive on both draws (min over draws of the
  ratio): **random_walk (0.969)** and **regime_shift (0.872)**. Next: short_context (0.733),
  intermittent (0.718).

## Run

- One preemptible L40S VM (`tsfm-res-h`, gpu-l40s-d, 1gpu-48vcpu-288gb), no preemption.
- 3 start attempts refused for lack of capacity (13:26, 13:36, 13:48 UTC), running at 13:56 UTC.
- Setup: code (commit 280c208), holdouts, both teachers; SHA-256 checked on the VM; pytest 248 passed,
  1 skipped.
- Queue `run_07a.sh` 13:59:23 → 14:00:38 UTC (holdout_v2b build, 2 × 2 dumps, checks, analysis).
- Pulled and verified locally (`sha256sum -c predictions.sha256`: 6/6 OK); VM log in
  `reports/research/vm_logs/res-h-*`.
- Predictions (230 MB) kept locally in `runs/07_distillation/preds/` (not in git).

## Cost

About 0.15 L40S-hour (VM running ≈ 13:56 → 14:05 UTC: setup ~3 min, pipeline 75 s, pull and power-off).
No GPU cost for the refused starts.

## Not run

07b (student training, arms A and B, second-seed confirmation, GIFT 97 configs): skipped by the
pre-registered rule because gate 07a failed. No new sweep of the weekly mix.
