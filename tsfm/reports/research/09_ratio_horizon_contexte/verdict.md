# Experiment 09: verdict

Runs on 2026-12-09, VM `tsfm-r09-a` (one preemptible L40S), 11:54-15:14 UTC, 4 preemptions, all
resumed from checkpoints. Checkpoints pulled into `runs/r09/` (SHA-256 verified), VM and disk
deleted (0 instances, 0 disks). Cost ≈ 3.5 L40S-h. Rules: `PLAN.md` (written before the runs).

## GIFT-Eval rel. MASE (geometric mean of MASE / Seasonal Naive), seeds 0 / 1

| run | 4M dev | 4M test | long dev | **long test** | long test mean | long WQL |
|---|---|---|---|---|---:|---:|
| E4 (research 08) | 0.794 / 0.799 | 0.783 / 0.789 | 0.774 / 0.776 | 0.774 / 0.781 | **0.7775** | 0.540 |
| `r09_ctx2` | 0.782 / 0.780 | 0.780 / 0.778 | 0.768 / 0.765 | **0.770 / 0.775** | **0.7723** | 0.538 |
| `r09_cap2` | 0.784 / 0.781 | 0.781 / 0.787 | 0.777 / 0.764 | 0.778 / 0.778 | **0.7779** | 0.539 |

Paired long test ratio vs E4, same seed (geometric mean over 97 configs, configs won):
ctx2 0.995 (54/97) and 0.992 (64/97); cap2 1.005 (44/97) and 0.997 (58/97).

Long test by term (seed mean), E4 → ctx2: short 0.743 → 0.738, medium 0.810 → 0.807,
long 0.841 → 0.833. By frequency: H 0.762 → 0.750, 5T 0.773 → 0.765, 10S 0.842 → 0.831,
10T 0.839 → 0.870, A 0.913 → 0.957 (one config).

## Verdict (pre-registered rules)

- **`r09_ctx2`: neutral.** Long test mean 0.7723: below E4 (0.7775) but above the 0.770 retention
  bar. Dev 0.7665 passes its bar. Both seeds beat E4 on test, dev, 4M and long; ctx2 seed 0
  (0.7701) is the best GIFT test score of the project so far.
- **`r09_cap2`: rejected.** Long test mean 0.7779 ≥ 0.7775.

Factual reading: keeping the horizon distribution and giving long horizons a long enough context
helps a little and consistently (−0.005 test, −0.008 dev, every seed and stage); capping the
horizon instead does not help on test, consistent with earlier short-horizon-emphasis failures.
The gain on 4M models (dev −0.016) shrinks after long post-training, like research 08's.
