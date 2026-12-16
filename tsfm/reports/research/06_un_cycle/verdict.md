# 06 — Cycles seen only once (one-cycle periods + weekly-only intraday calendar): verdict

**Decision: inconclusive** (rules fixed in manifest.json before the results). The pilot gate fails: R = 1.012 > 1.00 blocks the targeted route. This is not a rejection, because T = 0.787 <= 0.97. No second seed, no GIFT.

## Result (seed 0, best.pt, context <= 2048)

| measure (onecyc / n3ctrl) | ratio | 95 % CI |
|---|---|---|
| R, holdout_v2 median MASE (12 suites, 11,000 series) | **1.0122** | [0.9970, 1.0217] |
| holdout_v2 **mean** MASE | **0.9883** | — |
| holdout_v2 median SQL | 1.0090 | — |
| holdout_v2 targeted (seasonal, multi_seasonal, long_horizon) | 1.0255 | — |
| T, one-cycle suites median MASE (2,000 series) | **0.7873** | [0.7335, 0.8194] |
| one-cycle suites mean MASE / median SQL | 0.7682 / 0.7908 | — |

- **The targeted ability is learned.**
  - val3_one_cycle 0.698 (median MASE 2.82 -> 1.97, mean 6.70 -> 4.80).
  - val3_weekly_5t 0.889 (2.02 -> 1.79, mean 5.19 -> 4.27).
- **holdout_v2 regresses on the median for the seasonal suites:**
  - long_context 1.048
  - seasonal 1.036
  - long_horizon 1.032
  - random_walk 1.014 (within the guard)
  - short_context 0.991 and short_horizon 0.993
- **The mean tells the opposite story.** long_context goes from 10.10 to 8.76, long_horizon from 17.0 to 16.0, and holdout_v2 overall is 0.988. The prior cuts the large failures (series whose cycle the control extrapolates badly) and costs a little on the typical series.
- **This matters for the target.** GIFT-Eval's MASE per config is a mean over series and windows, not a median, while the campaign's selection statistic is the median.
- **Likely cause of the median regression:** the general one-cycle prior (15 % of all periodic draws, GP kernels included). A period close to L looks like a trend over the context, so the model hedges more between "cycle" and "trend" on ordinary seasonal series. The weekly-only calendar change only touches intraday calendar records. This is not separated by this pilot.

## Run

No preemption. Pipeline 19:32-20:00 UTC; the one-cycle suites were built on the VM (contents 7ccb653935a9, df20d044a9cf). The only pull error came from an unmatched glob (`ctrl_*`, no seed 1), with no file missing.

## Cost

About 0.45 L40S-h for the pilot, plus about 10 minutes of idle VM: a test assumed the GP generator was untouched, was fixed, and the launch was then repeated. Median 2,475 ep/s; the prior adds no measurable cost.

## Levels

- Synthetic gain: on the targeted ability yes (T 0.787); on holdout_v2 no (median R 1.012, mean 0.988).
- GIFT and Timestral: not evaluated.

## Checkpoints (local `tsfm/runs/`)

| arm | file | SHA-256 |
|---|---|---|
| onecyc s0 | approach1/jepa_e0_n3_onecyc/best.pt | ba0f2bed4a549bef0db7c1240cee5848daaaab9d8a1a821a2cf02eb92dab0ccf |
| onecyc s0 | approach1/jepa_e0_n3_onecyc/last.pt | f4a0cb7b8209262203e1d003997fcf4ec9bd2f93c3243c9f9a8e5580a1834238 |
| n3ctrl s0 | approach1/jepa_e0_n3_ctrl/best.pt | 69f336b4e9e2e6d7f5ba91700e7b775e7834d2fadb083ee98a73768b2dc7977a |

## Next (to decide with the user)

1. **06b, separate the two changes:** the weekly-only intraday calendar alone (the GIFT-relevant part: bizitobs_l2c / loop_seattle), without the general one-cycle prior, under the same gates.
2. **Declared GIFT diagnostic of this pilot vs the control** (both 4M, no long post-training). It is a deviation from the protocol (GIFT is reserved for frozen finalists), to be labelled as such. It would show directly whether the mean-side gain reaches the 5T configs.
