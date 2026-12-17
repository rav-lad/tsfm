# 05 — Where is the GIFT-Eval gap between N3-long and Timestral-5M? (no training)

**Date.** 2026-11-30, after the rejection of experiments 00-04.

**Inputs.**
- `reports/gift_eval/approach1/jepa_e0_n3_long{,_s1}_best_sym_fh_ctx2048.csv`: 97 configs, ctx 2048, full-horizon, symmetric averaging.
- Official per-config scores of Timestral-5M and Seasonal Naive (`load_reference`).

**Tools.** `scripts/analyze_gift.py` (shares of the log gap by group) and an ad-hoc script for the statistics below. Gap per config = log(MASE ours / MASE Timestral); the aggregate ratio is exp(mean gap).

## Numbers

| | seed 0 | seed 1 | seed mean |
|---|---|---|---|
| rel. MASE (gift_verdict) | 0.792075 | 0.787368 | — |
| aggregate ratio vs Timestral-5M (MASE) | 1.124 | 1.117 | 1.120 |
| aggregate ratio vs Timestral-5M (WQL) | — | — | 1.153 |

- **Configs where we beat Timestral** (seed mean): 9 / 97; 21 are within 5 %.
- **Per-config gap, quantiles** 10 / 25 / 50 / 75 / 90 %: 1.016 / 1.047 / **1.101** / 1.173 / 1.275.
- **Without the 10 worst configs**, the ratio is still 1.088.
- **Seed-to-seed noise per config:** median 1.3 %, 90th percentile 4.7 %. The gap is far above it.

### Mean gap per config (not share: groups of different sizes compare directly)

| by term | ratio | configs |
|---|---|---|
| short | 1.135 | 55 |
| long | 1.109 | 21 |
| medium | 1.094 | 21 |

| by frequency | ratio | configs |
|---|---|---|
| 5T | 1.228 | 12 |
| 10T | 1.166 | 6 |
| M | 1.155 | 5 |
| W | 1.134 | 8 |
| H | 1.128 | 31 |
| D | 1.103 | 15 |
| 15T | 1.082 | 12 |
| 10S | **0.926** | 6 |

- **By structure:** where Timestral beats Seasonal Naive by a lot (lower half of its rel. MASE), our gap is 1.159; where it beats it by little, 1.084 (correlation -0.38).
- **Largest single configs** (both seeds): bizitobs_l2c/5T/long and medium (about 6 % and 3 % of the log gap), m4_hourly/H/short, jena_weather/H/long, loop_seattle/5T, us_births/M/short. us_births/M and solar/10T are very seed-dependent.

## Reading

1. **The gap is broad, not localized.** The median config is 10 % behind, only 9 configs are won, and removing the 10 worst leaves 8.8 %. No targeted fix on a few datasets or one horizon can close 11 %. That is consistent with the five rejected campaign experiments, each aimed at one mechanism.
2. **Short horizons are not a special weakness.** Their 64 % share of the log gap comes mostly from their number (55 of 97 configs). Per config they are 13.5 % behind against 9-11 % for medium and long. Observation 10 of the roadmap overstates it.
3. **The gap grows with exploitable structure.** We lose most where a good model can beat seasonal naive by far: rich seasonality, high-frequency web and transport data (5T 23 %). The model extracts less of the real patterns, not only the synthetic ones.
4. **Probabilistic quality lags more than the point forecast** (WQL 15 % vs MASE 12 %). This is consistent with the under-coverage measured right after a level shock in experiment 04 (68 % for a nominal 80 %).
5. **The only win is 10S** (0.926), the frequency the calendar generators target with 10S trapezoid windows. A synthetic prior can close the gap where it matches the real structure.

## Implication for the campaign

- **Timestral-5M uses synthetic pretraining followed by mixed-data (real) post-training** (roadmap, section Timestral). A uniform 10 % deficit across domains, largest where real structure is richest, is what a real-data post-training would explain.
- **Under the synthetic-only constraint, closing this gap is not established as possible.** More volume did not help E0 (30M episodes: 0.895 -> 0.891).
- **Decision for the user:** keep the synthetic-only constraint (then aim at the WQL calibration gap and the high-frequency 5T/10T structure, the two measurable levers) or allow a real-data post-training stage, as Timestral does, under a separate label.

## Follow-up (synthetic only, decided by the user): high frequency

The target score is MASE only (`gift_verdict.py`), so calibration (WQL) does not move it. High frequency is the lever.

| config | ours s0 / s1 | Timestral | ratio |
|---|---|---|---|
| bizitobs_l2c/5T/long | 1.171 / 1.178 | 0.603 | **1.95** |
| bizitobs_l2c/5T/medium | 0.783 / 0.773 | 0.537 | **1.45** |
| loop_seattle/5T/long | 1.017 / 1.000 | 0.793 | 1.27 |
| loop_seattle/5T/medium | 0.993 / 0.945 | 0.756 | 1.28 |
| bitbrains_fast_storage/5T (3 terms) | — | — | 1.16-1.19 |
| 10S medium / long (4 configs) | — | — | 0.79-0.87 (won) |
| 10S short (2 configs) | — | — | 1.12-1.15 |

- **bizitobs_l2c/5T is a weekly cycle without a daily one.** The data has 7 variates of 31,968 steps. Its autocorrelation is 0.92 at lag 2016 (one week of 5-minute steps), but only 0.39 at 288 (one day) and -0.21 at 576; the time-of-day R² is 0.01. loop_seattle/5T is also more weekly than daily (autocorrelation 0.63-0.82 at 2016, 0.47-0.63 at 288).
- **At context 2048, one week (2016 steps) is barely visible once.** A longer context helps (ctx 4096: bizitobs_l2c long 1.17 -> 1.00, medium 0.78 -> 0.68, both seeds) but leaves us far behind Timestral (0.60 / 0.54).
- **The synthetic priors never show this case.** Every periodic generator draws periods that show at least 1.5 cycles in the context (`sample_period`, min_cycles 1.5), apart from 5 % "ambiguous" draws. The calendar generator's 5T weekly cycle is only a day-of-week modulation of a 288-step daily profile, never a smooth weekly cycle without a daily one. The model never learns to copy a cycle it has seen only once or twice, while Timestral does.
- **These four configs** (bizitobs_l2c and loop_seattle, medium and long) carry about 14 % of the log gap. Matching Timestral on them alone would move the rel. MASE from ~0.790 to ~0.775.

**Candidate experiment 06:** add periods with 1.0-1.5 visible cycles to the periodic priors (a fixed fraction), plus a weekly-only calendar profile at 5T. Validate on a new synthetic suite with periods in [L/1.5, L], under the same gates. GIFT runs only if the gates pass, with the 5T configs reported separately.
