# Cycle 13 — what calendar really produces, and where its gain comes from

Reference unchanged: B (`configs/train_c10_cal25.yaml`, calendar 25 % / CauKer 35 % / others 40 %,
inference context 4096). Everything below runs on CPU from existing results, the training
stream replayed exactly, and the GIFT-Eval **dev histories** (series cut before their test region).
No test label is used to choose anything. The test numbers of the cycle-10 context sweep are quoted
only because they were already produced.

Files:
- `real/real_features.csv` and `real/real_series.csv`: real dev histories (`scripts/diag_c13_real.py`).
- `synth/synth_B.csv` and `synth/synth_N.csv`: 128,000 replayed training episodes each (`scripts/diag_c13_synth.py`).
- `synth_B.md` and `synth_N.md`: tables built from them (`scripts/diag_c13_summarize.py`).
- `context_sweep.md` and `.json`: existing context results and the calendar effect per group (`scripts/diag_c13_context.py`).

## 1. The generator and its pipeline (code read)

`calendar_seasonal` (G8) works in four steps:
1. It draws a frequency among 10S / 5T / 10T / 15T / 30T / H / D / W / M, with fixed weights (`FREQ_P`). Only frequencies whose primary period P shows at least 1.5 cycles in the context are allowed.
2. P is fixed by that frequency: 360, 288, 144, 96, 48, 24, 7, 52.18 or 12 steps.
3. It builds the signal `level · (1 + trend) · profile · mult (+ noise)`:
   - profile of the primary cycle: smooth, solar, business, two_peaks, pulse or trapezoid (intraday); smooth or steps (D/W/M);
   - weekly day-of-week factor, for intraday data except 10S, in 70 % of series;
   - yearly cycle for daily data, in 60 % of series;
   - per-cycle amplitude following a log-AR(1), in 60 % of series;
   - G1-style trend scaled to ≤ 30 %;
   - noise at a fixed noise/signal ratio (low 0.05, mid 0.3, high 1.0), or cloud noise for solar.
4. The pipeline then applies:
   - augmentation (45 % of episodes: scale, offset, sign flip, noise, outliers);
   - a random cut (context L, horizon H, origin);
   - history missingness (30 %);
   - median/MAD normalization, computed on the visible history.

Two points the names hide:
- **The secondary periods in `FREQUENCIES` are never generated.** The day for 10S, the week for intraday and the year for D only set the random calendar origin. The only second cycles that exist are the day-of-week factor and the yearly cycle of daily data. 10S, W and M are therefore always single-period.
- **No phase variation.** The phase is fixed per series by the random origin; only the amplitude varies from cycle to cycle.

## 2. Requested vs still visible (B replay, 32,081 calendar episodes = 25.1 %)

Sections 1–3 of `synth_B.md` give the full tables. Main numbers:

**Requested**

| | 10S | 5T | 10T | 15T | 30T | H | D | W | M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| share of calendar | 5.5 % | 9.7 % | 10.1 % | 13.0 % | 5.3 % | 28.1 % | 15.2 % | 6.3 % | 6.8 % |
| simultaneous cycles (mean) | 1.00 | 1.70 | 1.72 | 1.69 | 1.68 | 1.70 | 1.60 | 1.00 | 1.00 |

- Per-cycle amplitude AR(1) is present in 60 % of series at every frequency.
- Trends: linear 30 %, none 20 %, piecewise 20 %, others 30 %.
- Noise: low 32 %, mid 36 %, high 23 %, solar 9 %.
- Augmentations: 45 % of episodes.

**Visible lengths and cycles**

| | 10S | 5T | 10T | 15T | 30T | H | D | W | M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| context C, median | 1840 | 1630 | 1340 | 1240 | 1140 | 1140 | 1090 | 1180 | 1120 |
| C/P, median | 5.1 | 5.7 | 9.3 | 12.9 | 23.7 | 47 | 156 | 23 | 93 |
| C/P, p10–p90 | 2.3–14 | 1.8–18 | 2.5–28 | 3.0–42 | 5–82 | 9–167 | 32–568 | 5–76 | 19–326 |
| context: < 1 / 1–2 / > 2 cycles | 0 / 7 / 93 % | 0 / 16 / 84 % | 0 / 6 / 94 % | 0 / 3 / 97 % | 0 / 1 / 99 % | 0 / 0 / 100 % | 0 / 0 / 100 % | 0 / 1 / 99 % | 0 / 0 / 100 % |
| horizon: < 1 / 1–2 / ≥ 2 cycles | 72 / 0 / 28 % | 55 / 13 / 32 % | 37 / 18 / 45 % | 20 / 18 / 62 % | 10 / 12 / 78 % | 0 / 10 / 90 % | 0 / 0 / 100 % | 21 / 17 / 62 % | 0 / 0 / 100 % |

(10S: horizons only take 7 values, 24 … 1024, so H/P skips the 1–2 band at P = 360. This has no effect on what is supervised: with full-horizon training, an H = 720 episode supervises every lead up to 2 cycles.)

**Still visible after augmentation, cut and normalization**

| | 10S | 5T | 15T | H | D |
|---|---:|---:|---:|---:|---:|
| acf at P, median | 0.88 | 0.81 | 0.79 | 0.79 | 0.86 |
| acf at P ≥ 0.97 | 20 % | 12 % | 11 % | 9 % | 18 % |
| periodogram peak at P | 68 % | 59 % | 70 % | 74 % | 63 % |
| peak at a harmonic P/k | 17 % | 17 % | 17 % | 17 % | 25 % |
| cycle-to-cycle range CV, median | 0.07 | 0.12 | 0.15 | 0.20 | 0.25 |
| last-cycle copy RMSE / std, median | 0.50 | 0.57 | 0.57 | 0.52 | 0.42 |

## 3. Real dev histories (accessible part only, last 4096 points; `real/real_features.csv`)

| configs | m | C/m at 4096 | horizon / m (short, medium, long) | acf at m | strongest periods |
|---|---:|---:|---|---:|---|
| bizitobs_application / service 10S | 360 | 11.4 | 0.17, 1.67, 2.5 | **0.97–0.99** | 372 and 178 steps (the hour, and half of it) |
| electricity 15T / H | 96 / 24 | 43 / 171 | 0.5–7.5 / 2–30 | 0.88–0.93 | day, half-day |
| solar 10T / H | 144 / 24 | 28 / 171 | | 0.76–0.91 | day, half-day; 60 % zeros |
| loop_seattle 5T / H | 288 / 24 | 14 / 171 | | 0.44–0.65 | day; week (acf 0.57–0.78) |
| bizitobs_l2c 5T / H | 288 / 24 | 14 / 51–97 | | 0.34–0.42 | the week dominates (7.1 days) |
| bitbrains 5T / H | 288 / 24 | 14 / 24 | | 0.03–0.20 | none (aperiodic) |
| ett, jena, kdd, sz_taxi intraday | | | | 0.1–0.8 | day, plus low-frequency drift |

How the synthetic data covers this:
- **Cycle counts.** The real C/m values fall inside the synthetic range for the same period: 10S 11.4 vs p10–p90 2.3–14; 5T 14 vs 1.8–18; 15T 43 vs 3–42; H 171 vs 9–167.
- **acf at the period.** The real values (0.03–0.93) fall inside the synthetic distribution (median ≈ 0.8). The one exception is bizitobs 10S (0.97–0.99), which sits in the top 20 % of synthetic 10S episodes.

## 4. Where the B − T gain sits (dev, existing results; `context_sweep.md`)

| group | B/T dev (2 seeds) | D/T s0 | E/T s0 |
|---|---:|---:|---:|
| 10S (6 configs, 2 datasets) | **0.919** | 0.886 | 0.972 |
| 5T / 10T / 15T / H | 0.993 / 0.994 / 0.995 / 0.999 | | |
| D / W / M | 0.999 / 0.992 / 0.995 | | |
| short / medium / long | 0.996 / 0.987 / 0.984 | | |

- **10S carries most of the aggregate gap.** Putting B's 6 10S configs back at T's level would raise B's dev rel. MASE from 0.7564 to 0.7626 (seed 0) and from 0.7567 to 0.7586 (seed 1). That is 83 % and 64 % of the B − T gap.
- **On the 90 other configs, T/B is only 1.0019 (s0) and 1.0048 (s1).** The 10S medium/long gain also explains most of the medium/long effect.
- **Dose-response with the 10S share in training.** The 10S share of training episodes moves with calendar's share. The paired MASE ratio to B0 on the 6 10S configs follows:

  | arm | calendar share | 10S share of training episodes | MASE ratio / B0, 10S (seed 0) |
  |---|---:|---:|---:|
  | T0 | 10 % | 0.55 % | 1.139 |
  | E0 | 10 % | 0.55 % | 1.108 |
  | D0 | 25 % | 1.39 % | 1.010 |

- **Seeds disagree on the size.** B/T on 10S is 0.79–0.86 for seed 0 but only 0.95–0.97 for seed 1. The 10S scores of a single recipe differ by up to 13 % between seeds.
- **Spearman correlation of log(B/T) with config features** is weak:
  - acf at m: −0.16;
  - context gain 8192/4096: −0.07;
  - history length: −0.08;
  - C/m: +0.25.

## 5. Lack of history vs lack of synthetic coverage (existing context sweep, ctx2 long checkpoints)

- **Dev, 8192 vs 4096 context: neutral everywhere** (1.000–1.005 per frequency, both seeds). This includes 10S (1.005), whose dev histories have ≈ 7,000 points.
- **Test, seed 0, already produced:** 2048 vs 4096 gives 0.975 on 10S, i.e. *better* with the shorter context, and 1.023 on 5T.
- A longer history does not help where calendar helps, so the 10S effect is not a lack-of-history effect. It follows the amount of 10S-like synthetic data.

## 6. Reading against the candidate gaps

| candidate gap | supported? | evidence |
|---|---|---|
| Long periods under-represented | no, as a general gap | P = 256–512 with ≥ 1.5 cycles of horizon: 3.4 % (T) / 3.7 % (B) of all episodes, spread over every family. Gains on 5T / 10T, the other long-period configs, stay at 0.6 % |
| Too few visible cycles | no | Real C/m lies inside the synthetic distribution at every period; 8192 vs 4096 is neutral |
| Missing simultaneous seasonalities | partly true of the generator, but not where the gain is | 10S / W / M are single-period, and the weekly factor is weak. Yet weekly-strong configs (electricity, loop_seattle, l2c, m_dense) show B/T 0.98–1.01 |
| Motifs too regular / stationary | no | Synthetic acf at P (median 0.8) and cycle CV match or exceed the real irregularity, except bizitobs, which is *more* regular than most synthetic series |

**Conclusion.** The diagnostic does not support a general lack of coverage in calendar. What it supports is narrower: B's gain over T comes from a component that imitates one benchmark family. That component is the 10S frequency, i.e. hourly flat-top windows with P = 360, added in v3/v5 after bizitobs. Its share of training grows from 0.55 % to 1.39 % between T and B. Elsewhere the gain is 0.2–0.5 %, within seed noise.

Pushing calendar further on that basis would amount to a per-dataset recipe. The most informative next experiment is therefore the discriminating ablation in `PLAN.md`: B without the 10S frequency (arm N).
- If the 10S gain vanishes and the rest stays, the calendar lever is dataset-specific; stop investing in it.
- If not, calendar has general value, and a generalization lever becomes worth testing.

## 7. Added after the N0 pilot: what else the calendar generator misses (for arm M)

Two further properties were measured on the same footing: dev histories vs the training replay (`motif_decay.md`, `scripts/diag_c13_motif_decay.py`; replay files `synth/synth_{B,M}_week.csv.gz`).

**Weekly structure: not a gap.**
- Among periodic intraday series with ≥ 2 weeks visible, the share whose one-week acf exceeds the one-day acf by > 0.05 is 25.7 % real vs 35.0 % in B.
- Strong-week datasets exist (bizitobs_l2c, loop_seattle, m_dense); B already covers that share.
- But 5T contexts in training rarely hold 2 weeks: C/week median 0.83, 12 % ≥ 2 weeks. The context length is set by the loader for all families, not by calendar.

**Decay of the cycle-to-cycle correlation: under-covered.**
- In real series, the one-week acf is often well below the one-day acf: the motif drifts.
- Share with gap < −0.1: 26.3 % of periodic series and 46 % averaged over datasets, against 9.9 % in B. Gap < −0.2: 17.5 % against 3.9 %.
- The datasets concerned are ett1/2, sz_taxi, kdd_cup_2018, jena_weather and bitbrains.
- Code reading explains it: B varies only the per-cycle amplitude; shape and phase are fixed per series.

This is the gap arm M targets (PLAN_M.md).
