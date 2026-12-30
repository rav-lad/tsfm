# TSFM — log of all experiments

As of 2026-12-26. Parts 0–5 and Part 6 (up to `TSFM v4 Synth Long+`) use **100 % synthetic data
generated on the fly** (no real data in training). Part 6 also evaluates a **zero-shot hybrid**
post-training stage combining synthetic data with `Salesforce/GiftEvalPretrain` (official
non-overlapping zero-shot pretraining corpus for GIFT-Eval).

> **Where is the code of past experiments?** The repository keeps the baseline (`tsfm`, 4.25M) and
> the V2/V3/V4 architectures (`tsfm_v2`, `tsfm_v3`, `tsfm_v3_mv`, `tsfm_v4`). Earlier research
> prototypes (00 to 19) are under the git tag **`archive-research`**, and code older than
> 2026-11-29 (V0 / V1 / V2 models, JEPA, dropped generators) is under the tag `pre-cleanup`.

**Final models (official GIFT-Eval `test`, 97 configs, context 8192, `clip0` + `sym`, 1 seed):**
- **100 % synthetic (`tsfm_v4`, 15.78M, `V4 Synth Long+`):** **0.7372** rel. MASE / **0.5078** rel. WQL (5/97 > 1.0).
- **Zero-shot hybrid (`tsfm_v4`, 15.78M, `V4 Hybrid Stage 2`):** **0.7064** rel. MASE / **0.4845** rel. WQL (2/97 > 1.0).
- Previous baseline ("B", 4.25M, 100 % synthetic, 2 seeds, context 4096): **0.767** rel. MASE. See parts 4 and 6.

**Main metric:** GIFT-Eval, rel. MASE = geometric mean over the 97 configs of
MASE / Seasonal Naive MASE (lower is better, < 1 beats Seasonal Naive). We also give
short / medium / long and rel. WQL (CRPS, recomputed by `scripts/analyze_gift.py --summary`).
`_sym` scores use *symmetric averaging* at inference (forecast x and −x, then average). It has
been the default since 2026-11-13.

**Official references:** Seasonal Naive 1.000 · Naive 1.270 · chronos_bolt_small 0.822 ·
Timestral-5M 0.705 · Timestral-28M 0.678.

**Level-anchoring probe** (`scripts/probe_anchoring.py`): on synthetic random walks, 1-step MAE /
naive MAE (1.0 = perfect, since naive is optimal). Reported at contexts 128 / 512 / 1024.

---

## 0. Summary table

| run | model | params | data | episodes | GIFT all | short | med | long | WQL | RW probe (128/512/1024) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| v0 | V0 (point) | 5.17M | train_v0 | 0.5M | 1.103 | 0.987 | 1.237 | 1.312 | 0.894 | — |
| v1 | V1 (quantiles) | 6.64M | train_v0 | 0.5M | 1.096 | 0.977 | 1.252 | 1.295 | 0.746 | — |
| v1_long | V1 | 6.64M | train_v1 | 4M | 1.011 (sym 0.963) | 0.874 | 1.068 | 1.117 | 0.682 (sym 0.677) | 1.09 / 1.13 / 1.18 |
| v1_gpu_8h | V1, bf16 | 6.64M | train_v1 | 30M | 0.966 (sym 0.927) | 0.836 | 1.032 | 1.092 | 0.660 (sym 0.651) | ~1.29 (L=1024) |
| abl_harmonic | V1 + 1/h loss | 6.64M | train_v1 | 4M | 0.971 | 0.852 | 1.125 | 1.182 | 0.688 | 1.06 |
| abl_naive_scale | V1 + naive-scale weights | 6.64M | train_v1 | 4M | 1.029 | 0.933 | 1.146 | 1.193 | 0.732 | — |
| abl_aug | V1 + TiRex augmentations | 6.64M | train_v1_aug | 4M | 1.023 | 0.912 | 1.176 | 1.203 | 0.736 | — |
| v2_3h | V2 (future tokens) | 5.26M | train_v2 | 10M | 1.009 | 0.999 | 1.014 | 1.031 | 0.698 | 2.42 |
| e0 | E0 (no JEPA) | 4.25M | train_v2 | 4M | 0.895 | 0.863 | 0.925 | 0.955 | 0.632 | 1.14 / 1.06 / 1.06 |
| jepa_e1 | E1 (+JEPA) | 4.28M | train_v2 | 4M | 0.911 | 0.866 | 0.953 | 0.994 | 0.640 | 1.09 / 1.08 / 1.10 |
| e0_30m | E0 | 4.25M | train_v2 | 30M | 0.891 | 0.861 | 0.909 | 0.953 | 0.619 | 1.17 / 1.04 / 1.05 |
| e0_v3b | E0 | 4.25M | train_v3 | 4M | 0.892 | 0.856 | 0.931 | 0.954 | 0.615 | 1.13 / 1.05 / 1.07 |
| e0_v4 | E0 | 4.25M | train_v4 (removed) | 4M | 0.914 | 0.897 | 0.919 | 0.952 | 0.640 | 2.17 / 1.67 / 1.65 |
| e0_v5 | E0 | 4.25M | train_v5 | 4M | 0.891 | 0.884 | 0.878 | 0.923 | 0.624 | 1.98 / 1.41 / 1.32 |
| **e0_v6** | **E0** | **4.25M** | **train_v6** | **4M** | **0.865** | **0.846** | **0.874** | **0.908** | **0.603** | 1.19 / 1.07 / 1.08 |
| e0_v7 | E0 | 4.25M | train_v7 | 4M | 0.894 | 0.875 | 0.903 | 0.938 | 0.627 | 1.25 / 1.07 / 1.12 |
| e0_v7b | E0 + 1/√h loss | 4.25M | train_v6 | 4M | 0.879 | 0.859 | 0.889 | 0.922 | 0.613 | 1.61 / 1.45 / 1.33 |
| e0_v6 `_fh` (3 seeds) | E0, full-horizon inference | 4.25M | train_v6 | 4M | 0.855 ± 0.014 | 0.822 | 0.885 | 0.918 | 0.598 | 1.02 / 1.01 / 1.04 |
| e0_n1 `_fh` (2 seeds) | E0 + MAD/asinh | 4.25M | train_v6 | 4M | 0.820 | 0.782 | 0.860 | 0.885 | 0.565 | 1.02 / 1.02 / 1.04 |
| e0_n2 `_fh` (2 seeds) | E0 + mean/std | 4.25M | train_v6 | 4M | 0.819 | 0.789 | 0.838 | 0.883 | 0.574 | 1.02 / 1.03 / 1.05 |
| tsfm `_fh` (2 seeds) | E0 + mean/std + asinh | 4.25M | train_v6 | 4M | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 1.03 / 1.03 / 1.05 |
| e0_n4 `_fh` | E0 + last value/\|Δx\| | 4.25M | train_v6 | 4M | 0.936 | 0.899 | 0.978 | 0.995 | 0.640 | 1.03 / 1.02 / 1.03 |
| **tsfm_long `_fh` (2 seeds)** | **N3 + long post-training** | **4.25M** | **train_v6 → train_long** | **4M + 1M** | **0.790** | **0.765** | **0.807** | **0.842** | **0.552** | — |

v0 and v1 are non-sym. For v1_long and v1_gpu_8h, the "all" column gives both, and the
short/med/long columns are sym. From the ablations on, all scores are sym.
This table stops at 2026-11-29 (`tsfm_long`, 0.790). What follows is in part 4.

---

## 1. Common base

### 1.1 Synthetic data (common to all versions)

Generated on the fly by the DataLoader workers, with disjoint seed spaces for
train / val_id / val_ood / test_syn.

**Generator families:**

| id | family | content |
|---|---|---|
| G1 | `trend_seasonal` | trend + classic seasonalities (ForecastPFN style), 0 to 3 harmonics, damping |
| G2 | `complex_periodic` | waveforms: sine, square, sawtooth, triangle, asymmetric_cycle, pulse_train, multi_period (chirp held out), frequency modulation |
| G3 | `gaussian_process` | GPs with composed kernels (KernelSynth): RBF, Matérn, Periodic, RQ, Linear, White, at most 4 kernels; exact Cholesky up to 512 points, Random Fourier Features (384) beyond |
| G4 | `autoregressive` | stable AR/ARMA (PACF + Levinson-Durbin), random walks, mean reversion, white noise; φ(AR1) ∈ [−0.95, 0.95] |
| G5 | `regime_sde` | regime-switching SDEs (OU, drift, Heston-like stochastic vol, jump diffusion, GBM) |
| G6 | `events_counts` | intermittent demand, count processes, spikes, level shifts, promotions (bursts held out) |
| G7 | `composite` | nonlinear compositions: additive, modulated, heteroscedastic, trend_noise, time_warp |
| G8 | `calendar_seasonal` | (from v3) nested calendar cycles (5T: day 288 / week 2016, H: 24 / 168, D: 7 / 365.25, 10S: P = 360) with non-sinusoidal profiles (solar, business, two_peaks, pulse, trapezoid) |

**Other pipeline elements:**
- Augmentations: with probability 0.45, at most 3 operations among sign_flip, noise, outliers, scale
  and offset. Scale and offset actually have no effect, since normalization cancels them.
- Missing data: 70 % complete series, 20 % with sparse gaps, 10 % with block gaps.
- Normalization: median/MAD computed on the visible history only.

**Holdouts** (`configs/holdout_v1.yaml`, frozen validation suites):
- val_id: 5000 series.
- val_ood_noise: extreme noise.
- val_ood_period: band P/L ∈ [0.10, 0.14], excluded from training until v2.
- val_ood_horizon: horizon 384.
- val_short_context: contexts of 32 to 64 points.
- val_ood_kinds: chirp and bursts.
- val_ood_relation: multivariate cointegration.
- test_syn_* suites: reserved for the final report.

The `best.pt` checkpoint is chosen on val_id MASE.

### 1.2 Evolution of the training distributions

| config | inherits from | contexts | horizons | mix (G1/G2/G3/G4/G5/G6/G7/G8) | other |
|---|---|---|---|---|---|
| data_v0 | — | 128/256/512/1024 (.15/.25/.40/.20) | 24/48/96/192 (.20/.25/.35/.20) | .15/.10/.15/.15/.20/.10/.15/— | patch 32, min 32 observed points |
| data_v1 | — | same | same | same | holdouts excluded (P/L band, chirp, bursts, cointegration) + multivariate 2 to 4 channels (curriculum 10→40 %) |
| train_v0 | data_v1 | same | same | same | multivariate disabled (purely univariate) |
| train_v1 | train_v0 | **32/64**/128/256/512/1024 (.10/.10/.15/.20/.30/.15) | same | same | min 16 observed points |
| train_v1_aug | train_v1 | same | same | same | no scale/offset; TiRex: amplitude modulation 0.5, censoring 0.5, spike injection 0.05 |
| train_v2 | train_v1 | 32→**2048** (.06/.08/.10/.14/.20/.22/.20) | 24/48/96/192/**336/720/1024** (.10/.12/.18/.18/.14/.16/.12) | same | — |
| train_v3 | train_v2 | same | same | .12/**.05**/.10/.13/.20/.10/.10/**.20** | adds G8; removes the P/L band exclusion |
| train_v4 | train_v3 | same | same | train_v3 + `web_cloud` generator (10 %) | config and generator since removed |
| train_v5 | train_v3 | same | same | .12/**.10**/.10/**.11**/**.17**/.10/.10/.20 | calendar_seasonal 0.2.0 (10S, P = 360, trapezoid) |
| train_v6 | train_v5 | same | same | .10/.10/.08/**.13**/**.20**/.09/.10/.20 | sde/AR restored to v3 shares |
| train_v7 | train_v6 | same | same | .08/.10/.06/**.15**/**.24**/.07/.10/.20 | even more "random-walk-like" data |

### 1.3 Training (common unless stated otherwise)

- AdamW, lr 1e-3, linear warmup of 500 steps then cosine down to 0.1 × lr.
- Weight decay 0.1 (except on norms and biases), grad clip 1.0, batch 64, seed 0.
- Evaluation on val_id every 1000 steps (20 batches).
- 4M episodes = 62,500 steps.
- Loss:
  - V0: MAE.
  - V1 and later: pinball over 9 quantiles (0.1 to 0.9, those of the GIFT-Eval CRPS), averaged over
    positions.
  - JEPA: averaged per series first (`loss_reduction: series`).
- Hardware:
  - v0, v1: CPU.
  - v1_long: about 5 h, about 225 ep/s.
  - v1_gpu_8h, ablations, v2_3h, e0/e1: local RX 6800 XT (ROCm, 12 workers).
  - From e0_30m on: Nebius preemptible L40S (44 workers, about 2400 to 2700 ep/s, about 25 min for
    4M episodes).
- fp32 everywhere, except v0/v1 (amp on CPU) and v1_gpu_8h (bf16). bf16 turned out to be the cause
  of the broken anchoring: from then on, all runs use `--no-amp`.

---

## 2. Architectures

### 2.1 V0 / V1 — encoder-only Patch Transformer (`src/tsfm/models/patch_v0.py`, removed, tag `pre-cleanup`)

```
TARGET channels, history only            [N, L]
-> patches of 32 (values ++ mask)        [N, P, 64]
-> residual MLP embedding (hidden 384)   [N, P, 192]
-> 8 x (RMSNorm, 3-head attention + RoPE, RMSNorm, SwiGLU 768), bidirectional
-> last history patch -> RMSNorm -> residual MLP head (hidden 768) -> 192 x Q
```

- d_model 192, 8 layers, 3 heads, FFN 768, max_horizon 192.
- Beyond 192 steps, forecasting is by **rollout**: the median is fed back as history.
- V0: point forecast (Q = 1), MAE loss. 5.17M parameters.
- V1: 9 quantiles, pinball loss, quantiles sorted at inference. 6.64M parameters.

### 2.2 V2 — future tokens (Chronos-2 / Timestral DHF-like)

- V1 + one learned token per future patch, appended after the history.
- Full attention between all tokens. Each future token is decoded into a block of 32 × Q.
- max_horizon 1024 in a single pass, no rollout. 5.26M parameters.

### 2.3 JEPA E0 / E1 (`src/tsfm/models/forecaster.py`)

```
TARGET channels, history only             [N, L]
-> patches of 16 (values ++ mask)         [N, P, 32]
-> residual MLP embedding + encoder       6 x Block, bidirectional -> h [N, P, 192]
-> predictor on [RMSNorm(h) ; K future queries]   3 x Block      -> z_hat [N, K, 192]
-> per-patch head: 16 steps x 9 quantiles, direct up to 1024 (no rollout)
```

- d_model 192, 3 heads, FFN 512, embed hidden 384, head hidden 384.
- **Explicit anchoring:** median = last observed value + learned offset (a random walk only needs a
  zero offset).
- The other quantiles are obtained from the median with cumulative softplus widths, so they never
  cross.
- **E0** (`use_jepa: false`): forecasting loss only. 4.25M parameters.
- **E1** (`use_jepa: true`): adds a target encoder, an EMA copy of the embedding and encoder
  (momentum 0.996 to 1.0, cosine schedule), without gradient.
  - It reads history + true future. Its outputs at future positions, after layer norm, are the
    targets of `jepa_proj(z_hat)` (smooth L1, weight 0.1).
  - It is not used at inference. 4.28M parameters, not counting the target encoder.

---

## 3. Experiments in order

### V0 — baseline (`v0`, 2026-11-11)
- **Arch** V0 · **Data** train_v0 · **Train** 500k episodes, CPU, MAE.
- **Result** 1.103 (short 0.987 / med 1.237 / long 1.312). Beats Seasonal Naive on 51 of the
  97 configs.
- Weak points:
  - m4_yearly: context of about 29 points, below the training minimum of 128.
  - bizitobs 10S.
  - Long horizons, because of the rollout.
- val_id was still decreasing at the end: the model is under-trained.

### V1 — quantiles (`v1`, 2026-11-12)
- **Arch** V1 (9 quantiles) · **Data** train_v0. Note: not train_v1 ·
  **Train** 500k episodes, CPU, pinball.
- **Result** 1.096 / WQL 0.746.
- Coverage of [q0.1, q0.9] is 78 % on val_id, but only 66 % on val_ood_horizon (rollout effect).
- Conclusion: the bottleneck is point accuracy (short contexts, long horizons), not the quantile
  head.

### V1 long — short contexts (`v1_long`, 2026-11-12)
- **Arch** V1 · **Data** train_v1 (adds contexts 32 and 64) ·
  **Train** 4M episodes, about 5 h.
- **Result** 1.011 / WQL 0.682. Sym: 0.963 / 0.677.
- Beats Seasonal Naive on 61 of the 97 configs; 80 configs improve over V1.
- m4_yearly goes from 1.832 to 0.957: short contexts fix this case.
- Regressions: bitbrains 5T, electricity/H/long, ett2/W/short.

### V1 GPU 8h — more volume (`v1_gpu_8h`, 2026-11-13)
- **Arch** V1 · **Data** train_v1 ·
  **Train** 30M episodes (468,750 steps), RX 6800 XT, bf16, about 1280 ep/s, 6.6 h.
- **Result** 0.966. **First score below 1.0.** Sym: 0.927 / WQL 0.651.
- Diagnosis:
  - Broken anchoring: RW 1-step at 1.29× naive. Cause identified later: bf16.
  - A long context penalizes non-stationary series (m4_weekly 3.70 at L = 1024 versus 2.27 at
    L = 128).
  - The gap with Timestral-5M grows with the horizon (rollout beyond 192).
  - The worst configs are the high frequencies (10S, 5T, 10T, 15T, H).
- Symmetric averaging moves 0.966 to 0.927 without retraining. It is adopted by default.

### Phase 1 ablations (2026-11-13, v1_long recipe, 4M episodes, fp32, sym scores; reference v1_long sym 0.963)

| run | change | result | verdict |
|---|---|---|---|
| abl_harmonic | horizon weight 1/h | 0.971 (short 0.852, better; med/long worse); RW 1.06 | not kept |
| abl_naive_scale | per-series weight 1/(naive MAE) | 1.029 | not kept |
| abl_aug | no scale/offset + TiRex augmentations | 1.023 | not kept |

Side lesson: in fp32 the RW probe is 1.13, versus 1.29 in bf16. All later GPU runs use `--no-amp`.

### V2 — future tokens (`v2_3h`, 2026-11-13)
- **Arch** V2 (future tokens, max_horizon 1024) · **Data** train_v2 (horizons up to 1024, contexts up
  to 2048) · **Train** 10M episodes, GPU fp32, about 2.5 h.
- **Result** 1.009 (short 0.999 / med 1.014 / long 1.031).
- Medium and long are better than with V1 (no more rollout drift), but **anchoring collapses**: RW
  at 2.42×.
- Bug found: some weights went to inf, because of non-blocking H2D copies under ROCm. Fixed.
- Dropped in favor of JEPA, with explicit anchoring.

### JEPA E0 vs E1 (2026-11-24, 4M episodes each, train_v2, local GPU)
- **e0**: 0.895 / WQL 0.632. New best score, and it beats V1 trained on 30M episodes (0.927).
  - RW 1.14 / 1.06 / 1.06: anchoring repaired.
  - m4 is no longer penalized by long contexts.
- **jepa_e1**: 0.911 / WQL 0.640. Worse on GIFT (better on only 40 of the 97 configs).
  - Yet better on all synthetic suites (val_id 1.381 versus 1.443).
  - **JEPA helps in-distribution but hurts transfer.**
  - No collapse: target std from 0.59 to 0.48.
  - Throughput about 620 ep/s, versus about 2060 for E0.
- Decision: keep E0.

### Data volume (`e0_30m`, 2026-11-25, Nebius L40S)
- E0, train_v2, **30M episodes**.
- **Result** 0.891 / WQL 0.619, versus 0.895 at 4M: **volume is not the bottleneck**. Later
  iterations use 4M (about 25 min per run).
- Inference-time tests, without retraining:
  - last.pt: 0.895.
  - Ensemble of contexts 256 / 1024 / 2048: 0.910, worse.
  - Context 2048: 0.891, identical.
  - Dead end.

### Calendar seasonality (`e0_v3b`, train_v3)
- Adds G8 `calendar_seasonal` (20 %), complex_periodic reduced to 5 %, P/L band exclusion removed.
- First version dropped: the normalized targets were extreme. It was fixed (daylight 0.62 to 0.75,
  pulse/business bases ≥ 0.15 to 0.2).
- **Result** 0.892 / WQL 0.615.
- Gains on the targeted datasets:
  - us_births D: 0.95 → 0.66.
  - solar H: 1.30 → 1.06.
  - frequency H: 0.877 → 0.849.
  - frequency D: 0.794 → 0.758.
- However, **10S collapses** (1.263 → 1.665), and W and A get worse.

### Web/cloud generator (`e0_v4`, train_v4)
- train_v3 + `web_cloud` generator (noisy non-seasonal drift, bursts), 10 %. The sde and AR shares
  drop to 0.17 / 0.11.
- **Result** 0.914. RW 2.17: anchoring is broken, and 10S rises to 1.84.
- Generator and config removed.
- Lesson: the real bizitobs 10S series are hourly trapezoidal windows with a plateau on a low-noise
  base. **Look at the real target series before designing a generator.**

### 10S trapezoid (`e0_v5`, train_v5)
- complex_periodic back to 10 % + calendar_seasonal 0.2.0 (10S, P = 360, trapezoid). sde and AR stay
  at 0.17 / 0.11.
- **Result** 0.891 (short 0.884 / med **0.878** / long **0.923**, the best medium and long so far).
- 10S goes from 1.665 to 1.176.
- But RW 1.98: anchoring is broken and short degrades.

### Anchoring through the random-walk share (`e0_v6`, train_v6) — best data mix, base of all later phases
- v5 with regime_sde 0.20 and autoregressive 0.13.
- **Result 0.865** (short 0.846 / med 0.874 / long 0.908), WQL 0.603, RW 1.19 / 1.07 / 1.08.
- Hypothesis confirmed: anchoring is very sensitive to the share of random-walk-like data (sde + AR).
  It must never be reduced.

### More random walk (`e0_v7`, train_v7)
- sde 0.24 / AR 0.15, at the expense of trend_seasonal, GP and events.
- **Result** 0.894 (short 0.875 / med 0.903 / long 0.938), RW 1.25. Worse than v6 on all horizons.

### Horizon weighting 1/√h (`e0_v7b`, train_v6)
- v6 + `--loss-weighting inv_sqrt` (w_h = 1/√h: at H = 1024, the first 24 steps carry about 15 % of
  the weight).
- **Result** 0.879 (short 0.859 / med 0.889 / long 0.922), RW 1.61. Worse than v6.

### Phase 0 — audit: mismatch in the number of future queries (2026-11-26, no retraining)
- **Bug:** in training, `horizon` = H_max of the batch, so K = ceil(H_max / 16) future queries for
  all series. With 12 % of horizons at 1024 and a batch of 64, K = 64 in 99.97 % of batches.
- At inference, we asked for `prediction_length`: K = 1 to 4 for short configs.
- The predictor is bidirectional over [history ; queries]: the history therefore depends on K, and
  the model was evaluated outside its training regime.
- **Probe** `scripts/probe_horizon.py` (single pass; MASE of the first steps, exact H →
  truncated H = 1024):
  - val_id: 2.26 → 2.08;
  - m4_hourly: 2.47 → 1.83;
  - m4_weekly: 5.15 → 2.47;
  - us_births/M: 1.76 → 1.29.
- **Inference fix:** `model_predictor(full_horizon=True)` / `eval_gift.py --full-horizon`
  (suffix `_fh`) always queries `max_horizon` then truncates.
- **e0_v6, same checkpoint:** **0.843** (short **0.811** / med 0.868 / long 0.907), WQL **0.591**,
  instead of 0.865 / 0.603. 23 configs out of 97 remain worse than Seasonal Naive.
- **Full-horizon RW probe:** **1.02 / 1.01 / 1.04**, instead of 1.19 / 1.07 / 1.08.
  - A large part of the "broken anchoring" measured so far came from this mismatch (the probe asks
    for H = 1, hence K = 1).
  - The RW probes of earlier runs must therefore be reinterpreted.
  - The differences between runs (1.19 to 1.61) may mostly reflect each model's sensitivity to K,
    rather than anchoring itself.
- The GIFT scores of earlier runs (all without `_fh`) remain comparable with each other, but not with
  the new ones. `run_jepa.sh` (now `scripts/run_experiment.sh`) now uses `--full-horizon` for GIFT
  and for the probe.

**`_fh` re-evaluation of existing checkpoints** (same weights, no retraining):

| run | before (all) | `_fh` all | short | med | long | WQL | RW `_fh` (128/512/1024) | RW before (L=128) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| v4 | 0.914 | 0.865 | 0.817 | 0.917 | 0.949 | 0.604 | 1.04 / 1.03 / 1.06 | 2.17 |
| v5 | 0.891 | 0.852 | 0.818 | 0.876 | 0.923 | 0.597 | 1.03 / 1.03 / 1.04 | 1.98 |
| v6 | 0.865 | 0.843 | 0.811 | 0.868 | 0.907 | 0.591 | 1.02 / 1.01 / 1.04 | 1.19 |
| v7 | 0.894 | 0.871 | 0.837 | 0.901 | 0.937 | 0.611 | 1.04 / 1.09 / 1.17 | 1.25 |
| v7b (1/√h) | 0.879 | **0.841** | **0.796** | 0.887 | 0.922 | **0.590** | 1.02 / 1.04 / 1.06 | 1.61 |

Revised conclusions:
- **Anchoring was not broken in any JEPA run**: with `_fh`, RW stays between 1.02 and 1.06
  everywhere, except v7 at L = 1024. The differences of 1.2 to 2.2 came from each checkpoint's
  sensitivity to a small number of queries.
- The hypothesis "lowering sde/AR breaks anchoring" (v4/v5 → v6) is therefore **wrong**. v6 is still
  better than v5 (0.843 versus 0.852), but the gap is small and must be compared with seed noise.
- v4 (web_cloud generator) is no longer catastrophic: 0.865, versus 0.852 for v5. It is worse, but
  not dramatically.
- v7 (more sde/AR) remains the worst of the series.
- **v7b (1/√h loss) is now tied with v6** (0.841 versus 0.843). It is better on short (0.796) and
  worse on med/long. The rejection of 1/√h weighting should be revisited.

### Phase 0 — seed variance of v6 (§5.1, Nebius preemptible L40S, 2026-11-26)
- Same recipe as v6 (train_v6, 4M episodes). `--seed` only changes the initialization: the data
  stream is identical.
- **e0_v6_s1**: the training loss is almost identical to seed 0 (medians +0.5 to 0.8 %), but:
  - `best.pt` gives **1.019** on GIFT `_fh` (RW 1.15 / 1.66 / 2.13);
  - `last.pt` gives **0.853** (short 0.823 / med 0.880 / long 0.908), RW 1.03 / 1.02 / 1.05.
- **Cause: `best.pt` selected out of regime.** The periodic eval asked for the val_id horizon, capped
  at 192 (≤ 12 queries instead of 64). This measure is noisy and uncorrelated with GIFT, and it kept
  a bad intermediate checkpoint.
  - Not related to padding (checked: identical predictions with or without left-padding).
  - Not related to resumes after preemption (seed 1 is bad on val_id from the first evals).
- **Fix:** `evaluate_suite(full_horizon=True)` is the new default, and periodic evals pass
  `horizon = max(H, max_horizon)`.
- For seed 0, `last.pt` = `best.pt` = 0.843.
- **Init variance, `last.pt` versus `last.pt`:**

| seed | GIFT `_fh` | short | med | long | WQL | RW (128/512/1024) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.843 | 0.811 | 0.868 | 0.907 | 0.591 | 1.02 / 1.01 / 1.04 |
| 1 | 0.853 | 0.823 | 0.880 | 0.908 | 0.600 | 1.03 / 1.02 / 1.05 |
| 2 | 0.870 | 0.831 | 0.908 | 0.940 | 0.602 | 1.03 / 1.02 / 1.02 |
| **mean ± std** | **0.855 ± 0.014** | 0.822 | 0.885 | 0.918 | 0.598 | |

- **Seed 0 was a lucky draw.** The honest reference for v6 is 0.855 ± 0.014, with only 3 seeds and
  init alone. A difference measured on a single seed must therefore exceed about 0.03 (2σ) to be
  credible. Otherwise, several seeds per variant are needed, or paired per-config comparisons.
- Read this way, v4 / v5 / v6 / v7 / v7b (0.841 to 0.871, one seed each) are **all within noise**. No
  conclusion from runs v4 to v7b is solid.
- Milestone 1 (< 0.85) is not robustly reached: only the mean counts.
- **The paired per-config test does not replace seeds.** `scripts/analyze_gift.py --compare`
  (bootstrap over the 97 configs), calibrated on three seeds of the same recipe:
  - seed 1 versus seed 0: 1.011 [1.002, 1.023];
  - seed 2 versus seed 0: 1.032 [1.019, 1.047];
  - seed 2 versus seed 1: 1.020 [1.010, 1.031].

  The intervals exclude 1 although the recipe is identical. Init noise is a global shift of the
  model, and the per-config bootstrap does not see it.
- **Protocol adopted:** at least 2 seeds per variant, and compare means. With σ ≈ 0.014 per run, the
  standard error of a difference between two 2-seed means is about 0.014: a gap of at least 0.03 is
  needed to conclude.

### Phase 1 — normalizations N1 to N4
- Normalizations are done **on the model side** (`ModelConfig.normalization`, presets `e0_n1` to
  `e0_n4`). The batch arrives normalized by median/MAD, then the model renormalizes each series from
  its visible history: `u = T((z − m) / s)`.
  - An affine renormalization of an affine normalization is exactly equivalent to applying that
    normalization to the raw series.
  - The pinball loss is computed in model space (`quantiles_model`), then `sinh` and the inverse
    affine map bring the quantiles back to eval space. T is monotonic, so quantiles commute with T.
  - N1 = median/MAD + asinh · N2 = mean/std · N3 = mean/std + asinh · N4 = last value /
    mean |Δx|.
  - Anchoring kept: the median is the last observed value in model space.
- Tests (`tests/models/test_jepa.py`):
  - monotonicity, finite outputs, no leakage from the future;
  - affine equivariance (N2, N4);
  - anchoring, round trip between spaces;
  - presets differ from E0 only by the normalization (same number of parameters).
- Local 300-step smoke test: finite loss for the four variants. For N4, loss and gradient norm are
  higher (long targets in step units): to watch.

**Results** (train_v6, 4M episodes, Nebius L40S, GIFT `_fh` + sym, `best.pt` chosen with the fixed
periodic eval):

| variant | seed 0 | seed 1 | mean | short | med | long | WQL | RW (128/512/1024, seed 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v6 (median/MAD), 3 seeds | 0.843 | 0.853 | 0.855 ± 0.014 | 0.822 | 0.885 | 0.918 | 0.598 | 1.02 / 1.01 / 1.04 |
| N1 MAD + asinh | 0.820 | 0.820 | 0.820 | 0.782 | 0.860 | 0.885 | 0.565 | 1.02 / 1.02 / 1.04 |
| N2 mean/std | 0.820 | 0.817 | 0.819 | 0.789 | 0.838 | 0.883 | 0.574 | 1.02 / 1.03 / 1.05 |
| **N3 mean/std + asinh** | **0.796** | **0.796** | **0.796** | **0.768** | **0.815** | **0.854** | **0.556** | 1.03 / 1.03 / 1.05 |
| N4 last value / mean \|Δx\| | 0.936 | — | 0.936 | 0.899 | 0.978 | 0.995 | 0.640 | 1.03 / 1.02 / 1.03 |

(The v6 seed 1 column gives seed 1; seed 2 = 0.870.)

- **N3 = 0.796 on both seeds**: this is **below the main roadmap target (< 0.800)**, with 4.25M
  parameters and 4M episodes.
  - Gain of 0.059 over the v6 mean, on all three horizons at once. The gain is clearly larger than
    seed noise.
  - 15 configs out of 97 remain worse than Seasonal Naive (24 for v6).
- **asinh and mean/std add up:** each brings about 0.035, and N3 about 0.06. asinh mostly helps short
  horizons and WQL, mean/std mostly medium horizons.
- **Normalized models are much more stable across seeds:** the seed gap is 0.000 to 0.003, versus
  0.027 for v6. Compressing extreme targets makes optimization more reproducible.
- **N4 is rejected** (0.936, about 6σ worse). In |Δx| units, long-horizon targets explode and
  dominate the loss. Seed 1 was not launched to save the run.
- Worst remaining configs for N3, by share of the gap with Timestral-5M: bizitobs_l2c/5T/long,
  solar/10T/short, ett2/W/short, m4_hourly/H/short, bizitobs_l2c/5T/medium and
  jena_weather/H/long.
- **New reference: tsfm (0.796).** Later phases (data, horizon sampling, etc.) start from this
  preset.

### Phase 2/3 — H1 (short horizons) and G9 (SARIMA-2)
Both experiments start from the `tsfm` reference and each change a single variable.

- **H1** (`configs/train_h1.yaml`, roadmap §8.1): train_v6 with horizons drawn uniformly in ranges
  `{1-16: .15, 17-32: .20, 33-64: .20, 65-128: .15, 129-256: .10, 257-512: .08, 513-1024: .12}`.
  55 % of horizons are ≤ 64, versus 0 % ≤ 16 and 22 % ≤ 48 in v6.
  - Support for `"lo-hi"` ranges was added to `dataset._draw`. With fixed keys the random stream is
    preserved: train_v6 episodes are bit-for-bit identical (checked by hash).
  - Only the task distribution changes, not the loss weighting.
- **G9** (`src/tsfm/data/generators/sarima.py`, `configs/train_g9.yaml`, roadmap §7.2):
  - **Base:** normalized ARIMA(p,d,q) part + g × stochastic seasonality of period s
    (g ~ log-U(0.3, 5)).
    - D = 1: seasonal random walk with innovations smoothed along the cycle, from a smooth profile.
      The pattern drifts.
    - D = 0: seasonal AR/MA around the profile.
  - **SARIMA-2 compositions:** additive or multiplicative, with a second period. Gaussian, Student-t,
    Laplace or skewed innovations.
  - This is our own parameterization, inspired by SarSim: the paper was not reproduced.
  - **First version rejected before any training:** a pure SARIMA with D = 1 makes each phase an
    independent random walk. The result is growing noise with no visible season (seen on plots).
  - **Audit §7.7:** 1,300 records/s, 100 % finite values, max |z| of the normalized future median
    3.1 / p95 7.8 / p99 10.9 (lowest of the families; regime_sde has a p99 of 71).
  - **Mix:** 10 % SARIMA, taken proportionally from the unprotected families (trend_seasonal,
    complex_periodic, GP, events, composite: 0.47 → 0.37). AR, SDE and calendar unchanged.
- 300-step smoke tests with N3: finite loss, about 800 ep/s locally.

**Results** (tsfm, 4M episodes, Nebius L40S, GIFT `_fh` + sym):

| run | seed 0 | seed 1 | short | med | long | WQL | RW (128/512/1024, seed 0) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N3 (reference, train_v6) | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 1.03 / 1.03 / 1.05 | — |
| N3 + H1 (short horizons) | 0.809 | 0.809 | 0.771 | 0.841 | 0.885 | 0.563 | 1.01 / 1.01 / 1.01 | **rejected** |
| N3 + G9 (SARIMA 10 %) | 0.797 | 0.796 | 0.762 | 0.826 | 0.865 | 0.560 | 1.03 / 1.04 / 1.06 | **neutral** |

- **H1 is rejected** (+0.013 on both seeds, while N3 noise is 0.001).
  - Even short horizons gain almost nothing (0.771 versus 0.768). Medium and long degrade clearly.
  - The RW probe moves to 1.01: 1-step prediction is better learned, but this does not show on GIFT.
  - Hypothesis: with the loss averaged per series, short tasks provide less supervision per episode,
    and the model learns less long-term structure.
  - This is the third failure of an "emphasize short horizons" approach (1/h, 1/√h, then H1). The
    short-horizon deficit does not come from a lack of short supervision.
- **G9 is neutral** (0.797 / 0.796).
  - It gains a little on short horizons (0.762 versus 0.768) and loses on medium/long
    (0.826 / 0.865 versus 0.815 / 0.854). The two effects cancel out.
  - The medium/long loss probably comes from the 10 % removed from the other families
    (trend_seasonal, complex_periodic, GP).
  - The generator is kept in the code (tested, disabled by default). A 5 % mix, or one taken from
    other families, remains to be tested if there is a precise hypothesis.

### Phase 5 — long-context post-training (roadmap §10)
- **Code:**
  - `TrainConfig.init_from`: restarts from a checkpoint's weights (the model config must be
    identical), with a fresh optimizer and schedule;
  - `configs/train_long.yaml`: train_v6 with contexts `{32-512: .30, 513-2048: .40,
    2049-4096: .20, 4097-8192: .10}`, drawn uniformly within each range;
  - `sequence.bucket_contexts_per_batch`: each batch draws a single bucket, with the same marginal
    law. Padding is reduced about 3× and throughput doubled;
  - runner: variables `INIT`, `LR`, `WARMUP`, `MAXCTX`.
- **Recipe:** start from `tsfm` (best.pt of each seed), 1M episodes (15,625 steps), LR 3e-4,
  warmup 200. About 1,900 ep/s on L40S, about 9 min per run.
- **N3 without post-training, evaluated at context 4096: 1.081.** The model cannot exploit a context
  it has never seen.
- **Control:** same post-training on train_v6 (contexts ≤ 2048), to separate the "more budget" effect
  from the "long contexts" effect.

| GIFT `_fh` + sym | seed 0 | seed 1 | mean | short | med | long | WQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| N3 (ctx 2048) | 0.796 | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 |
| control: + 1M ep. ctx ≤ 2048 (eval ctx 2048) | 0.793 | 0.797 | 0.795 | 0.766 | 0.815 | 0.853 | 0.554 |
| **+ 1M ep. long contexts, eval ctx 2048** | 0.792 | 0.787 | **0.790** | 0.765 | 0.807 | 0.842 | — |
| + 1M ep. long contexts, eval ctx 4096 | 0.791 | 0.787 | 0.789 | 0.766 | 0.805 | 0.838 | — |
| + 1M ep. long contexts, eval ctx 8192 | 0.792 | 0.788 | 0.790 | 0.769 | 0.802 | 0.837 | 0.553 |
| + long contexts, adapted ctx (short 2048, med/long 8192) | 0.790 | 0.785 | 0.7875 | 0.765 | 0.802 | 0.837 | 0.551 |

- **Extra budget alone (control) brings nothing**: 0.795 versus 0.796.
- **Training on long series brings about 0.005**, on both seeds. The gain is concentrated on medium
  and long (about −0.01 / −0.015), and it exists **even when evaluating at context 2048**. Seeing
  long series improves the model beyond access to a long context at inference.
- Evaluating at context 4096 or 8192 brings a little more on medium and long, but costs a little on
  short.
  - Adapting the context to the horizon gives 0.7875. But this rule was chosen by looking at GIFT
    (risk of overfitting the benchmark): it must be validated on synthetic suites before being
    adopted.
- **New reference: `tsfm` + long post-training** (`runs/tsfm_long*`), 0.790 at context 2048 or 8192.

### §13 — capability validation suite (holdout_v2)
- `configs/holdout_v2.yaml` defines 12 frozen suites, each in a `val_ood/v2_*` namespace (seeds
  disjoint from training and holdout_v1). Base: train_v6 priors, augmentations off (except
  heavy_tailed). The suites:
  - `random_walk`, `ar`, `seasonal`, `multi_seasonal`, `regime_shift`, `intermittent`;
  - `heavy_tailed` (jumps, outliers);
  - `short_context` (16-64), `short_horizon` (1-16);
  - `long_context` (4096-8192), `long_horizon` (720-1024);
  - `external` (SARIMA G9, a family absent from the training mix).
- `scripts/eval_suites.py`: median MASE per suite, compared with the baselines, plus [q0.1, q0.9]
  coverage. Aggregate: geometric mean over suites of MASE / seasonal naive MASE. Single pass,
  full-horizon. Option `--max-context` (history truncation in `evaluate_suite`).
- **References:**

| suite | snaive | best baseline | v6 | N3 | post control | N3 + long (ctx 2048) | N3 + long (ctx 8192) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 1.009 | 0.735 | 0.747 | 0.739 | 0.741 | 0.742 | 0.742 |
| external (SARIMA) | 1.496 | 1.202 | 1.109 | 0.993 | 0.981 | 0.974 | 0.974 |
| heavy_tailed | 2.199 | 1.649 | 1.617 | 1.537 | 1.537 | 1.562 | 1.562 |
| intermittent | 1.024 | 0.780 | 0.754 | 0.751 | 0.744 | 0.742 | 0.742 |
| long_context | 2.455 | 2.034 | 2.835 | 3.221 | 2.796 | **1.000** | 1.045 |
| long_horizon | 2.922 | 2.316 | 1.778 | 1.652 | 1.608 | 1.560 | 1.560 |
| multi_seasonal | 1.723 | 1.353 | 0.869 | 0.829 | 0.813 | 0.805 | 0.805 |
| random_walk | 5.583 | 4.509 | 5.406 | 5.347 | 5.386 | 5.447 | 5.447 |
| regime_shift | 4.210 | 3.237 | 3.745 | 3.888 | 3.826 | 3.848 | 3.848 |
| seasonal | 1.984 | 1.608 | 1.079 | 0.933 | 0.883 | 0.882 | 0.882 |
| short_context | 1.663 | 1.328 | 1.379 | 1.330 | 1.297 | 1.312 | 1.312 |
| short_horizon | 1.176 | 0.867 | 0.937 | 0.868 | 0.855 | 0.862 | 0.862 |
| **aggregate** | 1.000 | | 0.752 | 0.727 | 0.708 | **0.650** | 0.653 |

(Seed 0 for each model. Truncation only affects `long_context`, since the other suites have
L ≤ 2048.)

- **The v2 aggregate ranks models like GIFT** (v6 > N3 > control > N3 + long). The suite can
  therefore drive decisions without touching GIFT.
- **The adaptive context rule is not validated.** On `long_context` (horizons 96-720), N3 + long
  scores 1.000 at context 2048 versus 1.045 at 8192, while GIFT favored 8192 for medium/long. It is
  not adopted: context 2048 remains the default.
- N3 without post-training collapses on histories of 4096 to 8192 points (3.22). Long post-training
  brings it down to 1.00, twice as good as the best baseline.
- **Weaknesses revealed:**
  - on `random_walk` and `regime_shift`, all models do worse than the best baseline (naive) in
    multi-step: 5.4 versus 4.5, and 3.8 versus 3.2;
  - `short_context` is at baseline level;
  - coverage stays close to 80 % everywhere, except `long_context` for models without post-training
    (50 to 67 %).

### Phase 2 — generators G10 to G13 (roadmap §7.3 to 7.6, Nebius preemptible L40S, 2026-11-27)
- **Generators** (`src/tsfm/data/generators/`):
  - G10 `causal.py`: causal graphs;
  - G11 `nonstationary_sde.py`: SDEs with time-varying parameters;
  - G12 `rhythms.py`: stochastic rhythms;
  - G13 `statistical.py`: ETS, state space, Croston.
- **Mix** (`configs/train_g10..g13.yaml`): same scheme as G9. Each generator takes 10 %, removed
  proportionally from the unprotected families (0.47 → 0.37).
- **Recipe:** tsfm, 4M episodes, 2 seeds per generator, without long post-training. The comparison is
  therefore with N3, not N3 + long.

| run | seed 0 | seed 1 | mean | short | med | long | WQL | v2 (s0 / s1) | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| N3 (reference) | 0.796 | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 0.727 / — | — |
| N3 + G10 (causal) | 0.808 | 0.807 | 0.808 | 0.777 | 0.827 | 0.872 | 0.563 | 0.715 / 0.701 | **rejected** |
| N3 + G11 (non-stationary SDEs) | 0.812 | 0.808 | 0.810 | 0.784 | 0.825 | 0.866 | 0.567 | 0.695 / 0.728 | **rejected** |
| N3 + G12 (rhythms) | 0.795 | 0.807 | 0.801 | 0.771 | 0.819 | 0.865 | 0.558 | 0.721 / 0.696 | neutral to negative |
| N3 + G13 (ETS / Croston) | 0.806 | 0.804 | 0.805 | 0.772 | 0.830 | 0.871 | 0.563 | 0.707 / 0.720 | **rejected** |

(short / med / long and WQL: mean of the 2 seeds.)

- **On GIFT, none of the four generators helps.** G10, G11 and G13 lose about 0.01 on both seeds,
  while N3 has a seed gap of 0.001. G12 matches N3 on seed 0, but not on seed 1 (0.807).
  - As with G9, medium and long lose the most. The cost probably comes from the 10 % removed from
    trend_seasonal, complex_periodic and GP.
  - G12 shows that the seed gap can reach 0.012 as soon as the mix changes: the 0.001 gap measured on
    N3 does not apply to all recipes.
- **No targeted gain on holdout_v2 either.** G11 does not do better on `regime_shift` (3.96 / 3.82
  versus 3.89), and degrades `seasonal` (1.00 versus 0.93). G10 does not do better on `external`
  (1.00 versus 0.99).
- **The v2 aggregate is noisy on models without post-training.** Depending on the seed,
  `long_context` ranges from 1.45 to 2.82 for the same recipe, and it drives the aggregate. For these
  models, read the aggregate without `long_context`, or with several seeds.
- The four generators were removed from the code in the 2026-11-29 cleanup (tag `pre-cleanup`).

---

## 4. December campaign: from 0.790 to 0.767

Decision rules written before the results. "R": paired ratio of median MASE over the 12 synthetic
suites (< 1 = better). "dev": GIFT windows just before test; "test": official GIFT-Eval. Protocol
and limits: [evaluation.md](../../docs/evaluation.md).

| no. | question | result | decision |
|---|---|---|---|
| 00 | Re-run of the lost architecture runs | causal encoder: R = 1.029 | rejected |
| 01 | Multi-origin supervision | R = 1.003 | rejected |
| 02 | Depth 8 + 4 blocks (5.58M) | R = 0.999 | rejected |
| 03 | Two-resolution encoder | R = 1.029 | rejected |
| 04 | Persistence prior on level shocks | R = 1.001 | rejected |
| 05 | Analysis of the gap with Timestral-5M (no training) | 12 % gap, spread over all horizons | — |
| 06 | Periods seen only once | targeted suites −21 %, R = 1.012 | inconclusive |
| 06b | Weekly calendar only | synthetic gain, GIFT 1.0007 × control | not kept |
| 07 | Distillation of a two-seed ensemble | ensemble only −1 %, below the 2 % threshold | not launched |
| 08 | External generators (Tafsut, CauKer) | 50 % CauKer: test 0.788 → **0.778**; Tafsut clearly worse | **CauKer kept** |
| 09 | Horizon ≤ 2 × context | test 0.778 → **0.772** (neutral under the rule, threshold 0.770) | base of later cycles |
| 10 | Inference context, objective before asinh, more long contexts | context **4096** kept; both training variants rejected or unconfirmed | context 4096 |
| 11 | `calendar_seasonal` 10 % → 25 % (arm B) | test **0.767** versus 0.772 for the control | **kept: final model** |
| 12 | Substitutions around mix B | no variant passes | B kept |
| 13 | Calendar diagnosis: without 10S, pattern drift (M, V) | none beats B; evaluator validated against GluonTS on 97/97 configs | B kept |
| 14 | Context ensembles at inference | no rule passes | B kept |
| 15 | Past covariates (fusion module) | information present (47 / 97 configs) but not exploited by the prototype | no campaign |
| 16 | Where does B lose? Audit of the dev split | **leak found** in `dev` (65 / 96 configs), replaced by `dev_clean`; 25 % seasonal correction at inference: 0.770 → 0.757 on dev | tested on dev only |
| 17 | Seasonal weight learned per patch | worse than the fixed weight | rejected |
| 18 | Seasonal weight per window | better MASE, worse WQL, below threshold | rejected |
| 19 | Learned linear shift on the head | plan written, no result | unfinished |

### Later trials (unversioned code, `dev_clean` scores)

| date | trial | result (rel. MASE, B = reference) |
|---|---|---|
| 2026-12-18 | Jointly trained seasonal memory | 0.765 versus 0.764: no gain |
| 2026-12-19 | Pilot of larger architectures (27M to 30M, reduced budget) | all worse than a control with the same budget |
| 2026-12-19 | 6M episodes, 4.25M and 9.79M parameters | 0.759 and 0.755 versus 0.752 for B: neither beats B |

The seasonal correction of no. 16 is the clearest unconfirmed gain: it remains to be measured on the
test split before entering the model.

### End of the architecture runs and roadmap coverage

The 13 architecture runs launched on 2026-11-27 (patches of 8 / 32, gated attention, mixed anchoring,
dense supervision) were lost with their VMs before being retrieved; none brought a gain (no. 00).

---

## 5. Lessons (as of 2026-11-29)

1. **Level anchoring = the number 1 factor on short horizons.** What breaks it: bf16, future tokens
   without explicit anchoring, and any reduction of the sde/AR share. The median anchored on the last
   value (JEPA) repairs it.
2. **The data distribution matters more than volume**: 4M → 30M episodes only gains 0.004. Gains come
   from targeted generators (calendar, 10S trapezoid).
3. **JEPA (E1) helps the synthetic suites but hurts transfer to GIFT.**
4. **Loss weightings (1/h, 1/√h, naive-scale) and TiRex augmentations never helped.**
5. **Run-to-run noise not measured.** The RW probe varies from 1.19 to 1.61 between neighboring runs.
   The repeat of v6 with seed 1, meant to measure it, was never retrieved. The Nebius VM was stopped,
   and was deleted with its disk on 2026-11-26.
6. The gap with Timestral-5M (0.705) remains to be closed. About 63 % of it comes from short
   horizons, and the worst frequencies are 10S, 5T, 10T, 15T and H.

---

## 6. Late-December V2 → V4 campaign (2026-12-23 to 2026-12-26)

**Strict evaluation discipline:** Every architecture, prior, and training decision in this campaign
was selected exclusively on `dev_clean` (96 configs, 247,343 instances — zero overlap with test
windows across all terms and frequencies) and frozen synthetic suites (`holdout_v1`). The official
97-config GIFT-Eval `test` split was kept untouched throughout development and evaluated **once**
at the end on the two selected champions.

### 6.1 Key engineering & modeling changes

1. **Safe fp32-guarded `bf16` mixed precision (`--amp-bf16`)**: Keeps per-series stats, `asinh`,
   last-value anchor, quantile head, `sinh`, and pinball loss strictly in `fp32` while running the
   Transformer blocks in `bf16` (~2.6× throughput on L40S with RW 1-step ratios `0.99–1.01`, fixing
   the V1 `bf16` anchoring collapse).
2. **`AsymmetricBlock` unified stack + strict `K`-invariance (`tsfm_v2` / `v3` / `v4`)**: Context
   patches attend bidirectionally over history only; future queries cross-attend to context and
   causally over earlier future queries. Eliminates the `--full-horizon` train/eval mismatch.
3. **21-quantile grid (`QUANTILES_21`), `dual_scale` (global + recent 256-step window), causal seam
   conv (`kernel=5`), hybrid linear+asinh pinball loss (`0.15`), EMA (`0.999`), and `clip0`
   non-negative inference**: `clip0` (clipping forecasts to `≥ 0` when visible history `min ≥ 0`)
   won 54–57 configs with **0 regressions** across every run.
4. **Finer `patch_size=8` + balanced CauKer + Stage-1 context bucketing (`tsfm_v3`, 7.90M)**:
   `patch=8` cleanly divides daily/weekly periods (`24, 48, 96, 144, 168, 288, 360, 2016`), and
   `period_mode="balanced"` preserves short periods (`4..60`) alongside long calendar cycles.
5. **Zero-init gated `GroupAttention` (`tsfm_v3_mv`, 9.21M, Phase B)**: LayerScale zero-init vector
   gates across variates at blocks `1, 3, 5, 7, 9`, preserving bit-for-bit univariate equivalence at
   step 0 (`max_abs_diff = 4.77e-7`). Helped short-horizon correlated datasets (`jena_weather/D -7.3 %`,
   `ett2/H -3.0 %`, `bizitobs_app/10S/med -2.5 %`) but slightly blurred medium/long trajectories,
   leaving overall `mv` vs `uni` nearly neutral (`0.72530` vs `0.72535`). Most of Phase B's `-0.0086`
   gain came from richer synthetic priors (`factor_group` thermal EMA, `var_seasonal`, `solar` boost)
   and longer training.
6. **`tsfm_v4` (15.78M, 12L×10H, `d=320`, `diff_channel`) + short-context starvation fix**:
   - Adding a normalized first-difference velocity channel ($du_t = u_t - u_{t-1}$) boosted `10S`
     trapezoids by `-5.2 %`.
   - Restoring an explicit `"32-128": 0.16` bucket in Stages 2–3 (previously diluted to 5 % inside
     `"32-512": 0.25`) recovered `M` (`-5.4 %`), `Q` (`-3.1 %`), `saugeen` (`-7.0 %`), and
     `us_births` (`-4.8 %`).
   - Evaluating at the trained `max_context=8192` instead of `4096` gave a free `-0.002` MASE gain.
7. **Family-balanced `Salesforce/GiftEvalPretrain` zero-shot hybrid (`V4 Hybrid Stage 1 & 2`)**:
   - First hybrid prototype (`v3_hybrid`) only moved MASE by `-0.0007` because `cmip6_*` (32 yearly
     folders) and `era5_*` (30 yearly folders) accidentally hijacked **74.9 %** of real draws.
   - Collapsing yearly folders via `corpus_family()` and weighting families by $n^{0.25}$ dropped
     `cmip6 + era5` to **2.0–2.5 %**, unlocking 83 diverse real-world families (`378,416` series,
     `1.46B` points, memory-mapped `5.58 GB` packed). Adding `30 %` multi-scale temporal decimation
     (`2×/3×/4×/6×`) + `REAL_MIX=0.60` broke `< 0.70` on `dev_clean` (`0.69863` MASE / `0.55222` WQL).

### 6.2 Development progression on `dev_clean` (96 configs, 247,343 instances, 1 seed)

| run | model | params | training data | ctx | rel. MASE | short | med | long | rel. WQL | > 1.0 | RW probe |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 (ref) | `tsfm` | 4.25M | 100 % synth | 4096 | 0.77027 | 0.7530 | 0.7774 | 0.8091 | 0.61090 | 12/96 | — |
| v2_full | `tsfm_v2` | 5.71M | 100 % synth (6M) | 4096 | 0.75949 | 0.7501 | 0.7532 | 0.7885 | 0.60501 | 10/96 | 1.05/1.05/1.06 |
| Phase A | `tsfm_v3` | 7.90M | 100 % synth (12M) | 4096 | 0.73393 | 0.7246 | 0.7300 | 0.7627 | 0.58445 | 8/96 | 0.99/1.01/1.00 |
| Phase B | `tsfm_v3_mv` | 9.21M | 100 % synth (+1.2M mv) | 8192 | 0.72327 | 0.7165 | 0.7182 | 0.7462 | 0.57680 | 7/96 | 1.00/1.01/1.00 |
| Opt B (unbal.) | `tsfm_v3_mv` | 9.21M | 50/50 (75 % climate) | 8192 | 0.72261 | 0.7143 | 0.7174 | 0.7499 | 0.57141 | 7/96 | 0.99/1.01/1.00 |
| V4 Synth | `tsfm_v4` | 15.78M | 100 % synth (18M) | 8192 | 0.71991 | 0.7101 | 0.7114 | 0.7547 | 0.57667 | 5/96 | 0.99/1.00/0.99 |
| **V4 Synth Long+** | **`tsfm_v4`** | **15.78M** | **100 % synth (+2.5M)** | **8192** | **0.71834** | 0.7098 | 0.7098 | 0.7498 | **0.57328** | **4/96** | 0.99/1.00/0.99 |
| V4 Hybrid S1 | `tsfm_v4` | 15.78M | 50 % synth / 50 % pretrain | 8192 | 0.70257 | 0.6934 | 0.6913 | 0.7385 | 0.55653 | 3/96 | 0.99/1.00/0.99 |
| **V4 Hybrid S2** | **`tsfm_v4`** | **15.78M** | **40 % synth / 60 % pretrain** | **8192** | **0.69863** | **0.6882** | **0.6902** | **0.7350** | **0.55222** | **3/96** | 1.00/1.00/0.99 |

### 6.3 Final official GIFT-Eval `test` evaluation (97 configs, 371,330 instances)

Single evaluation of the two champions selected on `dev_clean` (`--max-context 8192 --clip-nonnegative`,
`symmetric=True`), reports archived in `reports/gift_eval/tsfm_v4_{hybrid_s2,synth_long}_test.{csv,md}`:

| model (`zero-shot`) | params | rel. MASE (`all`) | short | medium | long | rel. WQL (`all`) | short WQL | med WQL | long WQL | > 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Timestral-28M` (official) | 28M | 0.6780 | 0.6524 | 0.7006 | 0.7253 | 0.4610 | 0.4781 | 0.4370 | 0.4422 | — |
| `Timestral-5M` (official) | 5M | 0.7049 | 0.6734 | 0.7375 | 0.7594 | 0.4789 | 0.4935 | 0.4618 | 0.4589 | 3/97 |
| **`TSFM v4 Hybrid S2` (ours)** | **15.78M** | **0.7064** | 0.6893 | **0.7153** | **0.7438** | **0.4845** | 0.5061 | **0.4565** | **0.4585** | **2/97** |
| **`TSFM v4 Synth Long+` (ours, 100 % synth)** | **15.78M** | **0.7372** | 0.7242 | 0.7378 | 0.7717 | **0.5078** | 0.5311 | 0.4772 | 0.4804 | **5/97** |
| `tsfm` B (previous baseline, 100 % synth) | 4.25M | 0.767 | — | — | — | — | — | — | — | — |
| `chronos_bolt_small` (official) | 48M | 0.8221 | 0.7416 | 0.9200 | 0.9623 | 0.5767 | 0.5432 | 0.6304 | 0.6172 | — |

**Key takeaways & caveats:**
- **Pure synthetic (`0.7372` MASE / `0.5078` WQL):** improves `-0.030` MASE (`-3.9 %`) over baseline B
  and beats `chronos_bolt_small` (48M real-data) by `-10.3 %` MASE and `-11.9 %` WQL.
- **Zero-shot hybrid (`0.7064` MASE / `0.4845` WQL):** improves `-0.061` MASE (`-7.9 %`) over B,
  matches `Timestral-5M` overall (`+0.0015` MASE), beats `Timestral-5M` on medium (`-3.0 %`), long
  (`-2.1 %`), multivariate (`0.7176` vs `0.7201`), `Web/CloudOps` (`-3.5 %`, `10S -18.0 %`),
  `Transport` (`-1.1 %`), and `Econ/Fin` (`-0.8 %`), with only **2/97** configs above `1.0`
  (`us_births/M/short`, `ett1/H/long`).
- **Remaining gap vs `Timestral-5M`:** concentrated on ultra-short low-frequency `short` horizons
  (`Healthcare +11.9 %`, `M +7.6 %`) where `patch_size=8` is coarse on short monthly contexts.
- **Methodological notes:** single seed per model; `tsfm_v4` (15.78M) is ~3× larger than
  `Timestral-5M`; `GiftEvalPretrain` non-overlap relies on Salesforce's official decontamination
  and family-name verification (value-level deduplication was not independently re-run). The `test`
  split has now been consulted and serves as a final reporting milestone.

## 7. After V4 Hybrid S2 (2026-12-26 to 2026-12-30)

All scores are `dev_clean` (96 configs) and fev-bench, one seed. None of these models was run on
`test`.

| campaign | model | what changed | `dev_clean` MASE / WQL | fev-bench rel. SQL, 100 / 61 tasks | verdict |
|---|---|---|---|---|---|
| V5 pilot | 10.1M | causal DHF, multivariate | 0.72137 / 0.57000 | — | behind V4 Hybrid S2 |
| V5 full | 10.13M | three stages, 5.65 GB packed corpus | 0.70623 / 0.55915 | 0.5726 / 0.5520 | behind V4 Hybrid S2; multivariate grouping and last stage gain about 0.2 % |
| V4 Hybrid S3 | 15.78M | 4M more episodes, 24 GB packed corpus, ctx 16384 | 0.69093 / 0.54860 | 0.5561 / 0.5358 | best so far |
| V6 pilot | 10M class | multi-patch, multivariate | 0.71741 / 0.56918 (univariate, ctx 32k) | 0.5925 / 0.5748 (no covariates) | behind V4 Hybrid S3; multivariate grouping gains nothing |
| V6.1 synth | 9.99M | pure univariate, 12 layers, smart multi-patch | 0.71731 / 0.57555 | 0.5960 / 0.5732 | matches V4 Synth Long+ with 37 % fewer parameters |
| V6.1 hybrid S3 | 9.99M | 43 GB packed corpus, 83 families | 0.69285 / 0.54873 | 0.5603 / 0.5389 | just behind V4 Hybrid S3; better on medium and long |

- **V6 pilot covariates.** On the 30 fev-bench tasks with known future covariates, using them moves
  the mean from 0.6036 to 0.5971 (16 tasks better, 14 worse).
- **Corpus size.** The download caps per family, not the global cap, set the corpus size: requested
  sizes were not reached in V5 and V4 Hybrid S3.

### 7.1 V7-10M (in progress, no score)

`tsfm_v7_10m`: 9,981,918 parameters, 12 layers, 41 quantiles, patches 4/8/16, four stages (15M
synthetic, then 30M, 15M and 5M hybrid episodes). The packed corpus for this run holds 90 families,
2,164,432 series and 13.82B points (51.5 GB), about 9 % of draws from climate families. One
whitelisted Chronos family (`ushcn_daily`) produced no series.

