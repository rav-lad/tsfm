# Generator comparison: our baseline vs Tafsut vs CauKer

Baseline = `configs/train_v6.yaml` (the prior of `tsfm` / `tsfm_long`, GIFT rel. MASE 0.796 / 0.790).
Code: `src/tsfm/data/generators/` (baseline G1-G8, `tafsut.py`, `cauker.py`).

## 1. Mechanisms

| mechanism | baseline (train_v6) | Tafsut (official preset, vendored) | CauKer (paper + official code) |
|---|---|---|---|
| **Paradigm** | mixture of 8 independent families + one composite family | one compositional program per series, 24 preset components that switch stages on/off | GP roots propagated through a random nonlinear SCM |
| **Mixture** | trend_seasonal 10 %, complex_periodic 10 %, GP 8 %, AR 13 %, regime SDE 20 %, events/counts 9 %, composite 10 %, calendar 20 % | regular recurrence 38 %, intermittent counts 15 %, hard-zero periodic 6.7 %, 13 structural components 1.4-3 % each, canonical laws 5 % | single family |
| **Seasonality** | sin / harmonics (G1), 7 waveforms with FM (G2), nested calendar cycles with realistic intraday profiles (G8), periodic GP kernels; periods: 50 % calendar integers, 50 % ratio of context | multiscale carriers (sine, square, triangle, sawtooth, atomic shapes), latent calendar templates, near-context cycles, phase-elastic FM | ExpSineSquared kernels at 21 fixed calendar periods in steps (4 … 730) |
| **Trend** | linear / damped / polynomial (G1), random walks (G4), drift regimes (G5) | 10 trend types incl. logistic, piecewise, finite-level, mean-reverting, damped slope; trend state space | linear / exponential mean functions, DotProduct kernels |
| **Stochastic dynamics** | AR(p) via PACF, ARMA, RW, near unit root (G4); OU regimes, stochastic vol, jump diffusion, regime GBM (G5) | ARMA + seasonal recursion, GARCH-type and smooth conditional variance, fractional (long-memory) filter, hidden drivers | GP only (RBF, RQ, White); no recursion |
| **Regimes / breaks** | Markov regimes (G5), level shifts (G6) | changepoints in level, slope, amplitude, variance; Markov / semi-Markov regimes | none (only via `mod` / ReLU nonlinearities) |
| **Events / intermittency / counts** | zero-inflated Poisson / NB, count process, spikes, promotions (G6, 9 %) | Bernoulli-Gamma demand, Poisson / NB / ZI counts, Hawkes and self-correcting arrivals, activity gates, pulses, counters, renewal (≈ 30 % of mass) | sparse anomaly mean (1-5 spikes) |
| **Composition** | G7: additive, modulated, heteroscedastic, level-dependent noise, time warp of 2-3 base families, + saturation / soft-clip / softplus / signed power / local clip | ordered pipeline: carrier → calendar / driver / envelope → trend + events → residual dynamics → intermittency / counts / regimes → observation; carriers additive, multiplicative or suppressive | kernel algebra (+, ×, up to 7 kernels) and SCM nonlinear mixing of 1-6 GP paths (linear, ReLU, sigmoid, sin, mod, leaky ReLU) |
| **Causal / cross-variable** | none in train_v6 (multivariate stage disabled, rejected in v0) | covariate generator (8 relationship families), not used: univariate target only | SCM over latent nodes; one node observed |
| **Observation model** | SNR regimes with Gaussian / Student / AR(1) noise; augmentations (p = 0.45: scale, offset, sign flip, noise, outliers) | Gaussian / Student / Laplace / skew-normal / correlated / heteroscedastic noise, bias, baseline wander, gain drift, spikes, saturation, quantization, censoring, stuck values, timing jitter, rounding, missing values | none |
| **Missing values** | episode-level mask: 70 % complete, 20 % sparse, 10 % block | NaN gaps inside the generator (we fill them by interpolation; then our mask applies) | none |
| **Length priors** | relative to the context (periods, cycles); time in units of L (G1, G3) | relative to the context `C` (cycles, gaps, calibration on the context only) | fixed steps (periods), RBF scale in 512-step units |
| **Normalization** | model-side mean/std + asinh (N3) | same (Tafsut uses asinh((v - mu)/s)) | none |
| **Online / offline** | online in DataLoader workers, per-sample seeds | online into a replayed mmap bank (20-50 % freshness) | offline dataset (CauKer2M on HF) |
| **Reproducibility** | `(seed, split, sample_id, stream)` | `SeedSequence(seed, generation, component)` + row index | `np.random.seed` global |

## 2. What is already covered, what is new

| idea | status in our code | new? |
|---|---|---|
| KernelSynth GP composition | G3 (own bank, periods from our sampler) | no — but the KernelSynth bank itself (fixed calendar periods, DotProduct, Constant, White levels) differs |
| GP + mean functions (trend × GP) | not combined | **yes** (CauKer) |
| Nonlinear SCM of GP paths | G10 was a temporal causal generator (AR / RW / sine roots, lags, self-loops), rejected (0.808 vs 0.796) | **yes, different mechanism** |
| Long memory (fractional filter) | none | **yes** (Tafsut) |
| GARCH conditional variance | stochastic vol in G5 (Heston-like) | partly |
| Changepoints in slope / amplitude / variance | level shifts (G6), regimes (G5) | **mostly yes** (Tafsut) |
| Hawkes / renewal / counters / hysteresis | none | **yes** (Tafsut) |
| Observation artifacts (quantization, stuck values, censoring, saturation, timing jitter) | local clip (G7), outliers | **yes** (Tafsut) |
| Hard zeros inside periodic shapes (solar-like) | solar profile in G8 | partly |
| Latent calendar templates | G8 (nested cycles, 6 intraday profiles) | partly (Tafsut's templates are richer) |
| Context-relative length priors | yes | no |

## 3. Implementation choices (forecasting adaptations)

**Tafsut** (`generators/tafsut.py`): the official generator, unmodified (MIT, commit `044ccca`,
`src/tsfm/data/third_party/tafsut_generator/`), default preset. Per sample: preset component by
weight → `GeneratorConfig(C = context length, H = rest of the record, one window)` → white-box
pipeline with our record RNG, retried on Tafsut's own rejections like its producer. NaN gaps are
interpolated (our pipeline requires finite records; our own missingness mask is applied after).
Options for ablations: `include` / `exclude` component substrings, `component_weights`.
No parameter was tuned.

**CauKer** (`generators/cauker.py`): reimplemented (no license upstream). Paper structure; values the
paper leaves open from the official code (6 nodes, `U{0..3}` parents, K ≤ 7, mean distributions).
Adaptations: kernel time unit fixed at 512 steps for any length; exact GP ≤ 256 points, beyond that
random Fourier features (same covariance) evaluated by one inverse FFT (35× faster than our RFF
basis at 3,200 points, covariance checked in `tests/data/test_external_generators.py`); parents
z-scored before `W z + b` (switchable); near-constant contexts redrawn (≈ 1 % of raw draws).
Switches for ablations: `use_mean`, `composition`, `use_scm`, `activations`, `output`, `max_lag`,
`standardize_parents`.

**Hybrids** (`configs/train_gen_e*.yaml`): change only `generator_mix`. The baseline part keeps the
train_v6 proportions. The composite family never composes Tafsut / CauKer series unless its
`component_mix` names them, so the baseline part of a hybrid is bit-identical to train_v6
(tested).

## 4. Measured statistics (context 512, horizon 96, 1,500 series each)

Source: `data_quality/summary.md`, `summary.json`, `features.csv`, figures `features.png`,
`samples.png`, `spectrum_acf.png` (script `scripts/analyze_generators.py`, split `debug`, never
used for training). Medians [10th, 90th percentiles].

| feature | baseline | Tafsut | CauKer |
|---|---:|---:|---:|
| lag-1 autocorrelation | 0.86 [0.01, 0.99] | 0.72 [0.00, 0.97] | 0.63 [0.01, 0.98] |
| spectral entropy (1 − forecastability) | 0.47 | 0.56 | 0.55 |
| trend strength | 0.56 | 0.25 | 0.46 |
| seasonal strength | 0.02 [0, 0.92] | 0.12 | 0.18 |
| nonlinearity (AR(5) SSE gain of quadratic terms) | 0.022 | 0.050 | 0.061 |
| AR(10) MAE / naive MAE on the horizon | 0.82 | 0.85 | 0.83 |

| fraction of series | baseline | Tafsut | CauKer |
|---|---:|---:|---:|
| stationary (ADF p < 0.05) | 0.65 | 0.87 | 0.73 |
| seasonal period detected | 0.66 | 0.79 | 0.81 |
| intermittent (> 30 % zeros) | 0.04 | 0.11 | 0.04 |
| heavy tails (kurtosis of Δ > 5) | 0.21 | 0.44 | 0.24 |
| volatility clustering (ACF1 of Δ² > 0.2) | 0.52 | 0.50 | 0.56 |
| jumps (max \|Δ\| > 10 robust σ) | 0.20 | 0.44 | 0.23 |
| strongly nonlinear (gain > 0.1) | 0.18 | 0.33 | 0.38 |
| near-duplicates (NN corr > 0.99) | 0.019 | 0.001 | 0.015 |
| constant context / values > 1e6 / max > 50σ | 0 / 0 / 0 | 0 / 0 / 0 | 0.001 / 0 / 0 |

Reading:
- **Baseline** is the most persistent and trend-heavy (random walks, SDEs): highest lag-1 ACF and
  trend strength, lowest share of stationary series, weakest seasonal strength. This matches its
  history (SDE / AR were kept "for level anchoring").
- **Tafsut** is the most diverse in *observation* behaviour: 2× the heavy tails and jumps, 3× the
  intermittency, exact zeros and repeated (stuck / quantized) values, the least redundancy, but
  weaker trends and the highest spectral entropy (less forecastable by linear structure).
- **CauKer** is the most seasonal and the most nonlinear, with high-frequency content (period-2/4
  harmonics at 0.25 / 0.5 cycles per step, visible in `spectrum_acf.png`) and a lower level of
  power at low frequencies; its series often look like noisy periodic signals or smooth curves.
- None produces numerical pathologies after the fixes above.
- Feature distributions were **not** compared to GIFT-Eval or FEV-Bench, on purpose (no fitting of
  generator parameters to the evaluation data).

## 5. Throughput

Series per second, one process, through the full episode pipeline (augmentations included):

| geometry (context + horizon) | baseline | Tafsut | CauKer |
|---|---:|---:|---:|
| 128 + 48 | 1,445 | 394 | 344 |
| 512 + 192 | 689 | 317 | 518 |
| 2048 + 1024 | 223 | 229 | 316 |

Training consumes ~2,600 episodes / s on an L40S with 44 workers. At the train_v6 length mix every
backend delivers > 250 series / s / process, i.e. > 11,000 / s with 44 workers: generation is not
expected to bottleneck the GPU for any backend (to be confirmed by `data wait` in the training logs).
CauKer before the FFT sampler ran at 15 series / s at 3,200 points and would have starved the GPU.
Memory: all backends are stateless per sample (Tafsut caches ≤ 2,048 small generator objects per
worker).
