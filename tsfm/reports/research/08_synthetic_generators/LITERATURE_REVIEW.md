# Literature review: CauKer and Tafsut

Research 08 asks whether a better synthetic pretraining distribution, alone, improves our compact
(4.25M) zero-shot forecaster. This review covers the two source papers and their official code,
read on 2026-12-07.

| | CauKer | Tafsut |
|---|---|---|
| Paper | Xie et al., *CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data*, arXiv:2508.02879 (v3, 9 Mar 2026) | Si-Salem, Doroch, Michiardi, Rossi, *Tafsut: Temporal Abstractions for Forecasting through Syntheticity, Universality, and Transfer*, arXiv:2611.38847 (v1, 28 Nov 2026) |
| Code read | github.com/ShifengXIE/CauKer @ `ed00670` (12 Apr 2026): `CauKer.py` (355 lines) + notebook | Generator: github.com/Tafsut-FM/tafsut-timeseries-generator @ `044ccca` (1 Dec 2026), 9.7k lines. Inference: github.com/Tafsut-FM/tafsut @ `41d0bc2` |
| License | **None in the repository** → not copied; we reimplemented from the paper | **MIT** (both repos) → generator vendored unmodified |
| Target task | Classification (Mantis, MOMENT); forecasting only in an appendix | Forecasting (GIFT-Eval, FEV-Bench) |

Caveat on sources: the two papers were read through a web-fetch tool. For CauKer the last ~20k
characters (Appendices J-O) came back only as a summary; for Tafsut, Appendices G (Tables 11-12) to K,
including the ablation Tables 13-16, could not be read. Claims below that depend on those parts
are marked. The official generator code was read directly and is the reference wherever paper
and code differ.

---

## 1. CauKer

### 1.1 Generator (paper, Algorithm 1)

1. **Kernel composition.** A bank of 36 kernels (the paper says it "uses the same kernel functions
   as" Chronos' KernelSynth): ExpSineSquared at many periodicities, DotProduct, RBF,
   RationalQuadratic, White, Constant, each at a few hyperparameter values. A composite kernel draws
   `K ~ U{1..K_max}` kernels with replacement and folds them left to right with random `+` / `×`.
   `K_max` is not given numerically.
2. **Mean functions.** Zero, linear `a t + b`, exponential `a exp(b t)`, sparse anomalies (spikes
   `U(-5, 5)` at random indices). Each root's mean is `op(m1, m2)`, `op ∈ {+, ×}`. The distributions
   of `a, b` are not stated.
3. **Structural causal model.** `V ~ U{d..V_max}` nodes, a random DAG with at most `P_max` parents.
   Root nodes are GP samples `GP(μ_r, κ_r)` on `[0, 1]` with `L = 512` points. Non-roots, in
   topological order: `t_v = σ(W z + b)`, `W, b ~ N(0, 1)`, `σ` from the activation bank:
   linear `a x + b` (`a ~ U(0.5, 2)`, `b ~ U(-1, 1)`), ReLU, sigmoid, sin, `x mod c`
   (`c ~ U[1, 5]`), leaky ReLU (slope `U(0.01, 0.3)`). `d` nodes are returned (`d = 1` for
   pretraining). Not stated: `V_max`, `P_max`, edge probability, normalization, and whether one
   or several outputs are taken per DAG.
4. **No temporal dependency in the SCM.** The causal map is applied pointwise at each time step;
   all temporal structure comes from the GP roots. The SCM adds *nonlinear, instantaneous
   transformations and mixtures* of GP paths (rectification, saturation, wrapping by `mod`,
   frequency doubling by `sin` of a large-amplitude input).

### 1.2 Ablations and scaling (classification, UCR accuracy)

| corpus (100K series) | Mantis | MOMENT |
|---|---:|---:|
| TabPFN-style SCM only | 73.49 | 59.23 |
| ForecastPFN | 77.52 | 70.85 |
| KernelSynth (zero mean) | 77.70 | 69.31 |
| Mean + KernelSynth | 78.20 | 72.56 |
| CauKer | 78.31 | 74.24 |

- The mean functions bring most of the gain (+0.5 / +3.3 points); the SCM adds +0.1 / +1.7.
- Hyperparameters barely matter: kernels × parents (K3/P2 … K7/P6) span 0.7810-0.7854 (±0.4 %),
  graph size 10-50 nodes spans 0.7785-0.7848 (10 nodes best).
- Activation bank, individual mean functions and the number of roots are **not ablated**.
- Data scaling: CauKer accuracy rises steadily from 10K to 10M series (real UEA data does not);
  Mantis flattens above ~1M. Model scaling: Mantis 0.75M → 8.1M improves (76.4 → 79.1), then the
  table is non-monotonic (28.6M: 78.2, 114M: 78.8), contrary to the text's claim of strict growth.
- **Cost (Table 2):** 1,000 series of 512 points in 121.6 s (≈0.12 s / series), > 99 % in exact GP
  sampling; the SCM itself costs 1.1 s. Online generation at our rate (2,400 episodes/s, lengths up
  to ~4,000) is impossible with exact GPs.
- **Forecasting (Appendix J, from the summary):** Chronos Tiny/Mini/Small/Base trained on 0.5B
  CauKer observations reach MASE 0.89 / 0.87 / 0.86 / 0.83 against 0.87 / 0.84 / 0.83 / 0.81 for the
  official models trained on 84B real + KernelSynth observations — synthetic-only and close, but
  on Chronos' own benchmark, not GIFT-Eval.

### 1.3 Official code (`CauKer.py`)

No license file (the README announces "a more efficient version and training code" to come, and a
2M-series dataset on Hugging Face, `paris-noah/CauKer2M`). We read it to check correspondence with
the paper; nothing was copied. The code agrees with the paper on structure and fills its gaps,
with some differences:

| item | paper | official code |
|---|---|---|
| kernel bank | "36 kernels", KernelSynth | 33 entries: 21 ExpSineSquared (period 4 listed 3 times), DotProduct σ₀ ∈ {0, 1, 10}, RBF l ∈ {0.1, 1, 10}, RQ α ∈ {0.1, 1, 10}, White {0.1, 1}, Constant |
| kernels per root | `U{1..K_max}`, K_max open (Table 4 sweeps 3-7) | `randint(1, 8)` → 1-7 |
| DAG | `V ~ U{d..V_max}`, ≤ `P_max` parents | fixed `num_nodes = 6`; node i takes `U{0..min(i, 3)}` parents |
| outputs per DAG | algorithm: d nodes; text: several nodes per DAG | `num_features = 6` → all 6 nodes become separate series |
| mean parameters | not stated | linear a, b ~ U(-1, 1); exponential a, b ~ U(0.5, 1.5); 1-5 anomalies U(-5, 5) |
| time grid | `[0, 1]`, L = 512 | `linspace(0, 1, 512)`, periods = steps / 512 |
| normalization | not stated | none |

Our implementation follows the paper's structure and takes the code's values where the paper is
silent.

### 1.4 What transfers to forecasting

| CauKer mechanism | Already in our generator? | Value for forecasting (hypothesis) |
|---|---|---|
| KernelSynth GP composition | **Yes** (G3, 8 % of the mix; our own bank: RBF, Matérn, periodic, RQ, linear, white; ≤4 kernels; periods from our calendar sampler; exact ≤512 / RFF beyond) | already covered; the KernelSynth *bank* (fixed calendar periods in steps, DotProduct trends, White) differs from ours |
| Mean functions (linear, exponential, spikes) on GP roots | Partly (trends in G1/G7, spikes in G6) but never combined with GP paths | trend + GP is a realistic, predictable structure |
| SCM with nonlinear activations | Our G10 (rejected 2026-11-27) was a *different* causal generator: AR/RW/sinusoid roots, lagged links, self-loops | the CauKer variant (GP roots, pointwise nonlinear maps) is untested here |
| No temporal lag in SCM | — | lag adds nothing for a univariate output whose parents are hidden; kept as an optional switch (`max_lag`) |
| Fixed length 512, no normalization | — | must be adapted: we need lengths 48 to ~12,000 and online speed |

Adaptations we made are listed in `GENERATOR_COMPARISON.md` §3.

---

## 2. Tafsut

### 2.1 Generator (paper §3, App. B; code)

A white-box, time-domain **compositional program** run per series:

1. carrier: multiscale seasonality (sine, square, triangle, sawtooth, atomic shapes; periods over
   orders of magnitude) or one of five canonical laws (pulses, counters, stocks, hysteresis,
   refractory renewal);
2. latent calendars (templates of recurring slots and events), delayed drivers, amplitude envelope,
   optional frequency modulation (time warp);
3. trends (linear, bounded-smooth, random walk, piecewise-linear, step, finite-level, logistic,
   exponential, mean-reverting, damped slope), impulses (Gaussian, triangular, half-sine,
   asymmetric exponential), changepoints (level, slope, amplitude, variance);
4. residual dynamics: ARMA and seasonal recursions, constant / smooth / GARCH variance with
   optional asymmetry, truncated fractional filter (long memory);
5. intermittency, counts (Poisson, NB, zero-inflated; Bernoulli-Gamma demand; Hawkes and
   self-correcting arrivals), Markov / semi-Markov regimes;
6. observation: affine transform (scale log-range [-1, 3], offsets), Gaussian / Student / Laplace /
   skew-normal / correlated / heteroscedastic noise at an SNR in dB, bias, baseline wander, gain
   drift, spikes, saturation, quantization, censoring, stuck values, timing jitter, rounding,
   missing values (NaN), exact zeros restored; then validation (NaN fraction, near-constant
   context, max-abs, max/std).

Carriers combine additively `s + h`, multiplicatively `s(1 + h)` or suppressively `s·g`.
Every prior that depends on length is expressed relative to the **context** `C` (e.g. renewal gaps
`U(C/64, C/16)`, visible cycles), and calibrations (noise scale) use the context only, so the
horizon never leaks into the generation of the history.

**Mixture.** The released default preset (`default.json`, name `counts-and-artifacts`) has **24
components**, matching the paper's Table 4 ("Active components 24"; canonical bank 5 % in total).
Weights in the code: `regular_recurrence` 38.25 %, `intermittent_count` 15 %, hard-zero periodic
variants 6.7 %, 13 structural components at 1.4-3 % each (AM envelope, lagged driver, long memory,
low-duty window, near-context cycle, phase-elastic FM, regime impulse, latent grammar, ARMA-SAR,
stochastic volatility, trend state space, trend structure, observation-robust structure), canonical
laws 5 %. The paper does not list the 24 weights (only the canonical ones, which match the code:
2.0 / 1.0 / 0.8 / 0.7 / 0.5 %). The preset name suggests it is the mixture of the *second* base
stage ("next 500 epochs emphasize counts and artifacts", App. C); the first 1,000 epochs used a
mixture "emphasizing temporal structure" that is **not released**. This is the main paper/code gap:
we can only test the released preset.

### 2.2 Training and results (synthetic only)

- Model: 14 blocks, width 768, **102.7M parameters** (adapter 50.1M, not relevant here); patch 16;
  pinball loss on quantiles 0.1/0.5/0.9; asinh(mean/std) normalization (the same normalization as
  our N3 model). Only one size is reported.
- Budget: 3,150 epochs × 1M series (≈3.15B series), curriculum on context (1K → 64K) and horizon
  (128 → 1K). Online generation into a memory-mapped bank, replayed 2-5 times (20-50 % freshness).
- GIFT-Eval-S / FEV-Bench-S MASE (raw geometric means, Table 6): 1.024 / 1.186 at the 1K stage,
  0.998 / 1.096 at the final 64K stage, vs Chronos-2-Synth 1.017 / 1.191 (1K) and 1.037 / 1.113
  (8K). Normalized to seasonal naive (Fig. 3), Tafsut-Synth is 2.65 % better than Chronos-2-Synth
  on GIFT-Eval at 8K. **Real-data adaptation** gives the leaderboard numbers (GIFT normalized MASE
  0.669) and is out of scope.
- Generator ablations (presets P01-P11, Fig. 11a): all within ~±1 % of the reference P02 on
  GIFT-Eval-S and FEV-Bench-S. Mixup helps; point masking hurts on FEV-Bench-S (Tables 13-14 not
  read). A moderate skew of context lengths beats uniform; a strong skew hurts (Table 15 not read).
- Patch 16 beats 32 and 64 (Table 2), consistent with our patch 16.
- **Cost:** generation on CPU (numpy/scipy). We measured 1.6 / 2.2 / 3.4 ms per series at
  176 / 704 / 3,072 points (one process), i.e. 300-600 series/s/process: online generation in our
  DataLoader workers is affordable (see GENERATOR_COMPARISON.md §4).

### 2.3 What transfers

Tafsut is a forecasting generator designed for exactly our task, and its code is permissive, so we
use it **as released** (no re-tuning, by design: tuning it against GIFT-Eval would be fitting the
benchmark). The questions are distributional: does a 100M-parameter model's preset suit a 4M
model, and is it complementary to ours?

Key differences from our prior (details in GENERATOR_COMPARISON.md): much more intermittency,
exact zeros, stuck / repeated values, quantization, heavy-tailed jumps and observation artifacts;
weaker trends; periodic carriers dominate (40 %+); length priors relative to the context.

---

## 3. Other relevant work (context only)

- **KernelSynth / Chronos** (Ansari et al., 2024): the GP bank both CauKer and our G3 descend from.
- **TempoPFN, ForecastPFN, TimeH2O**: inspired our G2, G5, G1 and the rejected G10.
- **Chronos-2-Synth**: the synthetic-only reference Tafsut compares to.
- Our own record (`reports/EXPERIMENTS.md`): five generator additions (G9-G13) at 10 % each were
  neutral or harmful on GIFT, each costing medium/long horizons; the explanation offered at the
  time was the 10 % taken from trend_seasonal / complex_periodic / GP. This is the strongest prior
  evidence against large mixture changes and it shaped our hypotheses.
