# tsfm — a 4.25M-parameter time-series foundation model trained on synthetic data only

A small probabilistic forecaster trained **without a single real time series**. Every training
example is drawn on the fly from a library of synthetic generators. The model is evaluated
zero-shot on [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval) (97 configurations,
scored like the official leaderboard).

**Best model: GIFT-Eval relative MASE 0.790, relative WQL 0.552** (mean of 2 seeds). It beats
Seasonal Naive by 21 % and Chronos-Bolt-Small, a model 11x larger trained on real data.

## Results — GIFT-Eval, zero-shot, 97 configs

Geometric mean over configs of MASE / Seasonal-Naive MASE (**lower is better**, < 1 beats
Seasonal Naive). WQL = mean weighted quantile loss (CRPS over 9 quantiles), also relative to
Seasonal Naive.

| model | params | training data | all | short | medium | long | WQL |
|---|---:|---|---:|---:|---:|---:|---:|
| **tsfm `jepa_e0_n3_long`** (ours) | **4.25M** | **synthetic only** | **0.790** | **0.765** | **0.807** | **0.842** | **0.552** |
| tsfm `jepa_e0_n3` (ours, before long-context post-training) | 4.25M | synthetic only | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 |
| Chronos-Bolt-Small | 48M | real + synthetic | 0.822 | 0.742 | 0.920 | 0.962 | 0.577 |
| Timestral-5M | ~5M | — | 0.705 | 0.673 | 0.737 | 0.759 | 0.479 |
| Timestral-28M | ~28M | — | 0.678 | 0.652 | 0.701 | 0.725 | 0.461 |
| Seasonal Naive | – | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive | – | – | 1.270 | 1.143 | 1.463 | 1.453 | 1.591 |

The reference rows are the official leaderboard scores (`tsfm/benchmarks/gift_eval/reference/`),
restricted to the same 97 configs. Our scores are the mean of seeds 0 and 1 (0.792 / 0.787), with
symmetric averaging, full-horizon queries and a 2048-point context. The per-config reports are in
[`tsfm/reports/gift_eval/approach1/`](tsfm/reports/gift_eval/approach1/).

### How we got there

| step | change | GIFT rel. MASE |
|---|---|---:|
| V0 | patch Transformer, point forecast (MAE) | 1.103 |
| V1 | 9 quantiles (pinball), short contexts, 30M episodes | 0.966 |
| V1 + symmetric averaging | forecast `x` and `-x`, average the reflected quantiles | 0.927 |
| E0 | encoder + latent predictor, median anchored on the last value, horizons to 1024 in one pass | 0.895 |
| E0 + data v6 | calendar seasonality generator (G8), rebalanced mix | 0.865 |
| + full-horizon inference | always query 1024 steps (the training regime), keep the head (3 seeds) | 0.855 |
| **N3** | per-series mean/std + asinh re-normalization inside the model (2 seeds) | **0.796** |
| **N3 + long context** | 1M-episode post-training on contexts up to 8192 (2 seeds) | **0.790** |

Every step and every rejected idea (JEPA latent loss, loss weightings, TiRex augmentations,
future tokens, short-horizon sampling, generators G9–G13...) is documented, with numbers, in the
[experiment log](tsfm/reports/EXPERIMENTS.md) (in French).

## Method

### 1. Synthetic data, generated on the fly

Each training episode is a pure function of `(seed, split, sample_id)`. The stream is infinite
and never repeats, yet any run can be reproduced exactly and resumed mid-stream.

| family | share | content |
|---|---:|---|
| G1 `trend_seasonal` | 10 % | trends + classical seasonalities, damping |
| G2 `complex_periodic` | 10 % | square, sawtooth, pulse trains, multi-period, frequency modulation |
| G3 `gaussian_process` | 8 % | composed kernels (KernelSynth-style), exact or random Fourier features |
| G4 `autoregressive` | 13 % | stable AR / ARMA, random walks, mean reversion |
| G5 `regime_sde` | 20 % | regime-switching SDEs: OU, drift, stochastic volatility, jumps, GBM |
| G6 `events_counts` | 9 % | intermittent demand, counts, spikes, level shifts, promotions |
| G7 `composite` | 10 % | non-linear compositions of the above |
| G8 `calendar_seasonal` | 20 % | nested daily / weekly / yearly cycles with realistic profiles |

On top of the generators: contexts from 32 to 2048 points (up to 8192 for post-training), horizons
from 24 to 1024, random missing values, and support-aware augmentations. Validation uses frozen
suites with sha256 manifests: in-distribution, out-of-distribution, and 12 capability suites
(random walk, multi-seasonal, regime shift, long context, an unseen SARIMA simulator...).
Development decisions are made on these suites rather than on GIFT-Eval. See the
[data guide](docs/data.md) and the full specification in [`docs/data_reference.md`](docs/data_reference.md).

### 2. Model (preset `jepa_e0_n3`, 4.25M parameters)

```
target series, history only                [N, L]
-> re-normalize: u = asinh((x - mean) / std), statistics from the visible history
-> patches of 16 points (values ++ observation mask)         [N, P, 32]
-> residual MLP embedding + 6 encoder blocks (bidirectional) [N, P, 192]
-> predictor: 3 blocks over [encoder output ; K learned future queries]
-> per-query head: 16 steps x 9 quantiles, up to 1024 steps in one pass
-> median = last observed value + learned offset, other quantiles = median -/+ cumulative softplus
-> inverse normalization
```

The blocks are pre-norm: RMSNorm, multi-head attention with RoPE (3 heads), SwiGLU. The explicit
level anchoring gives a random walk the right forecast with a zero offset. The cumulative widths
make quantile crossing impossible.

The name is historical. E0 is the forecasting backbone of a JEPA experiment, trained without
the JEPA latent loss. Adding that loss (E1) made GIFT-Eval worse, so it was dropped.

### 3. Training

- Pinball loss over 9 quantiles in the model's normalized space, averaged per series first.
- AdamW: lr 1e-3, warmup 500 steps then cosine decay, batch 64, 4M episodes. fp32, because bf16
  broke level anchoring.
- Post-training: 1M episodes on `train_long.yaml` (contexts up to 8192), lr 3e-4.
- About 25 minutes per 4M episodes on one L40S (2400 episodes/s with 44 data workers).

### 4. Inference

- Symmetric averaging: forecast `x` and `-x`, then average `q_tau(x)` with `-q_{1-tau}(-x)`.
- Full-horizon queries: always ask for 1024 steps and keep the first `prediction_length`.
- Context: the last 2048 points.

## Repository

```
docs/
  data.md                  guide to the synthetic data: episodes, generators, masks, suites, configs
  data_reference.md        full specification of the data pipeline (French)
  roadmap.md               research plan towards < 0.800 (now reached) and the next phases
tsfm/                      Python package (uv project), see tsfm/README.md
  src/tsfm/data/           episode contract, generators G1-G9, masks, augmentations, frozen suites
  src/tsfm/models/         the forecaster (jepa.py) and its building blocks (layers.py)
  src/tsfm/training/       on-the-fly DataLoader, trainer, losses, frozen-suite evaluation
  src/tsfm/benchmarks/     GIFT-Eval re-implementation and model wrapper
  configs/                 data distributions (train_v6, train_long) and frozen suites (holdout_v1/v2)
  scripts/                 train, evaluate (GIFT-Eval, suites, probes), analyze, inspect data
  reports/EXPERIMENTS.md   full experiment log
  reports/gift_eval/       GIFT-Eval report of every run (per-config CSV + summary)
  reports/suites/          capability-suite reports
  tests/                   pytest suite (data contract, leakage, generators, model, trainer, benchmark)
```

All the code of rejected experiments (V0–V2 models, JEPA E1, generators G10–G13, loss weightings,
older data configs, local-GPU and Kaggle launchers) is in the git tag `pre-cleanup`.

## Reproduce

```bash
cd tsfm
uv sync
uv run python scripts/build_holdouts.py                       # frozen validation suites -> data/holdouts/holdout_v1
uv run python scripts/build_holdouts.py --holdout configs/holdout_v2.yaml --out data/holdouts/holdout_v2
uv run python scripts/eval_gift.py --download                 # GIFT-Eval (1.6 GB) -> data/gift_eval

# N3: 4M episodes, then GIFT-Eval, capability suites and the anchoring probe
WORKERS=44 bash scripts/run_experiment.sh jepa_e0_n3
# best model: long-context post-training of N3
DATA=configs/train_long.yaml INIT=runs/approach1/jepa_e0_n3/best.pt LR=3e-4 WARMUP=200 \
    WORKERS=44 bash scripts/run_experiment.sh jepa_e0_n3 jepa_e0_n3_long 1000000
```

## Status

The target of the roadmap (< 0.800) is reached. In progress: 13 architecture ablations on top of
N3, with 2 seeds each: patch size 8 / 32, gated attention, mixed anchors, causal encoder, and dense
next-patch supervision. Next up: dense forecasting heads (DHF), more quantile levels, and a final
model that combines the validated changes. The remaining gap to Timestral-5M (0.705) comes mostly
from short horizons and high frequencies (10S, 5T, 10T, 15T, H).

## License

[MIT](LICENSE). The GIFT-Eval reference files in `tsfm/benchmarks/gift_eval/reference/` are
Apache-2.0, Copyright (c) 2024 Salesforce, Inc. (see the `NOTICE` file there).
