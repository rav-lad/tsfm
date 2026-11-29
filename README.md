<h1 align="center">tsfm</h1>

<p align="center">
  A 4.25M-parameter forecasting model trained only on synthetic time series,<br>
  evaluated zero-shot on <a href="https://huggingface.co/datasets/Salesforce/GiftEval">GIFT-Eval</a>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GIFT--Eval%20rel.%20MASE-0.790-2a78d6" alt="GIFT-Eval relative MASE 0.790">
  <img src="https://img.shields.io/badge/parameters-4.25M-52514e" alt="4.25M parameters">
  <img src="https://img.shields.io/badge/training%20data-synthetic%20only-eb6834" alt="synthetic training data only">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52514e" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/assets/architecture.svg" width="100%" alt="Animated diagram of the model: the history is normalized and cut into 16-step patches, an encoder reads the patch tokens, a predictor attends over the encoded history and learned future queries, and a head turns each query into 16 steps by 9 quantiles.">
</p>

The model never sees a real series during training. Every training example comes from a
synthetic generator and is drawn on the fly. On the 97 GIFT-Eval configurations it scores
0.790 relative MASE: 21 % better than Seasonal Naive, and ahead of Chronos-Bolt-Small, which is
11 times larger and trained on real data.

## Results

<p align="center"><img src="docs/assets/gift_eval.svg" width="100%" alt="GIFT-Eval relative MASE by model"></p>

| model | parameters | training data | all | short | medium | long | WQL |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Timestral-28M | 28M | — | 0.678 | 0.652 | 0.701 | 0.725 | 0.461 |
| Timestral-5M | 5M | — | 0.705 | 0.673 | 0.737 | 0.759 | 0.479 |
| **tsfm** | **4.25M** | **synthetic** | **0.790** | **0.765** | **0.807** | **0.842** | **0.552** |
| Chronos-Bolt-Small | 48M | real + synthetic | 0.822 | 0.742 | 0.920 | 0.962 | 0.577 |
| Seasonal Naive | — | — | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive | — | — | 1.270 | 1.143 | 1.463 | 1.453 | 1.591 |

The MASE and WQL columns are geometric means over configurations of the score divided by
the Seasonal Naive score. Lower is better. The reference models use the official leaderboard
numbers on the same 97 configurations. tsfm is the mean of two training seeds (0.792 and
0.787), evaluated with a 2048-step context. Per-configuration results are in
[`tsfm/reports/gift_eval/approach1/`](tsfm/reports/gift_eval/approach1/).

### Synthetic capability suites

Twelve frozen synthetic suites, each isolating one ability, are used for model decisions so that
GIFT-Eval does not become a tuning set. Scores are median MASE (lower is better) for seed 0; bold
marks the best column.

| suite | what it tests | Seasonal Naive | best baseline | tsfm |
|:--|:--|--:|--:|--:|
| long context | histories of 4096–8192 steps | 2.455 | 2.034 | **1.000** |
| multi-seasonal | nested daily and weekly cycles | 1.723 | 1.353 | **0.805** |
| seasonal | period identification | 1.984 | 1.608 | **0.882** |
| long horizon | 720–1024 steps ahead | 2.922 | 2.316 | **1.560** |
| unseen simulator | SARIMA, a family absent from training | 1.496 | 1.202 | **0.974** |
| heavy-tailed | jumps and outliers | 2.199 | 1.649 | **1.562** |
| intermittent | sparse counts | 1.024 | 0.780 | **0.742** |
| short horizon | 1–16 steps ahead | 1.176 | 0.867 | **0.862** |
| short context | 16–64 steps of history | 1.663 | 1.328 | **1.312** |
| AR | local linear dynamics | 1.009 | **0.735** | 0.742 |
| regime shift | level and drift switches | 4.210 | **3.237** | 3.848 |
| random walk | persistence | 5.583 | **4.509** | 5.447 |

The model still loses to the naive forecast on random walks and regime shifts at multi-step
horizons. That is the main weakness left.

### Progress

<p align="center"><img src="docs/assets/progress.svg" width="100%" alt="GIFT-Eval relative MASE after each kept change"></p>

| change | GIFT-Eval |
|:--|--:|
| V0: patch Transformer, point forecast | 1.103 |
| V1: 9 quantiles, short contexts, 30M episodes | 0.966 |
| symmetric averaging: forecast `x` and `-x`, average the mirrored quantiles | 0.927 |
| E0: encoder + predictor with future queries, median anchored on the last value | 0.895 |
| data v6: calendar seasonality generator, rebalanced mixture | 0.865 |
| full-horizon queries at inference, as in training (3 seeds) | 0.855 |
| N3: per-series mean / std + asinh normalization inside the model (2 seeds) | 0.796 |
| post-training on contexts up to 8192 (2 seeds) | **0.790** |

Ideas that did not help, or not enough to keep, each tested against the reference of the time:

| idea | result | reference |
|:--|--:|--:|
| JEPA latent-prediction loss on top of E0 | 0.911 | 0.895 |
| 7.5× more training data (30M episodes) | 0.891 | 0.895 |
| future tokens without level anchoring | 1.009 | 0.963 |
| horizon loss weights 1/h, naive-scale weights | 0.971, 1.029 | 0.963 |
| TiRex-style augmentations | 1.023 | 0.963 |
| last-value / difference normalization | 0.936 | 0.855 |
| sampling more short horizons | 0.809 | 0.796 |
| four more generators (causal graphs, non-stationary SDEs, rhythms, ETS) | 0.801–0.810 | 0.796 |

Every run, with seeds, settings and analysis, is in the [experiment log](tsfm/reports/EXPERIMENTS.md)
(written in French).

## Model

Preset `jepa_e0_n3`. The name is historical: E0 is the forecasting backbone of a JEPA experiment,
trained without the JEPA loss.

- **Normalization.** Each series is rescaled from its visible history:
  `u = asinh((x - mean) / std)`. The asinh keeps spikes and heavy tails in a bounded range.
  The forecast is mapped back with the inverse.
- **Tokens.** The history is cut into patches of 16 steps. A residual MLP turns each patch,
  16 values and 16 observation-mask bits, into a 192-d token. Missing values are allowed anywhere.
- **Encoder.** Six pre-norm Transformer blocks over the history tokens: RMSNorm,
  bidirectional attention with RoPE (3 heads), SwiGLU.
- **Predictor.** Three more blocks over the encoded history plus K learned future queries, one
  per 16 future steps. K covers horizons up to 1024 in a single pass, with no autoregressive rollout.
- **Head.** Each query becomes 16 steps × 9 quantiles (0.1 … 0.9). The median is the last
  observed value plus a learned offset, so a random walk needs an offset of zero. The other
  quantiles are the median ± cumulative softplus widths, so they cannot cross.
- **Inference.** Symmetric averaging (forecast `x` and `-x`), always query 1024 steps and keep
  the first `h`, and use the last 2048 steps of context.

## Training data

Eight generator families, mixed as follows in [`train_v6.yaml`](tsfm/configs/train_v6.yaml):

| family | share | content |
|:--|--:|:--|
| `regime_sde` | 20 % | regime-switching SDEs: Ornstein–Uhlenbeck, drift, stochastic volatility, jumps |
| `calendar_seasonal` | 20 % | nested daily / weekly / yearly cycles with realistic profiles |
| `autoregressive` | 13 % | stable AR / ARMA, random walks, mean reversion |
| `trend_seasonal` | 10 % | trends and harmonic seasonalities with damping |
| `complex_periodic` | 10 % | square, sawtooth, pulse trains, multi-period, frequency modulation |
| `composite` | 10 % | non-linear combinations of the families above |
| `events_counts` | 9 % | intermittent demand, counts, spikes, level shifts, promotions |
| `gaussian_process` | 8 % | random compositions of kernels (KernelSynth-style) |

Contexts range from 32 to 2048 steps and horizons from 24 to 1024. Series can have missing
values and support-aware augmentations. An episode is a pure function of its sample id, so the
stream never repeats and a run resumes exactly where it stopped. Details:
[data guide](docs/data.md) and [full specification](docs/data_reference.md).

## Training

- Pinball loss over the 9 quantiles, computed in the normalized space and averaged per series.
- AdamW, learning rate 1e-3 with warmup and cosine decay, batch 64, 4M episodes, fp32 (bf16
  broke the level anchoring).
- Then 1M episodes on contexts up to 8192 ([`train_long.yaml`](tsfm/configs/train_long.yaml)),
  learning rate 3e-4.
- 4M episodes take about 25 minutes on one L40S, at about 2400 episodes per second.

## Reproduce

```bash
cd tsfm
uv sync
uv run python scripts/build_holdouts.py                       # frozen validation suites
uv run python scripts/build_holdouts.py --holdout configs/holdout_v2.yaml --out data/holdouts/holdout_v2
uv run python scripts/eval_gift.py --download                 # GIFT-Eval, 1.6 GB

# N3: training, then GIFT-Eval, capability suites and the anchoring probe
WORKERS=44 bash scripts/run_experiment.sh jepa_e0_n3

# long-context post-training (the reported model)
DATA=configs/train_long.yaml INIT=runs/approach1/jepa_e0_n3/best.pt LR=3e-4 WARMUP=200 \
    WORKERS=44 bash scripts/run_experiment.sh jepa_e0_n3 jepa_e0_n3_long 1000000
```

Forecasting with a checkpoint:

```python
from tsfm.training.trainer import load_model
from tsfm.benchmarks.predictor import model_predictor

model = load_model("runs/approach1/jepa_e0_n3_long/best.pt")
predict = model_predictor(model, max_context=2048, full_horizon=True)
median, quantiles = predict(contexts, prediction_length=48, seasonality=24)  # contexts: list of 1-D arrays
```

## Repository

```
docs/                     data guide, data specification, research roadmap, figures
tsfm/src/tsfm/data/       episodes, generators, masks, augmentations, frozen suites
tsfm/src/tsfm/models/     the forecaster (jepa.py) and its blocks (layers.py)
tsfm/src/tsfm/training/   on-the-fly data loader, trainer, loss, suite evaluation
tsfm/src/tsfm/benchmarks/ GIFT-Eval implementation and model wrapper
tsfm/configs/             training distributions and frozen suites
tsfm/scripts/             training, evaluation, analysis
tsfm/reports/             experiment log, GIFT-Eval and suite reports for every run
```

The figures are generated by [`docs/assets/make_figures.py`](docs/assets/make_figures.py). Code
from rejected experiments is kept under the git tag `pre-cleanup`.

## License

[MIT](LICENSE). The GIFT-Eval reference files in `tsfm/benchmarks/gift_eval/reference/` are
Apache-2.0, Copyright (c) 2024 Salesforce, Inc. (see the `NOTICE` file there).
