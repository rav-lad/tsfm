<h1 align="center">tsfm</h1>

<p align="center">
  Compact time-series foundation models (4.25M–15.8M parameters), trained on synthetic data
  and optional zero-shot pretraining,<br>
  evaluated zero-shot on <a href="https://huggingface.co/datasets/Salesforce/GiftEval">GIFT-Eval</a>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GIFT--Eval%20(100%25%20synth)-0.737-2a78d6" alt="GIFT-Eval 100% synthetic relative MASE 0.737">
  <img src="https://img.shields.io/badge/GIFT--Eval%20(zero--shot%20hybrid)-0.706-1f9d55" alt="GIFT-Eval zero-shot hybrid relative MASE 0.706">
  <img src="https://img.shields.io/badge/parameters-4.25M--15.8M-52514e" alt="4.25M to 15.8M parameters">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52514e" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/assets/architecture.svg" width="100%" alt="Animated diagram of the model: the history is normalized and cut into 16-step patches, an encoder reads the patch tokens, a predictor attends over the encoded history and learned future queries, and a head turns each query into 16 steps by 9 quantiles.">
</p>

The model never sees a real series during training: every example comes from a synthetic generator
and is drawn on the fly. On the 97 GIFT-Eval configurations it scores **0.767 relative MASE**,
23 % better than Seasonal Naive and ahead of Chronos-Bolt-Small, which is 11 times larger and
trained on real data.

The project covers the whole chain: synthetic data generators, model, training, a re-implementation
of the benchmark checked against the official scorer, and about twenty experiments with decision
rules written before the results.

## Results

<p align="center"><img src="docs/assets/gift_eval.svg" width="100%" alt="GIFT-Eval relative MASE by model"></p>

| model | parameters | training data | all | short | medium | long | WQL |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Timestral-28M | 28M | — | 0.678 | 0.652 | 0.701 | 0.725 | 0.461 |
| Timestral-5M | 5M | — | 0.705 | 0.673 | 0.737 | 0.759 | 0.479 |
| **tsfm_v4 (hybrid zero-shot)** | **15.8M** | **synthetic + GiftEvalPretrain** | **0.706** | **0.689** | **0.715** | **0.744** | **0.484** |
| **tsfm_v4 (100 % synthetic)** | **15.8M** | **synthetic** | **0.737** | **0.724** | **0.738** | **0.772** | **0.508** |
| **tsfm (baseline B)** | **4.25M** | **synthetic** | **0.767** | **0.737** | **0.795** | **0.823** | **0.537** |
| Chronos-Bolt-Small | 48M | real + synthetic | 0.822 | 0.742 | 0.920 | 0.962 | 0.577 |
| Seasonal Naive | — | — | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive | — | — | 1.270 | 1.143 | 1.463 | 1.453 | 1.591 |

Scores are geometric means over the 97 official configurations, relative to Seasonal Naive; lower is
better. Reference models use the official leaderboard numbers. Per-configuration test reports:
[tsfm_v4 hybrid](tsfm/reports/gift_eval/tsfm_v4_hybrid_s2_test.md),
[tsfm_v4 100 % synthetic](tsfm/reports/gift_eval/tsfm_v4_synth_long_test.md),
[tsfm baseline seed 0](tsfm/reports/gift_eval/tsfm_seed0.md), and
[seed 1](tsfm/reports/gift_eval/tsfm_seed1.md).

During the V2–V4 campaign, all architecture and data decisions were made strictly on `dev_clean`
(96 configs, zero overlap with test windows across terms/frequencies), and the official 97-config
`test` split was evaluated once at the end (1 seed per `tsfm_v4` variant, context 8192,
`clip_nonnegative` + symmetric averaging). See [evaluation protocol and limits](docs/evaluation.md)
and [experiment log (part 6)](tsfm/reports/EXPERIMENTS.md).

### Synthetic capability suites

Twelve frozen synthetic suites, each isolating one ability. Median MASE, lower is better. Measured on a
retraining of seed 0 with the same recipe, not on the checkpoint behind the GIFT-Eval scores above.

| suite | what it tests | Seasonal Naive | best baseline | tsfm |
|:--|:--|--:|--:|--:|
| long context | histories of 4096–8192 steps | 2.455 | 2.034 | **1.026** |
| multi-seasonal | nested daily and weekly cycles | 1.723 | 1.353 | **0.791** |
| seasonal | period identification | 1.984 | 1.608 | **0.865** |
| long horizon | 720–1024 steps ahead | 2.922 | 2.316 | **1.563** |
| unseen simulator | SARIMA, a family absent from training | 1.496 | 1.202 | **0.950** |
| heavy-tailed | jumps and outliers | 2.199 | 1.649 | **1.530** |
| intermittent | sparse counts | 1.024 | 0.780 | **0.747** |
| short horizon | 1–16 steps ahead | 1.176 | 0.867 | **0.834** |
| short context | 16–64 steps of history | 1.663 | **1.328** | 1.351 |
| AR | local linear dynamics | 1.009 | **0.735** | 0.743 |
| regime shift | level and drift switches | 4.210 | **3.237** | 3.868 |
| random walk | persistence | 5.583 | **4.509** | 5.497 |

The model beats the best simple baseline on 8 of 12 suites. Its main weakness is persistence:
on random walks and regime shifts it is well behind. Full report, with interval coverage:
[suites](tsfm/reports/suites/tsfm_seed0.md).

### Progress

<p align="center"><img src="docs/assets/progress.svg" width="100%" alt="GIFT-Eval relative MASE after each kept change"></p>

| change kept | GIFT-Eval |
|:--|--:|
| V0: patch Transformer, point forecast | 1.103 |
| 9 quantiles, short contexts, 30M episodes | 0.966 |
| symmetric averaging: forecast `x` and `-x`, average the mirrored quantiles | 0.927 |
| encoder + predictor with future queries, median anchored on the last value | 0.895 |
| calendar seasonality generator, rebalanced mixture | 0.865 |
| full-horizon queries at inference, as in training | 0.855 |
| per-series mean / std + asinh normalization inside the model | 0.796 |
| training stage on contexts up to 8192 | 0.790 |
| half of the mixture from a Gaussian-process + causal-graph generator (CauKer) | 0.778 |
| horizon capped at twice the context | 0.772 |
| last training stage with more nested calendar cycles, 4096-step context | 0.767 |
| `tsfm_v4` (15.8M, 100 % synthetic): unified asymmetric blocks, patch=8, dual-scale + `diff_channel`, 21Q, fp32-guarded bf16, EMA, `clip0`, fixed short-context bucket, ctx 8192 | **0.737** |
| `tsfm_v4` zero-shot hybrid: + family-balanced `Salesforce/GiftEvalPretrain` (`cmip6`/`era5` collapsed from 75 % → 2.5 %) + multi-scale temporal decimation | **0.706** |

Most ideas did not survive their test: a JEPA latent-prediction loss, 7.5× more data, a causal
encoder, a deeper or two-resolution encoder, gated attention, loss reweighting, five other
generators, inference-context ensembles. The full list, with numbers, is in the
[experiment log](tsfm/reports/EXPERIMENTS.md) .

## Model

[`forecaster.py`](tsfm/src/tsfm/models/forecaster.py), about 150 lines.

- **Normalization.** Each series is rescaled from its visible history:
  `u = asinh((x - mean) / std)`. The asinh keeps spikes and heavy tails in a bounded range.
  The forecast is mapped back with the inverse.
- **Tokens.** The history is cut into patches of 16 steps. A residual MLP turns each patch,
  16 values and 16 observation-mask bits, into a 192-d token. Missing values are allowed anywhere.
- **Encoder.** Six pre-norm Transformer blocks: RMSNorm, bidirectional attention with RoPE
  (3 heads), SwiGLU.
- **Predictor.** Three more blocks over the encoded history plus learned future queries, one per
  16 future steps, up to 1024 steps in a single pass.
- **Head.** Each query becomes 16 steps × 9 quantiles (0.1 … 0.9). The median is the last
  observed value plus a learned offset; the other quantiles are the median ± cumulative softplus
  widths, so they cannot cross.
- **Inference.** Average the forecasts of `x` and `-x`, always query 1024 steps and keep the first
  `h`, use the last 4096 steps of context.

## Training

Three stages, each starting from the weights of the previous one, with the pinball loss over the
9 quantiles, AdamW, cosine decay, batch 64, fp32.

| stage | config | episodes | peak lr | what changes |
|:--|:--|--:|--:|:--|
| pretrain | [`pretrain.yaml`](tsfm/configs/pretrain.yaml) | 4M | 1e-3 | half hand-written generators, half CauKer; contexts up to 2048 |
| long context | [`long_context.yaml`](tsfm/configs/long_context.yaml) | 1M | 3e-4 | contexts up to 8192 |
| finetune | [`finetune.yaml`](tsfm/configs/finetune.yaml) | 1M | 3e-4 | more nested calendar cycles |

About an hour of training on one L40S GPU. The generators are described in the
[data guide](docs/data.md).

## Reproduce

```bash
cd tsfm
uv sync
uv run pytest -q
bash scripts/reproduce.sh          # three training stages + GIFT-Eval (needs a GPU)
SEED=1 bash scripts/reproduce.sh
```

Forecasting with a trained checkpoint:

```python
from tsfm.training.trainer import load_model
from tsfm.benchmarks.predictor import model_predictor

model = load_model("runs/seed0/finetune/last.pt")
predict = model_predictor(model, max_context=4096, full_horizon=True)
median, quantiles = predict(contexts, prediction_length=48, seasonality=24)  # contexts: list of 1-D arrays
```

Model weights are not stored in the repository.

## Repository

```
tsfm/src/tsfm/data/        synthetic generators, episodes, masks, augmentations, frozen suites
tsfm/src/tsfm/models/      the forecaster and its blocks
tsfm/src/tsfm/training/    on-the-fly data loader, trainer, loss, suite evaluation
tsfm/src/tsfm/benchmarks/  GIFT-Eval implementation and model wrapper
tsfm/configs/              training distributions and frozen suites
tsfm/scripts/              training and evaluation
tsfm/reports/              experiment log and GIFT-Eval results of the reported model
docs/                      data guide, evaluation protocol, figures
```

The code, reports and scripts of every past experiment are kept under the git tag
`archive-research`.

## License

[MIT](LICENSE). The GIFT-Eval reference files in `tsfm/benchmarks/gift_eval/reference/` are
Apache-2.0, Copyright (c) 2024 Salesforce, Inc. (see the `NOTICE` file there).
