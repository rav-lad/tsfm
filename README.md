<h1 align="center">tsfm</h1>

<p align="center">
  Compact time-series foundation models (4.25M to 15.8M parameters), trained on synthetic data,<br>
  optionally with public pretraining series, and evaluated zero-shot on
  <a href="https://huggingface.co/datasets/Salesforce/GiftEval">GIFT-Eval</a> and
  <a href="https://github.com/autogluon/fev">fev-bench</a>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GIFT--Eval%20test%20(100%25%20synth)-0.737-2a78d6" alt="GIFT-Eval test, 100% synthetic, relative MASE 0.737">
  <img src="https://img.shields.io/badge/GIFT--Eval%20test%20(hybrid)-0.706-1f9d55" alt="GIFT-Eval test, hybrid, relative MASE 0.706">
  <img src="https://img.shields.io/badge/fev--bench%20rel.%20SQL%20(hybrid)-0.556-1f9d55" alt="fev-bench relative SQL 0.556">
  <img src="https://img.shields.io/badge/parameters-4.25M--15.8M-52514e" alt="4.25M to 15.8M parameters">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52514e" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/assets/architecture.svg" width="100%" alt="Animated diagram of TSFM v6.1 and v7-10M: the history is normalized and cut into patches of 4, 8 or 16 steps, 12 asymmetric blocks process history and future queries, and a shared head outputs monotone quantiles.">
</p>

The project has two tracks, both evaluated **zero-shot** (no fitting on the evaluated series):

- **100 % synthetic**: every training series comes from a generator and is drawn on the fly.
- **Hybrid**: synthetic data mixed with family-balanced public series
  ([`Salesforce/GiftEvalPretrain`](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)),
  which its authors publish as separate from the GIFT-Eval test data.

On the official GIFT-Eval `test` split (97 configurations), the best synthetic model scores
**0.737 relative MASE** and the best hybrid one **0.706**, both 15.8M parameters. Later work, measured
on the development split only, brought a 9.99M model close to the 15.8M one.

The repository covers the whole chain: synthetic generators, real-data packing, models, training, a
re-implementation of GIFT-Eval checked against the official scorer, a fev-bench runner, and the
experiment log.

## Results

Lower is better everywhere. `test`, `dev_clean` and `fev-bench` are three different protocols: their
numbers must not be compared with each other.

### GIFT-Eval, official `test` split (97 configurations)

<p align="center"><img src="docs/assets/gift_eval.svg" width="100%" alt="GIFT-Eval test relative MASE by model: Timestral-28M 0.678, Timestral-5M 0.705, TimesFM-2.5 0.705, tsfm_v4 hybrid 0.706, tsfm_v4 synthetic 0.737, tsfm V1 0.767, Chronos-Bolt-Small 0.822, Seasonal Naive 1.000, Naive 1.270"></p>

| model | parameters | training data | MASE all | short | medium | long | WQL |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Timestral-28M | 28M | — | 0.678 | 0.652 | 0.701 | 0.725 | 0.461 |
| Timestral-5M | 5M | — | 0.705 | 0.673 | 0.737 | 0.759 | 0.479 |
| TimesFM-2.5 | 200M | — | 0.705 | | | | 0.490 |
| **tsfm_v4 Hybrid S2** | **15.78M** | **synthetic + GiftEvalPretrain** | **0.706** | **0.689** | **0.715** | **0.744** | **0.484** |
| **tsfm_v4 Synth Long+** | **15.78M** | **100 % synthetic** | **0.737** | **0.724** | **0.738** | **0.772** | **0.508** |
| **tsfm V1** (2 seeds) | **4.25M** | **100 % synthetic** | **0.767** | **0.737** | **0.795** | **0.823** | **0.537** |
| Chronos-Bolt-Small | 48M | real + synthetic | 0.822 | 0.742 | 0.920 | 0.962 | 0.577 |
| Seasonal Naive | | | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive | | | 1.270 | 1.143 | 1.463 | 1.453 | 1.591 |

Reference models use official leaderboard numbers. Reports:
[v4 hybrid](tsfm/reports/gift_eval/tsfm_v4_hybrid_s2_test.md),
[v4 synthetic](tsfm/reports/gift_eval/tsfm_v4_synth_long_test.md),
[V1 seed 0](tsfm/reports/gift_eval/tsfm_seed0.md), [seed 1](tsfm/reports/gift_eval/tsfm_seed1.md).

**V4 Hybrid S3, V6.1 Synth and V6.1 Hybrid have not been evaluated on `test`.**

### GIFT-Eval, `dev_clean` split (96 configurations, development)

`dev_clean` windows end before the earliest test region of each dataset family. All choices since
late December were made on it. One seed per row.

| model | parameters | training data | MASE all | short | medium | long | WQL |
|:--|--:|:--|--:|--:|--:|--:|--:|
| B0 / V1 | 4.25M | synthetic | 0.7703 | | | | |
| V2 Full | 5.71M | synthetic | 0.7595 | | | | 0.6050 |
| V3 Phase A | 7.90M | synthetic | 0.7339 | | | | 0.5845 |
| V3 Phase B (multivariate) | 9.21M | synthetic | 0.7253 | | | | 0.5764 |
| V4 Synth Long+ | 15.78M | synthetic | 0.7183 | | | | 0.5733 |
| V6.1 Synth | 9.99M | synthetic | 0.7173 | 0.7167 | 0.6995 | 0.7371 | 0.5756 |
| V5 Full (causal DHF) | 10.13M | hybrid | 0.7062 | | | | 0.5592 |
| V4 Hybrid S1 | 15.78M | hybrid | 0.7026 | | | | 0.5565 |
| V4 Hybrid S2 | 15.78M | hybrid | 0.6986 | | | | 0.5522 |
| V6.1 Hybrid S3 | 9.99M | hybrid | 0.6929 | 0.6898 | **0.6786** | **0.7154** | 0.5487 |
| **V4 Hybrid S3** | **15.78M** | **hybrid** | **0.6909** | **0.6811** | 0.6840 | 0.7241 | **0.5486** |

V6.1 Hybrid S3 has a lower MASE than V4 Hybrid S3 on 57 of the 96 configurations and on medium and
long horizons, with 37 % fewer parameters. It is slightly behind overall, mostly on short horizons.

### fev-bench (100 tasks)

<p align="center"><img src="docs/assets/fev_bench.svg" width="100%" alt="fev-bench relative SQL and relative MASE on all 100 tasks and on the 61 unseen tasks, for V4 Synth Long+, V6.1 Synth, V5 Full, V6.1 Hybrid and V4 Hybrid S3"></p>

| model | parameters | rel. SQL, 100 tasks | rel. MASE, 100 tasks | rel. SQL, 61 unseen | rel. MASE, 61 unseen |
|:--|--:|--:|--:|--:|--:|
| V4 Synth Long+ | 15.78M | 0.5967 | 0.7284 | 0.5764 | 0.7009 |
| V6.1 Synth | 9.99M | 0.5960 | 0.7264 | 0.5732 | 0.6954 |
| V5 Full | 10.13M | 0.5726 | 0.7027 | 0.5520 | 0.6751 |
| V4 Hybrid S2 | 15.78M | 0.5656 | 0.6931 | 0.5442 | 0.6647 |
| V6.1 Hybrid S3 | 9.99M | 0.5603 | 0.6878 | 0.5389 | 0.6589 |
| V4 Hybrid S3 | 15.78M | 0.5561 | 0.6826 | 0.5358 | 0.6551 |

No task failed. Both hybrid S3 models beat Seasonal Naive on every task. Two caveats: the Seasonal
Naive reference is a point forecast, which flatters the SQL of a probabilistic model, and the
"unseen" filter compares dataset names with GiftEvalPretrain and GIFT-Eval, not values.

### Synthetic capability suites (V1, 4.25M)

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

<p align="center"><img src="docs/assets/progress.svg" width="100%" alt="Two curves of GIFT-Eval relative MASE: on the test split from V0 1.103 to V4 Hybrid S2 0.706, and on the dev_clean split from B0 0.770 to V4 Hybrid S3 0.691"></p>

Most ideas did not survive their test: a JEPA latent-prediction loss, 7.5× more data, a causal
encoder, gated attention, and more. The list, with numbers, is in the
[experiment log](tsfm/reports/EXPERIMENTS.md).

## Model

Two model files: [`forecaster.py`](tsfm/src/tsfm/models/forecaster.py) (V1 to V4) and
[`forecaster_v6.py`](tsfm/src/tsfm/models/forecaster_v6.py) (multi-patch).

| preset | parameters | patch | layers × width | quantiles | status |
|:--|--:|:--|:--|--:|:--|
| `tsfm` | 4.25M | 16 | 6 encoder + 3 predictor × 192 | 9 | V1 |
| `tsfm_v4` | 15.78M | 8 | 12 × 320 | 21 | best scores so far |
| `tsfm_v6_1` | 9.99M | 4, 8, 16 | 12 × 256 | 21 | best 10M scores |
| `tsfm_v7_10m` | 9.98M | 4, 8, 16 | 12 × 256 | 41 | training in progress, no score yet |

The v6.1 / v7 design:

- **Normalization** in fp32: per-series mean and std of the visible history, then `asinh`; a second
  normalization over the last 256 steps, a velocity channel `du` and the observation mask.
- **Tokens**: one residual MLP per patch size. Contexts go up to 32,768 steps.
- **Blocks**: 12 asymmetric blocks. History tokens attend to each other in both directions; future
  queries attend to the history and causally to earlier queries, so a forecast does not depend on how
  many steps were requested (`K`-invariance).
- **Head**: shared trunk, one projection per patch size, a causal smoothing convolution, anchored on
  the last observed value. Quantiles are cumulative softplus widths and cannot cross.
- **Inference**: smart multi-patch (average the patch sizes suited to the context length) and
  symmetric averaging of `x` and `-x`.

## Training

Each stage starts from the previous one's weights (pinball loss, AdamW, cosine decay, EMA, fp32-guarded
bf16).

- **Synthetic curriculum**: hand-written generators plus Gaussian-process + causal-graph series, with
  contexts and horizons growing across stages. See the [data guide](docs/data.md).
- **Hybrid stages**: real series are drawn with family balancing (yearly climate folders are collapsed
  into one family), so that no large family dominates.
- **Multi-frequency augmentation**: a long series is downsampled by point decimation or block means
  (for example hourly to daily).
- **Extra loss terms**: `linear_loss_weight` blends a linear-space pinball loss into the `asinh` one;
  `short_horizon_weight` adds weight to the first steps of long horizons.

## Reproduce

```bash
cd tsfm
uv sync
uv run pytest -q
bash scripts/reproduce.sh                  # V1: three synthetic stages + GIFT-Eval (needs a GPU)
bash scripts/run_v4_synth.sh               # V4, synthetic
bash scripts/run_v6_1_dual.sh              # V6.1, synthetic and hybrid (downloads GiftEvalPretrain)
```

Evaluation of a checkpoint:

```bash
uv run python scripts/eval_gift.py --download
uv run python scripts/eval_gift.py --model <ckpt> --split dev_clean --name <name> \
    --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch --clip-nonnegative
uv run --with fev python scripts/eval_fev.py --model <ckpt> --name <name> \
    --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch --clip-nonnegative \
    --pretrain-manifest <packed_corpus>/manifest.json
```

Forecasting from Python (V1 checkpoint):

```python
from tsfm.training.trainer import load_model
from tsfm.benchmarks.predictor import model_predictor

model = load_model("runs/seed0/finetune/last.pt")
predict = model_predictor(model, max_context=4096, full_horizon=True)
median, quantiles = predict(contexts, prediction_length=48, seasonality=24)  # contexts: list of 1-D arrays
```

Model weights are not stored in the repository.

## Protocol and limits

- **One seed** per model since V2; differences of a few thousandths are within noise (V1 seed spread
  was 0.002 to 0.007).
- **`test` and `dev_clean` are separate.** Model choices since late December used `dev_clean`; `test`
  has now been consulted once for the V4 champions, and earlier V0 to V1 choices also looked at it.
- **fev-bench** uses a point-forecast Seasonal Naive reference, and its 0-overlap subset is filtered
  by dataset name.
- Details: [evaluation protocol](docs/evaluation.md).

## Repository

```
tsfm/src/tsfm/data/        synthetic generators, real-corpus packing, episodes, frozen suites
tsfm/src/tsfm/models/      forecaster.py, forecaster_v5.py, forecaster_v6.py, blocks
tsfm/src/tsfm/training/    data loader, trainer, suite evaluation
tsfm/src/tsfm/benchmarks/  GIFT-Eval implementation and model wrapper
tsfm/configs/              training distributions and frozen suites
tsfm/scripts/              training, data download, GIFT-Eval and fev-bench evaluation
tsfm/tests/                tests
tsfm/reports/              experiment log and GIFT-Eval results
docs/                      data guide, evaluation protocol, figures
```

The code, reports and scripts of earlier experiments are kept under the git tag `archive-research`.

## License

[MIT](LICENSE). The GIFT-Eval reference files in `tsfm/benchmarks/gift_eval/reference/` are
Apache-2.0, Copyright (c) 2024 Salesforce, Inc. (see the `NOTICE` file there).
