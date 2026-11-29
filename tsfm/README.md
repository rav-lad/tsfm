# tsfm — package

Synthetic data pipeline, forecaster, training loop and GIFT-Eval benchmark of the project.
Overview and results: [`../README.md`](../README.md). Data specification:
[`../docs/data_reference.md`](../docs/data_reference.md). Experiment log:
[`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md).

```bash
uv sync                                                     # CPU, or CUDA on Linux
uv run pytest -q
uv run python scripts/build_holdouts.py                     # frozen val_* suites -> data/holdouts/holdout_v1/
uv run python scripts/build_holdouts.py --holdout configs/holdout_v2.yaml --out data/holdouts/holdout_v2
uv run python scripts/eval_gift.py --download               # GIFT-Eval (1.6 GB) -> data/gift_eval/

bash scripts/run_experiment.sh jepa_e0_n3                   # train + GIFT-Eval + suites + probe
uv run python scripts/train.py --help                       # every TrainConfig field is a flag
uv run python scripts/eval_gift.py --model runs/approach1/jepa_e0_n3_long/best.pt --max-context 2048 \
    --full-horizon --out-dir reports/gift_eval/approach1    # -> <run>_best_sym_fh.{csv,md}
uv run python scripts/eval_suites.py --models runs/approach1/jepa_e0_n3_long/best.pt   # capability suites
uv run python scripts/analyze_gift.py --summary reports/gift_eval/approach1/*_fh.csv   # rel. MASE / WQL
uv run python scripts/analyze_gift.py --compare a.csv b.csv                            # paired per-config
uv run python scripts/probe_anchoring.py --model <ckpt> --full-horizon                  # random-walk 1-step probe
uv run python scripts/probe_horizon.py --model <ckpt>                                   # horizon consistency
uv run python scripts/inspect_samples.py --config configs/train_v6.yaml                 # sample grids
uv run python scripts/audit_dataset.py --n 5000                                         # stats + baselines per kind
uv run python scripts/evaluate_baselines.py                                             # baseline scores on the suites
```

## Layout

| path | content |
|---|---|
| `src/tsfm/data/` | episode contract, deterministic per-sample RNG, masks, leak-free normalization, collate, frozen suites |
| `src/tsfm/data/generators/` | G1–G8 (training mix) and G9 SARIMA (held-out simulator of `val2_external`) |
| `src/tsfm/data/multivariate.py` | relational generator (TARGET / PAST_ONLY / KNOWN_FUTURE roles), used by the multivariate suites |
| `src/tsfm/models/jepa.py` | the forecaster E0 and its options (normalizations, causal encoder, dense loss, anchor mix) |
| `src/tsfm/models/layers.py` | RoPE attention, SwiGLU, pre-norm block, batch-level forward with rollout |
| `src/tsfm/models/__init__.py` | `MODEL_PRESETS`: `jepa_e0_n3` (best) and the variants under test |
| `src/tsfm/training/` | DataLoader over the on-the-fly stream, trainer, pinball loss, suite evaluation |
| `src/tsfm/benchmarks/` | GIFT-Eval (windows, metrics, seasonality rules, official references) and the model wrapper |

## Configs

| file | role |
|---|---|
| `data_v0.yaml` | univariate mix without holdout exclusions (tests, data inspection) |
| `data_v1.yaml` | base priors: holdout exclusions, multivariate, curriculum |
| `train_v6.yaml` | **training distribution** of the best model (data_v1, univariate, contexts 32–2048, horizons 24–1024, G8 at 20 %) |
| `train_long.yaml` | long-context post-training (train_v6 with contexts up to 8192, one bucket per batch) |
| `holdout_v1.yaml` | frozen suites as overlays of data_v1 (table below) |
| `holdout_v2.yaml` | 12 capability suites as overlays of train_v6 (random walk, AR, seasonal, multi-seasonal, regime shift, intermittent, heavy-tailed, short / long context, short / long horizon, unseen SARIMA) |

| suite (holdout_v1) | type | what is held out of training |
|---|---|---|
| `val_id`, `val_mv_id` | H1 | nothing (new draws, uni / multivariate) |
| `val_ood_noise` | H2 | `extreme_noise` regime |
| `val_ood_period` | H2 | seasonal periods with P/L in [0.10, 0.14] |
| `val_ood_horizon` | H2 | horizon 384 |
| `val_ood_kinds` | H3 | `chirp` waveform (G2), `bursts` (G6) |
| `val_ood_relation` | H3 | cointegration (R7) |
| `test_syn_*` | final | built only with `--include-test`, for final reporting |

## Python API

```python
from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.frozen import FrozenEpisodeSet

src = SyntheticEpisodeSource(load_config("configs/train_v6.yaml"), split="train")
batch = collate_episodes([src.episode(i) for i in range(64)], pad_to_multiple=32)
# batch["target_future"] is a label: send it to the loss, never to model.forward

val = FrozenEpisodeSet("data/holdouts/holdout_v1/val_id")   # refuses to load if hashes differ
```

Workers generate and collate whole batches; batch `k` always holds sample ids
`[k*B, (k+1)*B)`, whatever `num_workers`, so resuming is skipping batches.

```python
from tsfm.training import make_train_loader, split_batch, to_torch
from tsfm.training.trainer import load_model
from tsfm.benchmarks.predictor import model_predictor

loader = make_train_loader("configs/train_v6.yaml", batch_size=64, num_workers=8, start_batch=steps_done)
for batch in loader:
    inputs, labels = split_batch(to_torch(batch, device))     # labels: target_future, loss_mask
    out = model(**inputs)                                      # never sees labels

model = load_model("runs/approach1/jepa_e0_n3_long/best.pt")
predict = model_predictor(model, max_context=2048, full_horizon=True)
median, quantiles = predict(list_of_numpy_contexts, prediction_length=48, seasonality=24)
```

Sources are `[T, C]`; episodes and batches are `[C, L+H]`. `data/` and `runs/` are generated
and git-ignored.
