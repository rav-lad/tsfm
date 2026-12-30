# tsfm — package

Overview and results: [`../README.md`](../README.md) ·
data: [`../docs/data.md`](../docs/data.md) ·
evaluation: [`../docs/evaluation.md`](../docs/evaluation.md) ·
experiments: [`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md).

```bash
uv sync                                        # CPU, or CUDA on Linux
uv run pytest -q
bash scripts/reproduce.sh                      # V1 (4.25M) + GIFT-Eval
```

Model presets (`train.py --model`): `tsfm` (V1, 4.25M), `tsfm_v4` (15.78M), `tsfm_v6_1` (9.99M,
patches 4/8/16), `tsfm_v7_10m` (9.98M, 41 quantiles; training in progress, no score yet).

Step by step:

```bash
uv run python scripts/build_holdouts.py                                   # suites used for best.pt
uv run python scripts/build_holdouts.py --holdout configs/holdout_v2.yaml --out data/holdouts/holdout_v2
uv run python scripts/eval_gift.py --download                             # GIFT-Eval (1.6 GB)
uv run python scripts/download_gift_pretrain.py --max-total-gb 10         # real series for hybrid stages
uv run python scripts/train.py --help                                     # every TrainConfig field is a flag
uv run python scripts/eval_gift.py --model <ckpt> --max-context 4096 --full-horizon         # V1
uv run python scripts/eval_gift.py --model <ckpt> --split dev_clean \
    --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch --clip-nonnegative            # v6.1 / v7
uv run --with fev python scripts/eval_fev.py --model <ckpt> --name <name> \
    --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch                               # fev-bench
uv run python scripts/eval_suites.py --models <ckpt>                      # capability suites
uv run python scripts/analyze_gift.py --summary reports/gift_eval/*.csv   # rel. MASE / WQL
uv run python scripts/analyze_gift.py --compare a.csv b.csv               # paired, per configuration
uv run python scripts/inspect_samples.py --config configs/finetune.yaml   # sample grids
```

Full multi-stage recipes are the `scripts/run_*.sh` files, for example `run_v6_1_dual.sh` and
`run_v7_flagship_10m.sh`.

[`scripts/validate_gluonts.py`](scripts/validate_gluonts.py) cross-checks the evaluator against the
official GluonTS scorer (separate environment, see its docstring). `data/` and `runs/` are generated
and git-ignored.

## Python API

```python
from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config

src = SyntheticEpisodeSource(load_config("configs/finetune.yaml"), split="train")
batch = collate_episodes([src.episode(i) for i in range(64)], pad_to_multiple=32)
# batch["target_future"] is a label: send it to the loss, never to model.forward
```

Workers generate and collate whole batches; batch `k` always holds the same sample ids whatever
`num_workers`, so resuming a run is skipping batches.
