"""Train the patch forecaster on the on-the-fly synthetic stream.

    uv run python scripts/train.py --total-episodes 4000000          # N3 on train_v6 (the defaults)
    uv run python scripts/train.py --total-episodes 20000 --run-dir runs/smoke
    uv run python scripts/train.py --run-dir runs/approach1/jepa_e0_n3 --resume   # continue from last.pt
    uv run python scripts/train.py --data-config configs/train_long.yaml --init-from runs/approach1/jepa_e0_n3/best.pt         --lr 3e-4 --warmup-steps 200 --total-episodes 1000000 --run-dir runs/approach1/jepa_e0_n3_long   # best model

``scripts/run_experiment.sh`` wraps this with the evaluations.

Every TrainConfig field is a flag (``--batch-size``, ``--lr``, ``--val-suites val_id val_ood_noise`` ...).
After training, all val_* suites are scored and written to <run_dir>/eval.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import typing
from pathlib import Path

# one BLAS / OpenMP thread per process, set before numpy / torch are imported: on Linux the
# DataLoader forks its workers, which inherit the thread pools of this process (48 vCPUs x 44
# workers oversubscribed a cloud VM). Explicit user settings win.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from tsfm.training.trainer import Trainer, TrainConfig  # noqa: E402


def _add_flags(ap: argparse.ArgumentParser) -> None:
    hints = typing.get_type_hints(TrainConfig)
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        hint = hints[f.name]
        if hint is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif typing.get_origin(hint) is list:
            ap.add_argument(flag, nargs="*", default=default)
        else:
            base = next((t for t in typing.get_args(hint) if t is not type(None)), hint)
            ap.add_argument(flag, type=base, default=default)


def main() -> None:
    ap = argparse.ArgumentParser()
    _add_flags(ap)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    args = vars(ap.parse_args())
    resume = args.pop("resume")
    final_eval = not args.pop("no_final_eval")

    trainer = Trainer(TrainConfig(**args), resume=resume)
    trainer.train()
    if trainer.step < trainer.total_steps:
        print(f"session stopped at step {trainer.step}/{trainer.total_steps}; continue with --resume")
    elif final_eval:
        root = Path(trainer.cfg.val_root)
        suites = sorted(p.name for p in root.iterdir() if p.name.startswith("val_") and (p / "manifest.json").exists())
        print("final evaluation (full suites):")
        results = trainer.evaluate(suites, max_batches=None)
        (trainer.run_dir / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"-> {trainer.run_dir / 'eval.json'}")


if __name__ == "__main__":
    main()
