"""Save the quantile forecasts of checkpoints on frozen suites, for ensemble and diagnostic analyses.

    python scripts/dump_quantiles.py --root data/holdouts/holdout_v2 --out runs/x/preds/holdout_v2 \
        teacher:0=runs/approach1/jepa_e0_n3_ctrl_long/best.pt teacher:1=runs/approach1/jepa_e0_n3_ctrl_long_s1/best.pt

Writes, under ``--out``:
- ``targets.npz``: per suite, the flat futures of every target series (``<suite>/y``, ``/mask``,
  ``/step`` = 1-based horizon step, ``/offsets`` into the flat arrays) and per series ``/episode``,
  ``/channel``, ``/scale`` (MASE scale of the full history), ``/family`` and the baseline MASE
  ``/naive``, ``/seasonal_naive``, ``/best``;
- ``<arm>_s<seed>.npz``: per suite ``<suite>/q`` [points, Q] float32, aligned with targets.npz;
- ``<arm>_s<seed>_single.csv``: per-series MASE of the single-pass median (no symmetrization),
  the setting of scripts/eval_paired.py, to check that this script reproduces its scores;
- ``<arm>_s<seed>.json``: checkpoint path, SHA-256, parameters, inference setting.

Same inference as scripts/eval_paired.py (full-horizon queries, history <= ``--max-context``,
normalized scale of the frozen batches) plus symmetric averaging, as in GIFT-Eval: the batch is
also forecast with every input value negated and ``q_tau = (q_tau(x) - q_{1-tau}(-x)) / 2``. The
model renormalizes each series by its median / MAD (and asinh, odd), so negating the normalized
input is the same as negating the raw series.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tsfm.data.evaluation import mae
from tsfm.training.evaluate import _baseline_scores, _rows, truncate_context
from tsfm.training.loader import FrozenBatchDataset, split_batch, to_torch
from tsfm.training.trainer import load_model, resolve_device

from eval_paired import sha256


def load_suite(suite_dir: Path, batch_size: int) -> tuple[list, list, list[str]]:
    ds = FrozenBatchDataset(suite_dir, batch_size)
    batches, rows = [], []
    for k in range(len(ds)):
        batch = ds[k]
        batches.append(batch)
        rows.append(_rows(batch, range(k * batch_size, k * batch_size + batch["input_values"].shape[0])))
    families = [ds.suite[r["episode"]].meta["family"] for rs in rows for r in rs]
    return batches, rows, families


def save_targets(path: Path, suites: dict) -> None:
    arrays = {}
    for s, (_, rows, families) in suites.items():
        flat = [r for rs in rows for r in rs]
        arrays[f"{s}/y"] = np.concatenate([r["y"] for r in flat]).astype(np.float32)
        arrays[f"{s}/mask"] = np.concatenate([r["mask"] for r in flat])
        arrays[f"{s}/step"] = np.concatenate([np.arange(1, r["H"] + 1) for r in flat]).astype(np.int16)
        arrays[f"{s}/offsets"] = np.cumsum([0] + [r["H"] for r in flat]).astype(np.int64)
        arrays[f"{s}/episode"] = np.array([r["episode"] for r in flat], np.int64)
        arrays[f"{s}/channel"] = np.array([r["c"] for r in flat], np.int64)
        arrays[f"{s}/scale"] = np.array([r["scale"] for r in flat], np.float64)
        arrays[f"{s}/family"] = np.array(families)
        for k, v in _baseline_scores(flat).items():
            arrays[f"{s}/{k}"] = v
    np.savez_compressed(path, **arrays)


@torch.no_grad()
def forecast(model, batches: list, rows: list, device, max_context: int) -> tuple[np.ndarray, list[float]]:
    """Symmetrized quantiles of every target series, flat [points, Q], and single-pass MASE per series."""
    min_horizon = getattr(getattr(model, "cfg", None), "max_horizon", 0)
    out, single = [], []
    for batch, rs in zip(batches, rows):
        batch = truncate_context(batch, max_context)
        inputs, _ = split_batch(to_torch(batch, device))
        horizon = max(batch["target_future"].shape[-1], min_horizon)
        q = model(**inputs, horizon=horizon)["quantiles"].float().cpu().numpy()
        neg = dict(inputs, input_values=-inputs["input_values"])
        qn = model(**neg, horizon=horizon)["quantiles"].float().cpu().numpy()
        qs = 0.5 * (q - qn[..., ::-1])
        m = q.shape[-1] // 2
        for r in rs:
            out.append(qs[r["b"], r["c"], : r["H"]])
            single.append(mae(r["y"], q[r["b"], r["c"], : r["H"], m], r["mask"]) / r["scale"])
    return np.concatenate(out).astype(np.float32), single


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="arm:seed=checkpoint")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=2048, help="the GIFT-Eval reference setting")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists())
    suites = {s: load_suite(root / s, args.batch_size) for s in names}
    save_targets(out / "targets.npz", suites)
    device = resolve_device(args.device)
    for spec in args.models:
        label, path = spec.split("=", 1)
        arm, seed = label.split(":")
        model = load_model(path, device).eval()
        levels = list(getattr(model, "quantile_levels", ()))
        if len(levels) != 9 or not np.allclose(levels, 1 - np.array(levels[::-1])):
            raise ValueError(f"{path}: quantile levels {levels} are not 9 levels symmetric around 0.5")
        name = f"{arm}_s{seed}"
        arrays = {}
        with open(out / f"{name}_single.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["suite", "episode", "channel", "mase"])
            for s, (batches, rows, _) in suites.items():
                q, single = forecast(model, batches, rows, device, args.max_context)
                if not (np.diff(q, axis=-1) >= -1e-5).all():
                    raise ValueError(f"{name} {s}: quantiles not ordered")
                arrays[f"{s}/q"] = q
                flat = [r for rs in rows for r in rs]
                w.writerows([s, r["episode"], r["c"], m] for r, m in zip(flat, single))
                print(f"{name:<14} {s:<22} series {len(flat):>5} points {len(q):>8} | "
                      f"single-pass median MASE {np.median(single):.4f}", flush=True)
        np.savez_compressed(out / f"{name}.npz", **arrays)
        meta = {"arm": arm, "seed": int(seed), "checkpoint": path, "sha256": sha256(path),
                "n_parameters": model.num_parameters(), "root": str(root), "suites": names,
                "quantile_levels": levels,
                "inference": f"full-horizon queries, context <= {args.max_context}, symmetric averaging "
                             "(x and -x in two passes), normalized scale of the frozen batches"}
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
