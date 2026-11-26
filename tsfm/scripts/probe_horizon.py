"""Forecast-horizon consistency probe (roadmap §5.3).

    uv run python scripts/probe_horizon.py --model runs/approach1/jepa_e0_v6/best.pt

The JEPA predictor attends jointly over [history ; K future queries] with
K = ceil(horizon / patch_size), so the first steps may depend on the requested
horizon. For the same histories, forecast with each requested horizon H and compare
the first ``k`` steps with the H = 1024 forecast:

- disagreement: mean |median(H)[:k] - median(1024)[:k]| / scale, scale = mean |x_t - x_{t-1}|
  of the history (so 1.0 = one typical step);
- MASE of the first ``k`` steps against the truth, per requested H (does the
  disagreement cost accuracy?), and [q0.1, q0.9] coverage.

Data: the frozen val_id suite (synthetic, first k = 24 future steps exist in every
episode) and a few GIFT-Eval short configs (k = their prediction length).
Single pass (no symmetric averaging) so the raw model is measured.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tsfm.benchmarks.gift_eval import all_configs, load_task, seasonal_error
from tsfm.benchmarks.predictor import model_predictor
from tsfm.data.frozen import FrozenEpisodeSet
from tsfm.training.trainer import load_model, resolve_device

HORIZONS = (16, 24, 48, 96, 192, 336, 720, 1024)


def val_id_series(suite: str, n: int, k: int) -> tuple[list[np.ndarray], np.ndarray, list[int]]:
    contexts, truths, seasons = [], [], []
    for ep in FrozenEpisodeSet(suite):
        t = int(ep.target_channels[0])
        hist = np.where(ep.observed_mask[t, : ep.context_length], ep.values[t, : ep.context_length], np.nan)
        fut = np.where(ep.loss_mask[t], ep.future()[t], np.nan)[:k]
        if len(fut) < k:
            continue
        contexts.append(hist.astype(np.float32))
        truths.append(fut)
        seasons.append(1)
        if len(contexts) == n:
            break
    return contexts, np.stack(truths), seasons


def probe(predict, contexts, truth, season: int, k: int, horizons) -> dict[str, dict[str, float]]:
    scale = np.array([max(seasonal_error(c, season), 1e-8) for c in contexts])
    res, ref = {}, None
    outs = {H: predict(contexts, max(H, k), season) for H in horizons}
    ref_med = outs[max(horizons)][0][:, :k]
    for H in horizons:
        med, q = outs[H]
        med, q = med[:, :k], q[:, :k]
        err = np.abs(med - truth) / scale[:, None]
        ok = np.isfinite(truth)
        cover = ((truth >= q[..., 0]) & (truth <= q[..., -1]))[ok].mean()
        res[str(H)] = {
            "disagreement_vs_1024": float(np.nanmean(np.abs(med - ref_med) / scale[:, None])),
            "mase": float(np.nanmean(np.where(ok, err, np.nan))),
            "coverage_80": float(cover),
        }
    return res


def show(title: str, res: dict, k: int) -> None:
    print(f"\n{title} (first {k} steps)\n| requested H | disagreement vs 1024 | MASE | coverage 80% |\n|---:|---:|---:|---:|")
    for H, r in res.items():
        print(f"| {H} | {r['disagreement_vs_1024']:.4f} | {r['mase']:.4f} | {r['coverage_80']:.1%} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--suite", default="data/holdouts/holdout_v1/val_id")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--gift-root", default="data/gift_eval")
    ap.add_argument("--gift", nargs="*", default=["m4_hourly", "m4_weekly", "m4_daily", "us_births", "ett1"])
    ap.add_argument("--out")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    predict = model_predictor(model, device, max_context=args.max_context, symmetric=False)
    out = {}
    contexts, truth, _ = val_id_series(args.suite, args.n, args.k)
    out["val_id"] = probe(predict, contexts, truth, 1, args.k, HORIZONS)
    show(f"val_id, {len(contexts)} episodes", out["val_id"], args.k)
    for cfg in all_configs():
        if cfg.term != "short" or cfg.key not in args.gift:
            continue
        task = load_task(args.gift_root, cfg)
        k = task.prediction_length
        hs = tuple(h for h in HORIZONS if h >= 16)
        out[cfg.config_name] = r = probe(predict, task.contexts, task.labels.astype(np.float32), task.seasonality, k, hs)
        show(f"{cfg.config_name}, {len(task.contexts)} series, season {task.seasonality}", r, k)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
