"""Level-anchoring probes for a checkpoint (the V1 / V2 diagnosis, reproducible).

    uv run python scripts/probe_anchoring.py --model runs/approach1/jepa_e0/best.pt
    uv run python scripts/probe_anchoring.py --model runs/approach1/v1_gpu_8h/best.pt --no-gift

1. Random walks (synthetic, seed fixed): 1-step MAE of the median / naive MAE,
   for a few context lengths. The naive forecast is optimal here, so 1.00 is
   perfect anchoring (V1 fp32: 1.13, V2 first run: 2.42).
2. GIFT-Eval m4_daily / m4_weekly (short term): MASE with 128- vs 1024-point
   contexts (V1: longer context hurt these non-stationary series).
Single pass (no symmetric averaging) so the raw model is measured.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tsfm.benchmarks.gift_eval import all_configs, load_task, score
from tsfm.benchmarks.predictor import model_predictor
from tsfm.training.trainer import load_model, resolve_device


def random_walk_ratio(predict, n: int, context: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal((n, context + 1)).astype(np.float32)
    walks = steps.cumsum(1) + rng.uniform(-50, 50, (n, 1)).astype(np.float32)
    contexts, target = list(walks[:, :context]), walks[:, context]
    out = predict(contexts, 1, 1)
    point = out[0] if isinstance(out, tuple) else out
    model_mae = np.abs(point[:, 0] - target).mean()
    naive_mae = np.abs(walks[:, context - 1] - target).mean()
    return float(model_mae / naive_mae)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--contexts", type=int, nargs="*", default=[128, 512, 1024])
    ap.add_argument("--gift-root", default="data/gift_eval")
    ap.add_argument("--no-gift", action="store_true")
    ap.add_argument("--full-horizon", action="store_true", help="ask for max_horizon steps (training regime)")
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    res: dict[str, float] = {}
    for L in args.contexts:
        predict = model_predictor(model, device, max_context=L, symmetric=False, full_horizon=args.full_horizon)
        res[f"rw_1step_ratio_L{L}"] = r = random_walk_ratio(predict, args.n, L)
        print(f"random walk, context {L:>5}: 1-step MAE / naive = {r:.3f}")
    if not args.no_gift:
        for cfg in all_configs():
            if cfg.term != "short" or cfg.key not in ("m4_daily", "m4_weekly"):
                continue
            task = load_task(args.gift_root, cfg)
            for L in (128, 1024):
                fc = model_predictor(model, device, max_context=L, symmetric=False, full_horizon=args.full_horizon)(
                    task.contexts, task.prediction_length, task.seasonality)
                fc, fq = fc if isinstance(fc, tuple) else (fc, None)
                res[f"{cfg.key}_mase_L{L}"] = m = score(task, fc, fq)["MASE"]
                print(f"{cfg.config_name:<24} context {L:>5}: MASE {m:.3f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
