"""Quick 1-step random-walk level-anchoring probe (MAE / Naive MAE; 1.0 = optimal).

Used as a fast sanity gate (e.g. verifying bf16 mixed precision preserves anchoring).

    uv run python scripts/probe_rw.py --model runs/bf16_check/last.pt --device cuda
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tsfm.benchmarks.predictor import model_predictor
from tsfm.training.trainer import load_model, resolve_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024])
    ap.add_argument("--full-horizon", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-ratio", type=float, default=None, help="exit nonzero if any ratio exceeds this threshold")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    pred = model_predictor(
        model, device=device, batch_size=64, max_context=max(args.lengths),
        symmetric=args.symmetric, full_horizon=args.full_horizon,
    )

    ratios = {}
    for idx, L in enumerate(args.lengths):
        rng = np.random.default_rng(202600 + idx)
        steps = rng.standard_normal((args.n, L + 1)).astype(np.float32)
        walks = np.cumsum(steps, axis=1)
        ctxs = [walks[i, :L] for i in range(args.n)]
        y_true = walks[:, L]
        y_naive = walks[:, L - 1]
        y_hat = pred(ctxs, prediction_length=1, seasonality=1)
        y_med = y_hat[0][:, 0] if isinstance(y_hat, tuple) else y_hat[:, 0]
        ratio = float(np.abs(y_true - y_med).mean() / np.abs(y_true - y_naive).mean())
        ratios[str(L)] = round(ratio, 4)

    print(json.dumps({"model": args.model, "rw_1step_ratio": ratios}))
    if args.max_ratio is not None and any(v > args.max_ratio for v in ratios.values()):
        raise SystemExit(f"RW anchoring gate failed (> {args.max_ratio}): {ratios}")


if __name__ == "__main__":
    main()
