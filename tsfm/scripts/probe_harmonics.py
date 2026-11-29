"""Paired validation of fixed harmonic correction against a single N3 checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch

from tsfm.benchmarks.harmonics import forecast
from tsfm.benchmarks.predictor import model_predictor
from tsfm.data.evaluation import _ffill, mae, mase_scale
from tsfm.data.frozen import FrozenEpisodeSet
from tsfm.training.trainer import load_model


def run(suite, predict, count, candidate=forecast):
    data = FrozenEpisodeSet(suite)
    rows = []
    for i in np.random.default_rng(8201).choice(len(data), min(count, len(data)), replace=False):
        ep = data[int(i)]
        for c in ep.target_channels:
            length = ep.context_length
            x = np.where(ep.observed_mask[c, :length], ep.values[c, :length], np.nan)[-2048:]
            if np.isfinite(x).any() and ep.loss_mask[c].any():
                rows.append((x, ep.values[c, length:], ep.loss_mask[c]))
    preds, _ = predict([x for x, _, _ in rows], max(len(y) for _, y, _ in rows), 1)
    errors = []
    used = 0
    for (x, y, mask), pred in zip(rows, preds):
        base = pred[:len(y)]
        alt = candidate(x, len(y))
        used += alt is not None
        mixed = base if alt is None else (base + alt) / 2
        scale = mase_scale(_ffill(x, np.isfinite(x)))
        errors.append([mae(y, p, mask) / scale for p in (base, mixed)])
    return [len(rows), used, *np.median(errors, axis=0), *np.mean(errors, axis=0)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--local-ar", action="store_true")
    a = p.parse_args()
    candidate = forecast
    if a.local_ar:
        from tsfm.benchmarks.local_ar import forecast as candidate
    torch.set_num_threads(4)
    predict = model_predictor(load_model(a.checkpoint), batch_size=16, max_context=2048,
                              symmetric=False, full_horizon=True)
    print("suite,n,used,median_base,median_mixed,mean_base,mean_mixed", flush=True)
    for suite in sorted(a.root.glob("val2_*")):
        print(",".join(map(str, [suite.name, *run(suite, predict, a.count, candidate)])), flush=True)
