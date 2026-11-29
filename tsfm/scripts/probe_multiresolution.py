"""Paired synthetic evaluation with matched contexts and forecast horizons."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tsfm.benchmarks.multiresolution import multiresolution_predictor
from tsfm.benchmarks.predictor import model_predictor
from tsfm.data.evaluation import _ffill, mae, mase_scale
from tsfm.data.frozen import FrozenEpisodeSet
from tsfm.training.trainer import load_model


def compare(suite, predict, count):
    groups = defaultdict(list)
    data = FrozenEpisodeSet(suite)
    for idx in np.random.default_rng(8201).choice(len(data), min(count, len(data)), replace=False):
        ep = data[int(idx)]
        for c in ep.target_channels:
            n = ep.context_length
            hist = np.where(ep.observed_mask[c, :n], ep.values[c, :n], np.nan)
            if np.isfinite(hist[-2048:]).any() and ep.loss_mask[c].any():
                groups[ep.prediction_length].append((hist, ep.values[c, n:], ep.loss_mask[c]))
    errors = []
    for horizon, rows in groups.items():
        contexts = [r[0] for r in rows]
        base, _ = predict(contexts, horizon, 1)
        mixed, _ = multiresolution_predictor(predict)(contexts, horizon, 1)
        for i, (hist, target, mask) in enumerate(rows):
            hist = hist[-2048:]
            scale = mase_scale(_ffill(hist, np.isfinite(hist)))
            errors.append([mae(target, pred[i], mask) / scale for pred in (base, mixed)])
    assert np.isfinite(errors).all()
    return [len(errors), *np.median(errors, axis=0), *np.mean(errors, axis=0)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--count", type=int, default=128)
    a = p.parse_args()
    torch.set_num_threads(4)
    predict = model_predictor(load_model(a.checkpoint), batch_size=16, max_context=2048,
                              symmetric=False, full_horizon=True)
    print("suite,n,median_base,median_mixed,mean_base,mean_mixed", flush=True)
    for suite in sorted(a.root.glob("val2_*")):
        print(",".join(map(str, [suite.name, *compare(suite, predict, a.count)])), flush=True)
