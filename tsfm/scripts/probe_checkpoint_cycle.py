"""Paired seasonal-anchor pilot on a fixed random sample of each frozen suite."""
import argparse

import numpy as np
import torch

from pathlib import Path
from probe_seasonal_anchor import cycle
from tsfm.benchmarks.predictor import model_predictor
from tsfm.data.evaluation import _ffill, mae, mase_scale
from tsfm.data.frozen import FrozenEpisodeSet
from tsfm.training.trainer import load_model


def evaluate(suite, predict, count):
    dataset = FrozenEpisodeSet(suite)
    rows = []
    for idx in np.random.default_rng(3011).choice(len(dataset), count, replace=False):
        ep = dataset[int(idx)]
        length, horizon = ep.context_length, ep.prediction_length
        for channel in ep.target_channels:
            mask = ep.observed_mask[channel, :length][-2048:]
            target_mask = ep.loss_mask[channel]
            if not mask.any() or not target_mask.any():
                continue
            raw = np.where(mask, ep.values[channel, :length][-2048:], np.nan)
            cut = min(horizon, len(raw) // 3)
            rows.append((raw, cut, ep.values[channel, length:], target_mask))
    # All checkpoint calls use full-horizon queries. Slice to each target length.
    predictions, _ = predict([r[0] for r in rows], max(len(r[2]) for r in rows), 1)
    valid = [i for i, (x, cut, _, _) in enumerate(rows)
             if cut >= 2 and np.isfinite(x[:-cut]).any() and np.isfinite(x[-cut:]).any()]
    past_predictions, _ = predict([rows[i][0][:-rows[i][1]] for i in valid],
                                  max(rows[i][1] for i in valid), 1)
    select = set()
    for i, pred in zip(valid, past_predictions):
        raw, cut, _, _ = rows[i]
        past, test = raw[:-cut], raw[-cut:]
        visible = np.isfinite(test)
        seasonal = cycle(_ffill(past, np.isfinite(past)), cut)
        if mae(test, seasonal, visible) < mae(test, pred[:cut], visible):
            select.add(i)
    scores = []
    for i, (raw, cut, target, mask) in enumerate(rows):
        hist = _ffill(raw, np.isfinite(raw))
        scale = mase_scale(hist)
        model = mae(target, predictions[i, :len(target)], mask) / scale
        seasonal = mae(target, cycle(hist, len(target)), mask) / scale
        scores.append((model, seasonal, min(model, seasonal), seasonal if i in select else model))
    scores = np.asarray(scores)
    assert np.isfinite(scores).all()
    return [len(rows), len(select), int(sum(scores[:, 1] < scores[:, 0])), *np.median(scores, axis=0)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    predict = model_predictor(load_model(str(args.checkpoint), "cpu"), max_context=2048,
                              full_horizon=True, symmetric=False, batch_size=16)
    print("suite,n,selected,cycle_wins,model,cycle,oracle,selector", flush=True)
    for suite in sorted(args.root.glob("val2_*")):
        print(",".join(map(str, [suite.name, *evaluate(suite, predict, args.count)])), flush=True)
