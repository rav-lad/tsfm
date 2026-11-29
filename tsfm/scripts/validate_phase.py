"""Score a checkpoint on independent synthetic episodes (same split across checkpoints)."""
import argparse
from pathlib import Path

import numpy as np
import torch

from tsfm.benchmarks.predictor import model_predictor
from tsfm.data.dataset import SyntheticEpisodeSource
from tsfm.data.evaluation import _ffill, mae, mase_scale
from tsfm.data.holdouts import suite_configs
from tsfm.training.trainer import load_model


def evaluate(predict, config, split, n):
    source = SyntheticEpisodeSource(config, split=split)
    rows = []
    for i in range(n):
        ep = source.episode(i)
        for c in ep.target_channels:
            length = ep.context_length
            visible = ep.observed_mask[c, :length]
            history = np.where(visible, ep.values[c, :length], np.nan)[-2048:]
            if np.isfinite(history).any() and ep.loss_mask[c].any():
                rows.append((history, ep.values[c, length:], ep.loss_mask[c]))
    predictions, _ = predict([x for x, _, _ in rows], max(len(y) for _, y, _ in rows), 1)
    errors = []
    for (x, y, mask), pred in zip(rows, predictions):
        scale = mase_scale(_ffill(x, np.isfinite(x)))
        errors.append(mae(y, pred[:len(y)], mask) / scale)
    assert np.isfinite(errors).all()
    return len(errors), np.median(errors), np.mean(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--count", type=int, default=192)
    a = p.parse_args()
    torch.set_num_threads(3)
    predict = model_predictor(load_model(a.checkpoint), batch_size=16, max_context=2048,
                              symmetric=False, full_horizon=True)
    _, suites = suite_configs("configs/holdout_v2.yaml")
    print("suite,n,median,mean", flush=True)
    for name, suite in suites.items():
        result = evaluate(predict, suite["config"], "val_ood/phase_eval_" + name, a.count)
        print(",".join(map(str, [name, *result])), flush=True)
