"""CPU diagnostic: last value vs median of up to three aligned cycles."""
import argparse
from pathlib import Path

import numpy as np

from tsfm.data.evaluation import _ffill, best_seasonal_lag, mae, mase_scale
from tsfm.data.frozen import FrozenEpisodeSet


def cycle(history, horizon):
    lag = min(len(history), best_seasonal_lag(history))
    count = min(3, len(history) // lag)
    template = np.median(history[-count * lag:].reshape(count, lag), axis=0)
    return np.resize(template, horizon)


def run(suite):
    scores = []
    for ep in FrozenEpisodeSet(suite):
        length, horizon = ep.context_length, ep.prediction_length
        for c in ep.target_channels:
            mask = ep.loss_mask[c]
            visible = ep.observed_mask[c, :length]
            if not mask.any() or not visible.any():
                continue
            history = _ffill(ep.values[c, :length].astype(float), visible)[-2048:]
            target = ep.values[c, length:]
            cut = min(horizon, len(history) // 3)
            use_cycle = False
            if cut >= 2:
                past, test = history[:-cut], history[-cut:]
                use_cycle = mae(test, cycle(past, cut)) < mae(test, past[-1])
            scale = mase_scale(history)
            last = mae(target, history[-1], mask) / scale
            seasonal = mae(target, cycle(history, horizon), mask) / scale
            scores.append((last, seasonal, min(last, seasonal), seasonal if use_cycle else last))
    return len(scores), np.median(scores, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print("# Diagnostic saisonnier sur holdout_v2\n")
    print("MASE médiane par cible. Historique limité à 2048 pas. Oracle rétrospectif par cible ; sélection par MAE sur la fin du passé. Données synthétiques gelées.\n")
    print("| Suite | Cibles | Dernière valeur | Cycle | Oracle | Sélection passée |")
    print("|---|---:|---:|---:|---:|---:|")
    for suite in sorted(args.root.glob("val2_*")):
        count, medians = run(suite)
        print(f"| {suite.name} | {count} | " + " | ".join(f"{v:.4f}" for v in medians) + " |")
