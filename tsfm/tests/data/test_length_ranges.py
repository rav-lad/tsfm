"""Horizon / context distributions with ranges ("17-32"), roadmap §8.1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tsfm.data import SyntheticEpisodeSource, load_config
from tsfm.data.config import deep_merge
from tsfm.data.dataset import _dist, _draw

CONFIGS = Path(__file__).parents[2] / "configs"


def test_dist_parses_fixed_lengths_and_ranges():
    keys, p = _dist({24: 1, "17-32": 2, "1-1": 1})
    assert keys.tolist() == [[24, 24], [17, 32], [1, 1]]
    np.testing.assert_allclose(p, [0.25, 0.5, 0.25])
    with pytest.raises(ValueError):
        _dist({"32-17": 1})


def test_draw_stays_in_bucket_and_covers_it():
    keys, p = _dist({"5-8": 1})
    rng = np.random.default_rng(0)
    draws = {_draw(rng, keys, p) for _ in range(500)}
    assert draws == {5, 6, 7, 8}


def test_fixed_lengths_keep_the_random_stream():
    keys, p = _dist({24: 0.3, 96: 0.7})
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    assert [_draw(a, keys, p) for _ in range(50)] == [int(b.choice([24, 96], p=p)) for _ in range(50)]


# the short-horizon distribution of experiment H1 (roadmap §8.1): 55 % of horizons <= 64
H1_HORIZONS = {"1-16": 0.15, "17-32": 0.20, "33-64": 0.20, "65-128": 0.15, "129-256": 0.10,
               "257-512": 0.08, "513-1024": 0.12}


def test_horizon_ranges_follow_their_distribution():
    cfg = deep_merge(load_config(CONFIGS / "train_v6.yaml"), {"sequence": {"horizons": H1_HORIZONS}})
    src = SyntheticEpisodeSource(cfg, split="debug")
    H = np.array([src.episode(i).prediction_length for i in range(400)])
    assert H.min() >= 1 and H.max() <= 1024
    assert 0.45 < (H <= 64).mean() < 0.65  # 55 % nominal
    for i in range(20):
        ep = src.episode(i)
        assert ep.values.shape[1] == ep.context_length + ep.prediction_length
        assert ep.loss_mask.shape[1] == ep.prediction_length


def test_per_batch_context_buckets_keep_the_marginal_distribution():
    from tsfm.data.dataset import batch_context_bucket
    from tsfm.training.loader import SyntheticBatchDataset

    src = SyntheticEpisodeSource(load_config(CONFIGS / "train_long.yaml"), split="debug")
    buckets = np.array([batch_context_bucket(src, k) for k in range(4000)])
    np.testing.assert_allclose(np.bincount(buckets, minlength=4) / len(buckets), src._pL, atol=0.03)
    ds = SyntheticBatchDataset(CONFIGS / "train_long.yaml", split="debug", batch_size=4)
    for k in range(3):
        lo, hi = src._L[batch_context_bucket(src, k)]
        L = ds.batch(k)["lengths"][:, 0]
        assert ((L >= lo) & (L <= hi)).all()
    assert batch_context_bucket(SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml")), 0) is None
