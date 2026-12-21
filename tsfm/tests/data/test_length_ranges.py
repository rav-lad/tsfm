"""Horizon / context distributions with ranges ("17-32")."""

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


# the short-horizon distribution of a short-horizon experiment: 55 % of horizons <= 64
H1_HORIZONS = {"1-16": 0.15, "17-32": 0.20, "33-64": 0.20, "65-128": 0.15, "129-256": 0.10,
               "257-512": 0.08, "513-1024": 0.12}


def test_horizon_ranges_follow_their_distribution():
    cfg = deep_merge(load_config(CONFIGS / "base_mix.yaml"), {"sequence": {"horizons": H1_HORIZONS}})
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

    src = SyntheticEpisodeSource(load_config(CONFIGS / "long_context.yaml"), split="debug")
    buckets = np.array([batch_context_bucket(src, k) for k in range(4000)])
    np.testing.assert_allclose(np.bincount(buckets, minlength=4) / len(buckets), src._pL, atol=0.03)
    ds = SyntheticBatchDataset(CONFIGS / "long_context.yaml", split="debug", batch_size=4)
    for k in range(3):
        lo, hi = src._L[batch_context_bucket(src, k)]
        L = ds.batch(k)["lengths"][:, 0]
        assert ((L >= lo) & (L <= hi)).all()
    assert batch_context_bucket(SyntheticEpisodeSource(load_config(CONFIGS / "base_mix.yaml")), 0) is None


def test_capped_distribution_drops_and_cuts_buckets():
    from tsfm.data.dataset import _capped

    keys, p = _dist({24: 0.2, "40-100": 0.3, 192: 0.5})
    k, q = _capped(keys, p, 64)
    assert k.tolist() == [[24, 24], [40, 64]]
    np.testing.assert_allclose(q, [0.4, 0.6])
    k, q = _capped(keys, p, 10)  # nothing fits: shortest bucket only
    assert k.tolist() == [[24, 24]] and q.tolist() == [1.0]


def _with_cap(name, cap, mode="context"):
    return deep_merge(load_config(CONFIGS / name), {"sequence": {"max_horizon_ratio": cap, "ratio_mode": mode}})


@pytest.mark.parametrize("mode", ["context", "horizon"])
@pytest.mark.parametrize("name", ["pretrain.yaml", "long_context.yaml"])
def test_horizon_ratio_cap_holds(name, mode):
    cap = 2
    src = SyntheticEpisodeSource(_with_cap(name, cap, mode), split="debug")
    assert src.max_horizon_ratio == cap
    for i in range(150):
        ep = src.episode(i)
        L, H = ep.context_length, ep.prediction_length
        assert H <= max(cap * L, 24)  # 24 = shortest horizon, kept when nothing fits
        assert ep.values.shape[1] == L + H


def test_no_cap_keeps_the_random_stream():
    base = SyntheticEpisodeSource(_with_cap("pretrain.yaml", None), split="debug")
    assert base.max_horizon_ratio is None
    capped = SyntheticEpisodeSource(_with_cap("pretrain.yaml", 2, "horizon"), split="debug")
    same = 0
    for i in range(60):
        a, b = base.episode(i), capped.episode(i)
        assert a.context_length == b.context_length  # the context draw comes first, unchanged
        same += a.prediction_length == b.prediction_length
    assert same > 30  # only episodes with H > 2L differ


def test_floored_distribution_and_context_mode_keeps_horizons():
    from tsfm.data.dataset import _floored

    keys, p = _dist({32: 0.2, "40-100": 0.3, 2048: 0.5})
    k, q = _floored(keys, p, 64)
    assert k.tolist() == [[64, 100], [2048, 2048]]
    np.testing.assert_allclose(q, [0.375, 0.625])
    assert _floored(keys, p, 4096)[0].tolist() == [[2048, 2048]]
    base = SyntheticEpisodeSource(_with_cap("pretrain.yaml", None), split="debug")
    ctx = SyntheticEpisodeSource(load_config(CONFIGS / "pretrain.yaml"), split="debug")
    for i in range(60):  # without batch buckets the horizon is never touched, only the context
        a, b = base.episode(i), ctx.episode(i)
        assert a.prediction_length == b.prediction_length
        assert b.context_length >= a.context_length
