"""scripts/analyze_ensemble.py: per-series metrics on flat futures and the episode bootstrap."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from analyze_ensemble import disagreement, episode_bootstrap, series_metrics  # noqa: E402


def toy_targets():
    # two series: H = 3 (last point masked) and H = 2
    return {"y": np.array([1.0, 2.0, 3.0, 0.0, 4.0]), "mask": np.array([True, True, False, True, True]),
            "step": np.array([1, 2, 3, 1, 2], np.int16), "offsets": np.array([0, 3, 5]),
            "scale": np.array([1.0, 2.0])}


def test_series_metrics_match_definitions():
    t = toy_targets()
    q = np.repeat(np.array([[0.0], [2.0], [9.0], [1.0], [4.0]]), 9, axis=1)  # flat quantiles = point forecast
    m = series_metrics(q, t)
    np.testing.assert_allclose(m["mase"], [(1 + 0) / 2 / 1.0, (1 + 0) / 2 / 2.0])
    np.testing.assert_allclose(m["sql"], m["mase"])  # flat quantiles: SQL equals MASE
    np.testing.assert_allclose(m["covered"], [1, 1])
    np.testing.assert_allclose(m["h1"], m["mase"])  # every series fits in the first bucket


def test_ensemble_of_identical_teachers_has_no_disagreement():
    t = toy_targets()
    med = np.array([0.0, 2.0, 9.0, 1.0, 4.0])
    np.testing.assert_allclose(disagreement(med, med, t), [0.0, 0.0])
    np.testing.assert_allclose(disagreement(med, med + 2.0, t), [1.0, 0.5])


def test_episode_bootstrap_keeps_whole_episodes():
    episodes = np.array([0, 0, 1, 2, 2, 2])
    rng = np.random.default_rng(0)
    for idx in episode_bootstrap(episodes, 50, rng):
        eps, counts = np.unique(episodes[idx], return_counts=True)
        sizes = {0: 2, 1: 1, 2: 3}
        assert all(c % sizes[e] == 0 for e, c in zip(eps, counts))
        assert sum(c // sizes[e] for e, c in zip(eps, counts)) == 3  # as many episodes as the suite
