"""GIFT-Eval re-implementation: frequency rules, windows, metrics, model wrapper.

The end-to-end check against the official Seasonal_Naive scores needs the
downloaded benchmark and runs only if ``data/gift_eval`` exists.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from tsfm.benchmarks.gift_eval import (
    QUANTILES,
    GiftConfig,
    all_configs,
    get_seasonality,
    load_reference,
    load_task,
    parse_freq,
    run,
    score,
    seasonal_naive,
)
from tsfm.benchmarks.predictor import model_predictor
from tsfm.models import Forecaster, ModelConfig

GIFT_ROOT = Path(__file__).parents[2] / "data" / "gift_eval"


def _tiny(**kw) -> Forecaster:
    torch.manual_seed(0)
    return Forecaster(ModelConfig(d_model=32, n_layers=1, n_pred_layers=1, n_heads=2, ffn_hidden=64,
                                     embed_hidden=64, head_hidden=64, max_horizon=128, **kw))



@pytest.mark.parametrize("freq,expected", [
    ("15T", (15, "T")), ("W-SUN", (1, "W")), ("A-DEC", (1, "A")), ("ME", (1, "M")),
    ("5min", (5, "T")), ("h", (1, "H")), ("10S", (10, "S")), ("QE-DEC", (1, "Q")),
])
def test_parse_freq(freq, expected):
    assert parse_freq(freq) == expected


@pytest.mark.parametrize("freq,season", [("H", 24), ("15T", 96), ("5T", 288), ("10T", 144), ("D", 1),
                                         ("W-SUN", 1), ("M", 12), ("Q-DEC", 4), ("A-DEC", 1), ("7T", 1)])
def test_seasonality_matches_gluonts(freq, season):
    assert get_seasonality(freq) == season


def test_97_configs_match_official_names():
    names = {c.config_name for c in all_configs()}
    assert len(names) == 97
    assert names == set(load_reference("Seasonal_Naive"))


def _write_dataset(root: Path, name: str, freq: str, targets: list) -> None:
    d = root / name
    d.mkdir(parents=True)
    table = pa.table({"item_id": [str(i) for i in range(len(targets))], "freq": [freq] * len(targets),
                      "target": targets})
    with pa.ipc.new_stream(d / "data-00000-of-00001.arrow", table.schema) as w:
        w.write_table(table)


def test_windows_and_multivariate_split(tmp_path):
    # daily -> pl 30; min length 1000 -> ceil(0.1 * 1000 / 30) = 4 windows
    T = 1000
    _write_dataset(tmp_path, "toy", "D", [[[float(t) for t in range(T)], [2.0 * t for t in range(T)]]])
    task = load_task(tmp_path, GiftConfig("toy", "short", "toy", "D", "test", 2))
    assert (task.prediction_length, task.windows, task.seasonality) == (30, 4, 1)
    assert len(task.contexts) == 2 * 4  # two variates x four windows
    assert [len(c) for c in task.contexts[:4]] == [T - 120, T - 90, T - 60, T - 30]
    np.testing.assert_array_equal(task.labels[3], np.arange(T - 30, T, dtype=np.float32))
    np.testing.assert_array_equal(task.labels[4], 2 * np.arange(T - 120, T - 90, dtype=np.float32))


def test_dev_split_ends_before_the_test_region(tmp_path):
    # test: 4 windows of 30 -> last 120 points; dev: series cut at T - 120 = 880,
    # then ceil(0.1 * 880 / 30) = 3 windows ending at 880; the 40-point series is dropped
    T = 1000
    _write_dataset(tmp_path, "toy", "D", [[float(t) for t in range(T)], [float(t) for t in range(T)]])
    task = load_task(tmp_path, GiftConfig("toy", "short", "toy", "D", "dev", 1), split="dev")
    assert task.windows == 3 and len(task.contexts) == 6
    assert [len(c) for c in task.contexts[:3]] == [790, 820, 850]
    assert task.labels.max() < T - 120  # never a test label
    np.testing.assert_array_equal(task.labels[2], np.arange(850, 880, dtype=np.float32))
    _write_dataset(tmp_path, "short", "D", [[float(t) for t in range(1000)], [float(t) for t in range(150)]])
    task = load_task(tmp_path, GiftConfig("short", "short", "short", "D", "dev", 1), split="dev")
    assert {len(c) + 30 for c in task.contexts} <= set(range(0, 1000))
    assert all(len(c) >= 32 for c in task.contexts)


def test_clean_dev_split_avoids_every_test_region_of_the_family(tmp_path):
    # A toy ett1 family: one hourly series, the same series at 15T / D / W. The old dev split of
    # ett1/H/short ends before its own test region but inside ett1/H/long's; dev_clean must end
    # before the test regions of every term and frequency.
    import pandas as pd

    from tsfm.benchmarks.gift_eval import _stamp

    n_h = 2000
    lengths = {"ett1/15T": 4 * n_h, "ett1/H": n_h, "ett1/D": n_h // 24, "ett1/W": n_h // 168}
    starts = {"ett1/15T": "2016-07-01", "ett1/H": "2016-07-01", "ett1/D": "2016-07-01", "ett1/W": "2016-07-07"}
    freqs = {"ett1/15T": "15T", "ett1/H": "H", "ett1/D": "D", "ett1/W": "W-THU"}
    for name, n in lengths.items():
        d = tmp_path / name
        d.mkdir(parents=True)
        table = pa.table({"item_id": ["item_0"], "start": [pd.Timestamp(starts[name])], "freq": [freqs[name]],
                          "target": [[float(t) for t in range(n)]]})
        with pa.ipc.new_stream(d / "data-00000-of-00001.arrow", table.schema) as w:
            w.write_table(table)
    family = [c for c in all_configs() if c.name.startswith("ett1/")]
    test_starts = []  # (time at which a test region starts, config)
    for c in family:
        t = load_task(tmp_path, c, "test")
        cut = lengths[c.name] - t.prediction_length * t.windows
        test_starts.append((_stamp(starts[c.name], freqs[c.name], cut), c.config_name))
    short_h = next(c for c in family if c.config_name == "ett1/H/short")
    old = load_task(tmp_path, short_h, "dev")
    new = load_task(tmp_path, short_h, "dev_clean")
    assert len(new.contexts) > 0
    end = lambda task: _stamp("2016-07-01", "H", int(task.labels.max()) + 1)  # noqa: E731  label = position
    assert end(old) > min(ts for ts, _ in test_starts)  # the old split overlaps some test region
    assert all(end(new) <= ts for ts, _ in test_starts)  # the clean one overlaps none
    assert set(new.item_ids) <= {f"item_0@{k}" for k in range(n_h)}


def test_mase_masks_constant_contexts_and_missing_labels(tmp_path):
    _write_dataset(tmp_path, "toy", "D", [[float(t) for t in range(400)], [5.0] * 400])
    task = load_task(tmp_path, GiftConfig("toy", "short", "toy", "D", "test", 1))
    fc = task.labels + 2.0  # error 2 everywhere; series 0 has seasonal error 1
    task.labels[0, :5] = np.nan
    res = score(task, fc)
    assert res["MASE"] == pytest.approx(2.0)  # constant series (seasonal error 0) is masked out
    assert math.isfinite(res["ND"])


def test_model_predictor_shapes_and_scale():
    pred = model_predictor(_tiny(), batch_size=3)
    rng = np.random.default_rng(0)
    contexts = [rng.normal(1e4, 10, n).astype(np.float32) for n in (20, 300, 2000, 50)]
    contexts[1][10:40] = np.nan
    out, _ = pred(contexts, 250, 1)  # > max_horizon: rollout
    assert out.shape == (4, 250) and np.isfinite(out).all()
    assert np.abs(out - 1e4).max() < 1e3  # denormalized back to the series scale


@pytest.mark.skipif(not GIFT_ROOT.exists(), reason="GIFT-Eval not downloaded")
def test_seasonal_naive_reproduces_official_scores():
    ref = load_reference("Seasonal_Naive")
    configs = [c for c in all_configs() if c.name in ("m4_hourly", "ett1/H", "bitbrains_rnd/H", "car_parts_with_missing")]
    for r in run(GIFT_ROOT, seasonal_naive, configs, log=lambda s: None):
        assert r["MASE"] == pytest.approx(ref[r["dataset"]]["MASE"], rel=1e-4), r["dataset"]
        # ND differs by up to ~0.06% on bitbrains (huge values), MASE matches to 1e-8: likely float32 sums in gluonts
        assert r["ND"] == pytest.approx(ref[r["dataset"]]["ND"], rel=1e-3), r["dataset"]


def test_wql_with_quantiles(tmp_path):
    _write_dataset(tmp_path, "toy", "D", [[float(t) for t in range(400)]])
    task = load_task(tmp_path, GiftConfig("toy", "short", "toy", "D", "test", 1))
    point = task.labels + 1.0
    degenerate = score(task, point, np.repeat(point[..., None], len(QUANTILES), -1))
    assert degenerate["WQL"] == pytest.approx(degenerate["ND"])
    assert score(task, point)["WQL"] == pytest.approx(degenerate["WQL"])
    spread = point[..., None] + (QUANTILES - 0.5) * 4.0  # wide interval around a biased median
    perfect = score(task, task.labels, np.repeat(task.labels[..., None], len(QUANTILES), -1))
    assert perfect["WQL"] == pytest.approx(0.0)
    assert score(task, point, spread)["MASE"] == degenerate["MASE"]  # MASE uses the median only


def test_quantile_model_predictor_returns_median_and_quantiles():
    pred = model_predictor(_tiny(), batch_size=2)
    contexts = [np.random.default_rng(i).normal(100, 5, 300).astype(np.float32) for i in range(3)]
    median, q = pred(contexts, 50, 1)
    assert median.shape == (3, 50) and q.shape == (3, 50, 9)
    np.testing.assert_allclose(median, q[..., 4], rtol=1e-6)
    assert (np.diff(q, axis=-1) >= -1e-4).all()


def test_symmetric_averaging_is_odd_and_matches_two_passes():
    model = _tiny()
    contexts = [np.random.default_rng(i).normal(100, 5, n).astype(np.float32) for i, n in enumerate((40, 300, 90))]
    sym = model_predictor(model, batch_size=2)
    single = model_predictor(model, batch_size=2, symmetric=False)
    m, q = sym(contexts, 250, 1)
    m_neg, q_neg = sym([-c for c in contexts], 250, 1)
    np.testing.assert_allclose(m_neg, -m, rtol=1e-5, atol=1e-3)  # f(-x) = -f(x) by construction
    np.testing.assert_allclose(q_neg, -q[..., ::-1], rtol=1e-5, atol=1e-3)
    m1, q1 = single(contexts, 250, 1)
    m2, q2 = single([-c for c in contexts], 250, 1)
    np.testing.assert_allclose(m, 0.5 * (m1 - m2), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(q, 0.5 * (q1 - q2[..., ::-1]), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(m, q[..., 4], rtol=1e-6)


def test_context_ensemble_averages_single_context_forecasts():
    model = _tiny()
    contexts = [np.random.default_rng(i).normal(100, 5, n).astype(np.float32) for i, n in enumerate((40, 300, 90))]
    ens = model_predictor(model, batch_size=2, context_ensemble=(64, 256))
    m, q = ens(contexts, 30, 1)
    runs = [model_predictor(model, batch_size=2, max_context=n)(contexts, 30, 1) for n in (64, 256)]
    np.testing.assert_allclose(m, 0.5 * (runs[0][0] + runs[1][0]), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(q, 0.5 * (runs[0][1] + runs[1][1]), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(m, q[..., 4], rtol=1e-6)


def test_full_horizon_keeps_the_head_of_a_max_horizon_forecast():
    torch.manual_seed(0)
    model = Forecaster(ModelConfig(d_model=32, n_layers=1, n_pred_layers=1, n_heads=2, ffn_hidden=64,
                                      embed_hidden=64, head_hidden=64, max_horizon=128))
    contexts = [np.random.default_rng(i).normal(100, 5, n).astype(np.float32) for i, n in enumerate((40, 300, 90))]
    m, q = model_predictor(model, batch_size=2, symmetric=False, full_horizon=True)(contexts, 20, 1)
    m_full, q_full = model_predictor(model, batch_size=2, symmetric=False)(contexts, 128, 1)
    m_short, _ = model_predictor(model, batch_size=2, symmetric=False)(contexts, 20, 1)
    assert m.shape == (3, 20) and q.shape == (3, 20, 9)
    np.testing.assert_allclose(m, m_full[:, :20], rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(q, q_full[:, :20], rtol=1e-5, atol=1e-4)
    assert not np.allclose(m, m_short)  # the number of future queries changes the forecast


def test_predictor_rejects_other_quantile_levels():
    with pytest.raises(ValueError, match="GIFT-Eval levels"):
        model_predictor(_tiny(quantiles=(0.25, 0.5, 0.75)))
