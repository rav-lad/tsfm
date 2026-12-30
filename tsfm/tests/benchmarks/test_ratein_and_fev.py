"""Unit tests for parameter-free RateIN causal backtest predictor and fev-bench overlap auditing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from tsfm.benchmarks.predictor import model_predictor
from tsfm.benchmarks.ratein import ratein_predictor
from tsfm.models import MODEL_PRESETS, build_model


def test_ratein_strictly_per_series_monotone_and_nan_safe():
    torch.manual_seed(0)
    model = build_model(MODEL_PRESETS["tiny_v4"]).eval()
    base = model_predictor(model, "cpu", batch_size=8, max_context=512, symmetric=True, clip_nonnegative=True)
    rp = ratein_predictor(base, max_context=512, tau=0.08, base_bonus=0.05, n_bt_windows=2, clip_nonnegative=True)

    rng = np.random.default_rng(42)
    t1 = np.arange(700, dtype=np.float32)
    c0 = 10.0 + 3.0 * np.sin(2 * np.pi * t1 / 24.0) + rng.normal(0, 0.2, len(t1)).astype(np.float32)
    c0[50] = np.nan  # ensure NaN-safe resampling
    c1 = 5.0 + rng.normal(0, 0.5, 40).astype(np.float32)  # short series -> fallback to base cleanly
    c2 = np.abs(rng.normal(20.0, 2.0, 200).astype(np.float32))  # medium non-negative series

    # Batch order / batch-size independence (strictly per-series zero-shot!)
    med_all, q_all = rp([c0, c1, c2], prediction_length=24, seasonality=24)
    med_0, q_0 = rp([c0], prediction_length=24, seasonality=24)
    med_2, q_2 = rp([c2], prediction_length=24, seasonality=24)

    assert med_all.shape == (3, 24) and q_all.shape == (3, 24, 9)
    assert np.isfinite(med_all).all() and np.isfinite(q_all).all()
    assert (np.diff(q_all, axis=-1) >= -1e-5).all()  # strictly non-crossing quantiles
    assert (q_all[0] >= 0.0).all() and (q_all[2] >= 0.0).all()  # non-negative clipping preserved
    np.testing.assert_allclose(med_all[0], med_0[0], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(q_all[0], q_0[0], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(q_all[2], q_2[0], atol=1e-4, rtol=1e-4)


def test_ratein_multivariate_group_v5_compatible():
    torch.manual_seed(3)
    model = build_model(MODEL_PRESETS["tiny_v5"]).eval()
    base = model_predictor(
        model, "cpu", batch_size=8, max_context=512, symmetric=True, clip_nonnegative=True, multivariate_group=True
    )
    rp = ratein_predictor(base, max_context=512, n_bt_windows=2, clip_nonnegative=True)
    assert getattr(rp, "accepts_item_ids", False) is True

    rng = np.random.default_rng(7)
    ctxs = [np.abs(rng.normal(10.0, 1.0, 200).astype(np.float32)) for _ in range(3)]
    iids = [f"series0_dim{d}@200" for d in range(3)]
    med, q = rp(ctxs, prediction_length=16, seasonality=1, item_ids=iids)
    assert med.shape == (3, 16) and q.shape == (3, 16, 9)
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= -1e-5).all()


def test_eval_fev_overlap_classifier():
    script = Path(__file__).parents[2] / "scripts" / "eval_fev.py"
    spec = importlib.util.spec_from_file_location("eval_fev", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tokens = mod.load_pretrain_tokens(None)
    # Known GiftEvalPretrain dataset -> overlap_pretrain=True
    assert mod.classify_overlap("favorita_sales_daily", "favorita", tokens)[0] is True
    # Known GIFT-Eval dataset -> overlap_gifteval=True
    assert mod.classify_overlap("ett_15T", "ett1", tokens)[1] is True
    # Brand-new unseen dataset -> both False (strict_unseen=True)
    assert mod.classify_overlap("rossmann_retail_weekly", "rossmann", tokens) == (False, False)
    assert mod.classify_overlap("epf_de_hourly", "epf_de", tokens) == (False, False)
