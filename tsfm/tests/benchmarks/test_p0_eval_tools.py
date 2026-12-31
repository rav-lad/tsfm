"""Unit tests for Phase P0 inference guards, calibration metrics, fixed fev overlap, and BOOM evaluator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from tsfm.benchmarks.gift_eval import GiftConfig, GiftTask, QUANTILES, score
from tsfm.benchmarks.predictor import (
    apply_decode_safety_clamp,
    detect_fft_downsample_stride,
    model_predictor,
)
from tsfm.models import MODEL_PRESETS, build_model


def _load_script(rel_name: str):
    script = Path(__file__).parents[2] / "scripts" / rel_name
    mod_name = rel_name.replace(".py", "")
    spec = importlib.util.spec_from_file_location(mod_name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_decode_safety_clamp_stops_explosions_and_preserves_normal_outputs():
    ctx_norm = np.linspace(10.0, 20.0, 64, dtype=np.float32)
    ctx_const = np.full(64, 5.0, dtype=np.float32)
    out = np.array([[15.0, 25.0, 1e9, -1e9], [5.0, 5.0, 1e8, -1e8]], dtype=np.float32)
    q = np.stack([out - 1.0, out, out + 1.0], axis=-1)
    out_orig_normal = out[0, :2].copy()

    apply_decode_safety_clamp([ctx_norm, ctx_const], out, q, ctx_cap=64, mult=10000.0)

    # Normal values untouched bit-for-bit
    np.testing.assert_array_equal(out[0, :2], out_orig_normal)
    # Catastrophic 1e9 / -1e9 explosions bounded cleanly
    assert np.isfinite(out).all() and np.isfinite(q).all()
    assert abs(out[0, 2]) < 1e6 and abs(out[0, 3]) < 1e6
    assert abs(out[1, 2]) < 1e5 and abs(out[1, 3]) < 1e5
    # Quantile monotonicity preserved after clipping
    assert (np.diff(q, axis=-1) >= 0.0).all()


def test_fft_downsample_stride_detection_and_end_to_end_predictor():
    # Pure long-period sinusoid (period=1000, T=8000) exceeding effective_context=2048 -> should trigger k=3
    t = np.arange(8000, dtype=np.float32)
    long_sine = 500.0 + 20.0 * np.sin(2.0 * np.pi * t / 1000.0)
    k = detect_fft_downsample_stride(long_sine, effective_context=2048, prediction_length=400)
    assert k == 3

    # Short horizon guard: same series with tiny horizon H=24 must NOT downsample
    assert detect_fft_downsample_stride(long_sine, effective_context=2048, prediction_length=24) == 1

    # Series already fitting inside effective_context must NOT downsample
    assert detect_fft_downsample_stride(long_sine, effective_context=8192, prediction_length=400) == 1

    # Pure white noise must NOT downsample
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 1.0, 8000).astype(np.float32)
    assert detect_fft_downsample_stride(noise, effective_context=2048, prediction_length=400) == 1

    # Pure linear ramp (no periodic seasonality) must NOT downsample
    ramp = np.linspace(0.0, 1000.0, 8000, dtype=np.float32)
    assert detect_fft_downsample_stride(ramp, effective_context=2048, prediction_length=400) == 1

    # End-to-end predictor test with safety_clamp + fft_downsample + symmetric + clip_nonnegative
    torch.manual_seed(0)
    model = build_model(MODEL_PRESETS["tiny_v4"]).eval()
    pred = model_predictor(
        model,
        device="cpu",
        batch_size=4,
        max_context=512,
        symmetric=True,
        clip_nonnegative=True,
        safety_clamp_mult=10000.0,
        fft_downsample=True,
    )
    # Create one triggering series (period=256, T=2048, eff_ctx=512 -> k=4) and one non-triggering noise series
    t2 = np.arange(2048, dtype=np.float32)
    s_trig = 100.0 + 10.0 * np.sin(2.0 * np.pi * t2 / 256.0)
    s_trig[100] = np.nan
    s_plain = np.abs(rng.normal(50.0, 5.0, 300).astype(np.float32))
    assert detect_fft_downsample_stride(s_trig, effective_context=512, prediction_length=96) == 4
    assert detect_fft_downsample_stride(s_plain, effective_context=512, prediction_length=96) == 1

    med_both, q_both = pred([s_trig, s_plain], prediction_length=96, seasonality=1)
    med_single, q_single = pred([s_trig], prediction_length=96, seasonality=1)
    assert med_both.shape == (2, 96) and q_both.shape == (2, 96, 9)
    assert np.isfinite(med_both).all() and np.isfinite(q_both).all()
    assert (np.diff(q_both, axis=-1) >= -1e-5).all()
    assert (q_both >= 0.0).all()
    # Strictly per-series / batch-order independent
    np.testing.assert_allclose(med_both[0], med_single[0], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(q_both[0], q_single[0], atol=1e-4, rtol=1e-4)


def test_gift_eval_score_commercial_calibration_metrics():
    cfg = GiftConfig("synth/H", "short", "synth", "H", "Other", 1)
    ctx = [np.linspace(1.0, 10.0, 48, dtype=np.float32), np.linspace(2.0, 12.0, 48, dtype=np.float32)]
    labels = np.full((2, 10), 5.0, dtype=np.float32)
    task = GiftTask(cfg, "H", 10, 24, 1, ctx, labels, ["a@48", "b@48"])

    # Quantiles span [3.0 .. 7.0] -> 100% inside PI80 and PI60; one negative prediction -> 5% nonneg violation
    fc = np.full((2, 10), 5.0, dtype=np.float32)
    fc[0, 0] = -1.0
    qs = np.broadcast_to(np.linspace(3.0, 7.0, len(QUANTILES), dtype=np.float32), (2, 10, len(QUANTILES))).copy()
    res = score(task, fc, qs)
    assert res["PI80_cov"] == 1.0
    assert res["PI60_cov"] == 1.0
    assert np.isclose(res["nonneg_viol"], 1.0 / 20.0)


def test_eval_fev_overlap_classifier_catches_m5_kdd2022_and_ercot():
    mod = _load_script("eval_fev.py")
    tokens = mod.load_pretrain_tokens(None)
    # Previously missed 6 tasks MUST now be caught as overlap_pretrain=True
    for name in ("m5_1D", "m5_1W", "m5_1M", "kdd_cup_2022_10T", "kdd_cup_2022_30T", "kdd_cup_2022_1D"):
        ov_pre, _ = mod.classify_overlap(name, name, tokens)
        assert ov_pre is True, f"Expected overlap_pretrain=True for {name}"
    # Boundary safety: "m5" must NOT falsely match "m50_sensor" or "pm5_air"
    assert mod.classify_overlap("m50_sensor_1H", "m50_sensor", tokens) == (False, False)
    assert mod.classify_overlap("pm5_air_1D", "pm5_air", tokens) == (False, False)
    # Genuinely unseen tasks remain strictly unseen
    for name in ("rossmann_1D", "epf_de", "redset_5T", "boomlet_1062", "fred_qd_2025/macro", "walmart"):
        assert mod.classify_overlap(name, name, tokens) == (False, False)
    # With chronos_ercot in tokens, ercot_* is caught as overlap_pretrain=True
    tokens_v7 = set(tokens) | {"ercot"}
    assert mod.classify_overlap("ercot_1H", "ercot_1H", tokens_v7)[0] is True


def test_eval_boom_arrow_loader_zero_var_fallback_and_sgm(tmp_path: Path):
    mod = _load_script("eval_boom.py")

    # Build a tiny synthetic BOOM dataset (1 normal 2-variate series + 1 flatline zero-variate series)
    ds_dir = tmp_path / "dd-0001-5T"
    ds_dir.mkdir(parents=True)
    t = np.arange(600, dtype=np.float32)
    s0 = (10.0 + 2.0 * np.sin(2.0 * np.pi * t / 24.0)).tolist()
    s1 = (20.0 + 1.5 * np.cos(2.0 * np.pi * t / 24.0)).tolist()
    table = pa.table(
        {
            "item_id": pa.array(["hostA"]),
            "freq": pa.array(["5T"]),
            "target": pa.array([[s0, s1]]),
        }
    )
    with pa.OSFile(str(ds_dir / "data-00000-of-00001.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)

    # Second dataset: completely flatline (zero variability -> triggers BOOM zero-var fallback)
    ds_flat = tmp_path / "dd-0002-10S"
    ds_flat.mkdir(parents=True)
    flat_table = pa.table(
        {
            "item_id": pa.array(["flat0"]),
            "freq": pa.array(["10S"]),
            "target": pa.array([[0.0] * 700]),
        }
    )
    with pa.OSFile(str(ds_flat / "data-00000-of-00001.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, flat_table.schema) as writer:
            writer.write_table(flat_table)

    props_path = tmp_path / "boom_properties.json"
    props_path.write_text(
        '{"dd-0001-5T": {"term": "short", "domain": "infra", "num_variates": 2}, '
        '"dd-0002-10S": {"term": "short", "domain": "app", "num_variates": 1}}',
        encoding="utf-8",
    )

    cfgs = mod.build_boom_configs(tmp_path, props_path)
    assert len(cfgs) == 2

    task0 = mod.load_boom_task(cfgs[0])
    assert task0 is not None and task0.prediction_length == 48 and task0.num_variates == 2
    fc0 = np.stack([np.full(48, c[-1], dtype=np.float32) for c in task0.contexts])
    sc0 = mod.score_boom_task(task0, fc0, None)
    assert np.isfinite(sc0["MASE"]) and np.isfinite(sc0["WQL"])

    task1 = mod.load_boom_task(cfgs[1])
    assert task1 is not None and task1.prediction_length == 60
    fc1 = np.zeros_like(task1.labels)
    sc1 = mod.score_boom_task(task1, fc1, None)
    # Perfect zero forecast on zero flatline -> ratio 0.0 via fallback, shifted gmean stays finite & non-zero collapse-free
    rel_c, zv_c = mod.relative_ratio_with_fallback(sc1["WQL"], sc1["WQL"], sc1["unnorm_CRPS"], sc1["unnorm_CRPS"])
    assert rel_c == 0.0 and zv_c is True
    sgm = mod.shifted_gmean([0.0, 0.5, 1.0], shift=1e-5)
    assert np.isfinite(sgm) and sgm > 0.0
