"""Tests for tsfm_v2: unified asymmetric K-invariance, dual-scale, 21Q, clip0, hybrid loss, v2 generators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tsfm.benchmarks.gift_eval import QUANTILES
from tsfm.benchmarks.predictor import model_predictor
from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.generators.calendar_seasonal import CalendarSeasonalGenerator
from tsfm.data.generators.cauker import CauKerGenerator
from tsfm.data.generators.composite import CompositeGenerator
from tsfm.models import MODEL_PRESETS, QUANTILES_21, build_model
from tsfm.models.forecaster import last_observed
from tsfm.training import split_batch, to_torch
from tsfm.training.trainer import TrainConfig, Trainer

CONFIGS = Path(__file__).parents[2] / "configs"


def _batch(episodes):
    return to_torch(collate_episodes(episodes, pad_to_multiple=32))


def test_v2_parameter_count_and_quantiles():
    m = build_model(MODEL_PRESETS["tsfm_v2"]).eval()
    assert 5.5e6 < m.num_parameters() < 6.0e6  # ~5.71M
    assert m.quantile_levels == QUANTILES_21
    assert len(m.quantile_levels) == 21


def test_v2_k_invariance_eliminates_full_horizon_mismatch():
    """In unified_asymmetric mode, context is never modified by queries and future queries
    attend causally over future positions, so horizon=48 equals horizon=256[:, :48]."""
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny_v2"]).eval()
    src = SyntheticEpisodeSource(load_config(CONFIGS / "data_v0.yaml"), split="debug")
    batch = _batch([src.episode(i) for i in range(4)])
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out_short = m(**inputs, horizon=48)
        out_long = m(**inputs, horizon=256)
    torch.testing.assert_close(out_short["prediction"], out_long["prediction"][..., :48], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_short["quantiles"], out_long["quantiles"][..., :48, :], rtol=1e-5, atol=1e-5)
    assert (out_long["quantiles"].diff(dim=-1) >= 0).all()


def test_v2_anchoring_and_no_future_leakage():
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny_v2"]).eval()
    src = SyntheticEpisodeSource(load_config(CONFIGS / "data_v0.yaml"), split="debug")
    batch = _batch([src.episode(i) for i in range(4)])
    inputs, _ = split_batch(batch)

    # No leakage from future slots
    with torch.no_grad():
        ref = m(**inputs, horizon=64)["quantiles"]
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    noisy = dict(batch)
    noisy["input_values"] = batch["input_values"].clone()
    noisy["input_values"][..., origin:] = 1e3
    noisy["input_mask"] = batch["input_mask"].clone()
    noisy["input_mask"][..., origin:] = True
    noisy_in, _ = split_batch(noisy)
    with torch.no_grad():
        assert torch.equal(m(**noisy_in, horizon=64)["quantiles"], ref)

    # Zero head -> exact last_observed anchor
    for layer in (m.head.fc2, m.head.skip):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    with torch.no_grad():
        out = m(**inputs, horizon=32)
    x = batch["input_values"][:, 0, :origin]
    ok = batch["input_mask"][:, 0, :origin] & batch["padding_mask"][:, 0, :origin]
    torch.testing.assert_close(out["prediction"][:, 0], last_observed(x, ok)[:, None].expand(-1, 32),
                               rtol=1e-4, atol=1e-4)


def test_predictor_21_quantiles_and_clip_nonnegative():
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny_v2"]).eval()
    # Non-negative series near 0 (likely to produce negative lower quantiles) and signed series
    rng = np.random.default_rng(1)
    c_pos = np.maximum(0.0, rng.normal(0.2, 1.0, 200)).astype(np.float32)
    c_signed = rng.normal(-5.0, 2.0, 200).astype(np.float32)

    pred_raw = model_predictor(m, batch_size=2, max_context=256, symmetric=True, clip_nonnegative=False)
    pred_clip = model_predictor(m, batch_size=2, max_context=256, symmetric=True, clip_nonnegative=True)

    pt_raw, q_raw = pred_raw([c_pos, c_signed], 32, 1)
    pt_clip, q_clip = pred_clip([c_pos, c_signed], 32, 1)

    assert pt_clip.shape == (2, 32) and q_clip.shape == (2, 32, len(QUANTILES))
    assert (pt_clip[0] >= 0.0).all() and (q_clip[0] >= 0.0).all()
    assert (np.diff(q_clip, axis=-1) >= -1e-5).all()
    # Signed series is completely untouched by clip_nonnegative
    np.testing.assert_array_equal(pt_clip[1], pt_raw[1])
    np.testing.assert_array_equal(q_clip[1], q_raw[1])


def test_hybrid_linear_loss_and_tiny_v2_training(tmp_path):
    cfg = TrainConfig(
        model="tiny_v2",
        data_config=str(CONFIGS / "data_v0.yaml"),
        run_dir=str(tmp_path),
        total_episodes=24,
        batch_size=8,
        num_workers=0,
        warmup_steps=1,
        log_every=1,
        eval_every=100,
        val_suites=[],
        linear_loss_weight=0.35,
        amp_bf16=True,  # safely no-ops on CPU
    )
    trainer = Trainer(cfg)
    trainer.train()
    assert trainer.step == 3
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())


def test_v2_generators_and_configs():
    # CauKer extended period mode covers > 730 on long context
    rng = np.random.default_rng(42)
    ck = CauKerGenerator(use_scm=False, period_mode="extended")
    rec = ck.sample(rng, length=2500, context_length=2200)
    assert rec.values.shape == (2500, 1) and np.isfinite(rec.values).all()

    # Calendar weekly-only + realistic solar
    cal = CalendarSeasonalGenerator(realistic_solar=True, weekly_only_prob=1.0, min_cycles=1.05)
    rec_w = cal.sample(np.random.default_rng(7), length=2600, context_length=2200)
    assert rec_w.values.shape == (2600, 1) and np.isfinite(rec_w.values).all()

    # Composite ETS + TSMixup
    comp = CompositeGenerator(ets_llt_prob=0.5, tsmixup_prob=0.5)
    kinds = {comp.sample(np.random.default_rng(i), length=256, context_length=128).metadata["kind"] for i in range(20)}
    assert any(k.startswith("ets_") for k in kinds)
    assert "tsmixup" in kinds

    # All three v2 stage configs produce valid episodes
    for name in ("v2_pretrain.yaml", "v2_long_context.yaml", "v2_finetune.yaml"):
        src = SyntheticEpisodeSource(load_config(CONFIGS / name), split="debug")
        for i in range(8):
            ep = src.episode(i)
            assert np.isfinite(ep.values).all()


def test_v3_preset_patch8_k_invariance_and_balanced_configs():
    # Param count ~7.9M, patch_size=8, 21 quantiles
    m_full = build_model(MODEL_PRESETS["tsfm_v3"]).eval()
    assert 7.5e6 < m_full.num_parameters() < 8.3e6
    assert m_full.cfg.patch_size == 8 and len(m_full.quantile_levels) == 21

    # K-invariance on tiny_v3 (patch_size=8)
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny_v3"]).eval()
    src = SyntheticEpisodeSource(load_config(CONFIGS / "data_v0.yaml"), split="debug")
    batch = _batch([src.episode(i) for i in range(4)])
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        s = m(**inputs, horizon=24)
        l = m(**inputs, horizon=256)
    torch.testing.assert_close(s["prediction"], l["prediction"][..., :24], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s["quantiles"], l["quantiles"][..., :24, :], rtol=1e-5, atol=1e-5)
    assert (l["quantiles"].diff(dim=-1) >= 0).all()

    # Balanced CauKer + v3 stage configs
    ck = CauKerGenerator(use_scm=False, period_mode="balanced")
    rec = ck.sample(np.random.default_rng(11), length=2500, context_length=2200)
    assert rec.values.shape == (2500, 1) and np.isfinite(rec.values).all()
    for name in ("v3_pretrain.yaml", "v3_long_context.yaml", "v3_finetune.yaml"):
        cfg = load_config(CONFIGS / name)
        assert cfg["sequence"]["bucket_contexts_per_batch"] is True
        s3 = SyntheticEpisodeSource(cfg, split="debug")
        for i in range(6):
            ep = s3.episode(i)
            assert np.isfinite(ep.values).all()


def test_ema_saves_loadable_checkpoint_and_resumes_exact(tmp_path):
    from tsfm.training.trainer import load_model

    # Run exact bit-for-bit resume verification on CPU (CUDA SDPA/Conv1d backward is
    # non-deterministic at ~1e-7 ULP, so torch.equal only holds deterministically on CPU).
    base_kw = dict(
        model="tiny_v3",
        data_config=str(CONFIGS / "data_v0.yaml"),
        total_episodes=48,
        batch_size=8,
        num_workers=0,
        device="cpu",
        warmup_steps=1,
        log_every=2,
        eval_every=3,
        val_suites=[],
        linear_loss_weight=0.15,
        ema_decay=0.9,
    )
    straight = Trainer(TrainConfig(run_dir=str(tmp_path / "a"), **base_kw))
    straight.train()
    assert (tmp_path / "a" / "ema.pt").exists()
    ema_m = load_model(tmp_path / "a" / "ema.pt")
    assert ema_m.num_parameters() == straight.model.num_parameters()

    first = Trainer(TrainConfig(run_dir=str(tmp_path / "b"), stop_after_steps=3, **base_kw))
    first.train()
    second = Trainer(TrainConfig(run_dir=str(tmp_path / "b"), **base_kw), resume=True)
    second.train()
    ema_resumed = load_model(tmp_path / "b" / "ema.pt")
    for (k, a), b in zip(ema_m.state_dict().items(), ema_resumed.state_dict().values()):
        assert torch.equal(a, b), k

    if torch.cuda.is_available():  # also verify GPU EMA save/reload + bf16 forward/backward smoke
        gpu_kw = {**base_kw, "device": "cuda", "amp_bf16": True, "total_episodes": 16, "eval_every": 2}
        t_gpu = Trainer(TrainConfig(run_dir=str(tmp_path / "g"), **gpu_kw))
        t_gpu.train()
        assert (tmp_path / "g" / "ema.pt").exists()
        m_gpu = load_model(tmp_path / "g" / "ema.pt", device="cuda")
        assert all(torch.isfinite(p).all() for p in m_gpu.parameters())
