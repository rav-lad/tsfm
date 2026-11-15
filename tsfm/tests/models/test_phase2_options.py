"""Opt-in options added for the phase-2 screens: asinh space, sign flip, period band scope."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.generators.base import sample_period
from tsfm.models import MODEL_PRESETS, PatchTransformerV0
from tsfm.training import split_batch, to_torch
from tsfm.training.losses import masked_pinball
from tsfm.training.trainer import TrainConfig, Trainer

CONFIGS = Path(__file__).parents[2] / "configs"


@pytest.fixture(scope="module")
def batch():
    src = SyntheticEpisodeSource(load_config(CONFIGS / "train_v0.yaml"), split="debug")
    return to_torch(collate_episodes([src.episode(i) for i in range(8)], pad_to_multiple=32))


# ---------------------------------------------------------------------- asinh
@pytest.mark.parametrize("preset", ["v1_asinh", "v2_asinh"])
def test_asinh_outputs_are_consistent(preset, batch):
    torch.manual_seed(0)
    model = PatchTransformerV0(MODEL_PRESETS[preset]).eval()
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out = model(**inputs)
    # normalized-space outputs are sinh of the loss-space ones, and stay sorted
    assert torch.allclose(out["quantiles"], torch.sinh(out["loss_quantiles"]), atol=1e-5)
    assert torch.equal(out["prediction"], out["quantiles"][..., model.median_index])
    assert (out["quantiles"].diff(dim=-1) >= 0).all()


def test_default_models_have_no_loss_space_outputs(batch):
    model = PatchTransformerV0(MODEL_PRESETS["v1"]).eval()
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out = model(**inputs)
    assert "loss_quantiles" not in out
    y = torch.randn(3)
    assert model.to_loss_space(y) is y and model.from_loss_space(y) is y


def test_asinh_rollout_runs_and_is_finite(batch):
    torch.manual_seed(0)
    model = PatchTransformerV0(MODEL_PRESETS["v1_asinh"]).eval()
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out = model(**inputs, horizon=400)  # > max_horizon 192: three passes
    assert out["quantiles"].shape[2] == 400 and torch.isfinite(out["quantiles"]).all()


def test_asinh_loss_is_taken_in_asinh_space(batch, tmp_path):
    cfg = TrainConfig(model="v1_asinh", data_config=str(CONFIGS / "train_v0.yaml"), run_dir=str(tmp_path),
                      device="cpu", val_suites=[])
    trainer = Trainer(cfg)
    inputs, labels = split_batch(batch)
    out = trainer.model(**inputs)
    loss = trainer.loss(out, labels, inputs)
    expected = masked_pinball(out["loss_quantiles"], torch.asinh(labels["target_future"]), labels["loss_mask"],
                              trainer.model.quantile_levels)
    assert torch.isfinite(loss) and torch.allclose(loss, expected)
    loss.backward()  # gradients reach the weights through the loss-space outputs
    assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)


# ---------------------------------------------------------------------- sign flip
def test_sign_flip_negates_whole_episodes_and_is_deterministic(batch, tmp_path):
    cfg = TrainConfig(model="v1", data_config=str(CONFIGS / "train_v0.yaml"), run_dir=str(tmp_path),
                      device="cpu", val_suites=[], sign_flip_prob=0.5)
    trainer = Trainer(cfg)
    trainer.step = 7

    def flipped():
        inputs, labels = split_batch({k: v.clone() for k, v in batch.items()})
        trainer._sign_flip(inputs, labels)
        return inputs["input_values"], labels["target_future"]

    x1, y1 = flipped()
    x2, y2 = flipped()
    assert torch.equal(x1, x2) and torch.equal(y1, y2)  # same step -> same draw
    sx = (x1 * batch["input_values"]).sum(dim=(1, 2)).sign()
    sy = (y1 * batch["target_future"]).sum(dim=(1, 2)).sign()
    assert torch.equal(x1.abs(), batch["input_values"].abs())
    assert ((sx == sy) | (sx == 0) | (sy == 0)).all()  # inputs and labels flipped together
    assert (sx < 0).any() and (sx > 0).any()


# ---------------------------------------------------------------------- period band scope
def _periods(L, scope, n=4000):
    rng = np.random.default_rng(0)
    return [sample_period(rng, L, band=(0.10, 0.14), band_mode="exclude", band_scope=scope) for _ in range(n)]


def test_band_scope_all_removes_weekly_period_at_64():
    assert all(P != 7.0 for P, _ in _periods(64, "all"))


def test_band_scope_ratio_keeps_calendar_periods_and_holds_out_ratios():
    draws = _periods(64, "ratio")
    assert any(P == 7.0 for P, _ in draws)
    for P, info in draws:
        if info["period_source"] == "ratio":
            assert not 0.10 <= P / 64 <= 0.14


def test_period_config_is_wired():
    cfg = load_config(CONFIGS / "train_v1_period.yaml")
    assert cfg["prior"]["period_band_scope"] == "ratio"
    src = SyntheticEpisodeSource(cfg, split="debug")
    assert src.generators["trend_seasonal"].period_kw["band_scope"] == "ratio"
    assert src.episode(0).context_length > 0
