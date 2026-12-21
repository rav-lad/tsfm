"""Forecaster: shapes, monotone anchored quantiles, no leakage, normalization, checkpoint configs."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.models import MODEL_PRESETS, QUANTILES, Forecaster, build_model, config_from_dict
from tsfm.models.forecaster import last_observed, series_stats
from tsfm.training import split_batch, to_torch

CONFIGS = Path(__file__).parents[2] / "configs"
Q = len(QUANTILES)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(MODEL_PRESETS["tsfm"]).eval()


@pytest.fixture(scope="module")
def source():
    return SyntheticEpisodeSource(load_config(CONFIGS / "base_mix.yaml"), split="debug")


def _batch(episodes):
    return to_torch(collate_episodes(episodes, pad_to_multiple=32))


@torch.no_grad()
def _run(model, batch, **kw):
    inputs, _ = split_batch(batch)
    return model(**inputs, **kw)


def test_parameter_count(model):
    assert isinstance(model, Forecaster)
    assert 4.0e6 < model.num_parameters() < 5.0e6  # 4.25M


def test_legacy_checkpoint_configs_load():
    d = dataclasses.asdict(MODEL_PRESETS["tsfm"])
    old = {**d, "arch": "jepa", "use_jepa": False, "normalization": "mean_std_asinh", "gated_attn": False}
    assert config_from_dict(old) == MODEL_PRESETS["tsfm"]
    with pytest.raises(ValueError, match="removed variant"):
        config_from_dict({**d, "use_jepa": True})


@pytest.mark.parametrize("horizon", [1, 100, 1024, 1500])
def test_any_horizon_monotone(model, source, horizon):
    out = _run(model, _batch([source.episode(i) for i in range(4)]), horizon=horizon)
    assert out["quantiles"].shape[2:] == (horizon, Q)
    assert (out["quantiles"].diff(dim=-1) >= 0).all()


def _tiny_zero_head():
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny"]).eval()
    for layer in (m.head.fc2, m.head.skip):
        torch.nn.init.zeros_(layer.weight), torch.nn.init.zeros_(layer.bias)
    return m


def test_median_is_anchored_on_last_value(source):
    batch = _batch([source.episode(i) for i in range(4)])
    out = _run(_tiny_zero_head(), batch, horizon=32)
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    x = batch["input_values"][:, 0, :origin]
    ok = batch["input_mask"][:, 0, :origin] & batch["padding_mask"][:, 0, :origin]
    torch.testing.assert_close(out["prediction"][:, 0], last_observed(x, ok)[:, None].expand(-1, 32),
                               rtol=1e-4, atol=1e-4)


def test_future_does_not_change_quantiles(model, source):
    batch = _batch([source.episode(i) for i in range(8)])
    ref = _run(model, batch)["quantiles"]
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    noisy = dict(batch)
    noisy["input_values"] = batch["input_values"].clone()
    noisy["input_values"][..., origin:] = 1e3
    noisy["input_mask"] = batch["input_mask"].clone()
    noisy["input_mask"][..., origin:] = True
    assert torch.equal(_run(model, noisy)["quantiles"], ref)


def test_series_stats_ignores_missing_and_constant_series():
    x = torch.tensor([[1.0, 100.0, 3.0], [5.0, 5.0, 5.0]])
    observed = torch.tensor([[True, False, True], [True, True, True]])
    loc, scale = series_stats(x, observed)
    torch.testing.assert_close(loc, torch.tensor([2.0, 5.0]))
    torch.testing.assert_close(scale, torch.tensor([1.0, 1.0]))


def test_model_space_loss_outputs_round_trip(source):
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny"]).train()
    batch = _batch([source.episode(i) for i in range(4)])
    inputs, labels = split_batch(batch)
    out = m(**inputs)
    assert {"quantiles_model", "space_loc", "space_scale"} <= out.keys()
    t = out["target_channels"]
    back = torch.sinh(out["quantiles_model"]) * out["space_scale"][..., None, None] + out["space_loc"][..., None, None]
    torch.testing.assert_close(back[t], out["quantiles"][t], rtol=1e-4, atol=1e-4)
    y = labels["target_future"]
    ym = m.to_model_space(y.reshape(-1, y.shape[-1]), out["space_loc"].reshape(-1), out["space_scale"].reshape(-1))
    assert torch.isfinite(ym).all()
    assert "quantiles_model" not in m.eval()(**inputs)
