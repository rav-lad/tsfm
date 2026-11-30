"""Multi-origin supervision: origins, truly truncated prefixes, no leakage, loss (campaign exp. 1)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.models.jepa import MO_MAX_CONTEXT, MO_MIN_HISTORY, MO_OFFSETS
from tsfm.training import split_batch, to_torch

CONFIGS = Path(__file__).parents[2] / "configs"


def _tiny_mo(weight=0.1, norm="mean_std_asinh"):
    torch.manual_seed(0)
    return build_model(dataclasses.replace(MODEL_PRESETS["jepa_tiny"], normalization=norm,
                                           multi_origin_weight=weight))


def _history(T=1000, pad=(0, 0, 300)):
    """Random walks [len(pad), T], left-padded by ``pad`` steps, with ~10 % missing values."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(len(pad), T, generator=g).cumsum(-1)
    real = torch.ones_like(x, dtype=torch.bool)
    for r, k in enumerate(pad):
        real[r, :k] = False
    observed = real & (torch.rand(x.shape, generator=g) > 0.1)
    return torch.where(real, x, torch.zeros_like(x)), observed, real


ORIGINS = torch.tensor([[900, 40], [984, 700], [340, -1]])  # row 2 starts at 300: 340 = first + 40


def test_preset_differs_from_n3_by_the_weight_only():
    n3, mo = MODEL_PRESETS["jepa_e0_n3"], MODEL_PRESETS["jepa_e0_n3_mo10"]
    assert dataclasses.replace(mo, multi_origin_weight=0.0) == n3
    assert build_model(mo).num_parameters() == build_model(n3).num_parameters()
    with pytest.raises(ValueError, match="prefix-only"):
        _tiny_mo(norm="median_mad")


def test_sample_origins_respect_the_history():
    m = _tiny_mo()
    p = m.cfg.patch_size
    x, obs, real = _history(T=300, pad=(0, 100, 250, 300 - MO_MIN_HISTORY - p + 1, 300))
    torch.manual_seed(0)
    for _ in range(50):
        o = m.sample_origins(real)
        first = torch.tensor([0, 100, 250, 300 - MO_MIN_HISTORY - p + 1, 300])
        ok = o[:3] >= 0
        assert ok.all() and (o[:3] >= first[:3, None] + MO_MIN_HISTORY).all() and (o[:3] <= 300 - p).all()
        assert (o[3:] == -1).all()  # one step too short, and no real step at all


def test_targets_are_the_offset_blocks():
    m = _tiny_mo()
    p = m.cfg.patch_size
    T = 200
    x = torch.arange(T, dtype=torch.float32)[None]
    obs = torch.ones_like(x, dtype=torch.bool)
    row, xs, o_obs, o_real, y, ymask, steps = m.multi_origin_batch(x, obs, obs, torch.tensor([[100]]))
    assert len(steps) == len(MO_OFFSETS) * p
    for k, d in enumerate(MO_OFFSETS):
        block = torch.arange(100 + (d - 1) * p, 100 + d * p, dtype=torch.float32)
        inside = block < T
        torch.testing.assert_close(y[0, k * p:(k + 1) * p][inside], block[inside])
        assert torch.equal(ymask[0, k * p:(k + 1) * p], inside)
    assert xs.shape[1] == 100 and xs[0, -1] == 99 and o_real.all()  # prefix = steps 0..99


def test_prefix_forecast_equals_a_truly_truncated_history():
    """Gathered, left-padded prefixes give the same forecasts as histories cut at the origin."""
    m = _tiny_mo().eval()
    x, obs, real = _history()
    row, xs, o_obs, o_real, y, ymask, steps = m.multi_origin_batch(x, obs, real, ORIGINS)
    with torch.no_grad():
        q, loc, scale = m._forecast(xs, o_obs, o_real, int(steps[-1]) + 1)
        pairs = [(r, int(o)) for r in range(3) for o in ORIGINS[r] if o >= 0]
        assert len(pairs) == len(row)
        for k, (r, o) in enumerate(pairs):
            first = int(real[r].to(torch.int8).argmax())
            s = max(first, o - MO_MAX_CONTEXT)
            ref, ref_loc, ref_scale = m._forecast(x[r:r + 1, s:o], obs[r:r + 1, s:o], real[r:r + 1, s:o],
                                                  int(steps[-1]) + 1)
            torch.testing.assert_close(q[k], ref[0], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(loc[k], ref_loc[0])
            torch.testing.assert_close(scale[k], ref_scale[0])


@pytest.mark.parametrize("norm", ["mean_std_asinh", "mean_std", "last_diff"])
def test_no_leak_from_after_the_origin_nor_from_the_batch_scaler(norm):
    """Changing every observation after an auxiliary origin leaves its forecast unchanged, and so
    does an affine change of the whole series (the collate median/MAD scaler is computed on the full
    history, after the auxiliary origins): the prefix re-normalizes from its own values."""
    m = _tiny_mo(norm=norm).eval()
    x, obs, real = _history()

    def prefix_q(xv, ov):
        row, xs, o_obs, o_real, *_ = m.multi_origin_batch(xv, ov, real, ORIGINS)
        with torch.no_grad():
            return m._forecast(xs, o_obs, o_real, 16 * m.cfg.patch_size)[0]

    q = prefix_q(x, obs)
    k = 0
    g = torch.Generator().manual_seed(2)
    for r in range(3):
        for o in ORIGINS[r]:
            if o < 0:
                continue
            x2, obs2 = x.clone(), obs.clone()
            x2[r, o:] = 1e3 * torch.randn(x.shape[1] - o, generator=g)
            obs2[r, o:] = ~obs2[r, o:]
            torch.testing.assert_close(prefix_q(x2, obs2)[k], q[k], rtol=0, atol=1e-6)
            k += 1
    affine = prefix_q(3.7 * x - 12.0, obs)
    torch.testing.assert_close(affine, q, rtol=1e-3, atol=1e-3)
    m.train()
    with torch.no_grad():
        torch.testing.assert_close(m.multi_origin_loss(3.7 * x - 12.0, obs, real, ORIGINS),
                                   m.multi_origin_loss(x, obs, real, ORIGINS), rtol=1e-3, atol=1e-4)


def test_loss_is_finite_trains_and_only_in_training_mode():
    source = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml"), split="debug")
    m = _tiny_mo().train()
    inputs, _ = split_batch(to_torch(collate_episodes([source.episode(i) for i in range(6)], pad_to_multiple=32)))
    out = m(**inputs)
    aux = out["multi_origin_loss"]
    assert torch.isfinite(aux) and aux > 0
    aux.backward()
    assert m.head.fc1.weight.grad is not None and m.encoder.embed.fc1.weight.grad is not None
    assert "multi_origin_loss" not in m.eval()(**inputs)
    x, obs, real = _history(T=40)  # no valid origin anywhere: zero, not NaN
    assert m.train().multi_origin_loss(x, obs, real).item() == 0.0


def test_loss_is_zero_for_a_perfect_constant_forecast():
    """Constant series: every quantile can sit on the level; the anchored median predicts it."""
    m = _tiny_mo().train()
    for mod in (m.head.fc2, m.head.skip):
        torch.nn.init.zeros_(mod.weight), torch.nn.init.zeros_(mod.bias)
    with torch.no_grad():  # widths softplus(-30) ~ 1e-13: all quantiles on the median
        m.head.skip.bias.fill_(-30.0)
        m.head.skip.bias.view(-1, len(m.quantile_levels))[:, m.median_index] = 0.0
    x = torch.full((2, 400), 5.0)
    x[1] = -2.0
    obs = torch.ones_like(x, dtype=torch.bool)
    assert m.multi_origin_loss(x, obs, obs).item() == pytest.approx(0.0, abs=1e-5)
