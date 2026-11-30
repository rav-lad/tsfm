"""Two-resolution encoder: native patches on the last R steps, coarse tokens before (campaign exp. 2)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from tsfm.models import MODEL_PRESETS, build_model
from tsfm.models.jepa import COARSE_FACTOR

R = 64  # tiny models: native window of 4 patches, coarse tokens of 64 steps


def _models(norm="mean_std_asinh"):
    """(single-resolution, two-resolution) tiny models with the same weights."""
    cfg = dataclasses.replace(MODEL_PRESETS["jepa_tiny"], normalization=norm)
    torch.manual_seed(0)
    single = build_model(cfg).eval()
    torch.manual_seed(0)
    two = build_model(dataclasses.replace(cfg, two_resolution=R)).eval()
    with torch.no_grad():
        two.coarse_scale.normal_()  # non-zero: the scale vector must not leak into native tokens
    return single, two


def _history(T, n=2, missing=0.1, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, generator=g).cumsum(-1)
    real = torch.ones_like(x, dtype=torch.bool)
    observed = torch.rand(x.shape, generator=g) > missing
    return x, observed, real


def _left_pad(t, k, value=0):
    return torch.nn.functional.pad(t, (k, 0), value=value)


def test_preset_adds_only_the_scale_vector():
    n3, tr = MODEL_PRESETS["jepa_e0_n3"], MODEL_PRESETS["jepa_e0_n3_tr512"]
    assert dataclasses.replace(tr, two_resolution=0) == n3
    torch.manual_seed(0)
    a = build_model(n3)
    torch.manual_seed(0)
    b = build_model(tr)
    assert b.num_parameters() == a.num_parameters() + n3.d_model <= 6_000_000
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"coarse_scale"}
    assert all(torch.equal(sa[k], sb[k]) for k in sa)  # same initialization as N3 for the same seed
    with pytest.raises(ValueError, match="multiple of patch_size"):
        build_model(dataclasses.replace(n3, two_resolution=500))
    with pytest.raises(ValueError, match="dense_weight"):
        build_model(dataclasses.replace(n3, two_resolution=512, causal_encoder=True, dense_weight=0.1))


@pytest.mark.parametrize("T", [1, 17, R - 1, R])
def test_short_history_gives_the_single_resolution_forecast(T):
    """At most R steps, also when left-padded far beyond R (batch padding): no coarse token counts."""
    single, two = _models()
    x, obs, real = _history(T)
    with torch.no_grad():
        ref = single.forecast_series(x, obs, real, 48)
        torch.testing.assert_close(two.forecast_series(x, obs, real, 48), ref)
        pad = 5 * R + 3
        padded = (_left_pad(x, pad), _left_pad(obs, pad, False), _left_pad(real, pad, False))
        torch.testing.assert_close(two.forecast_series(*padded, 48), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("T, n_coarse", [(R - 1, 0), (R, 0), (R + 1, 1), (R + COARSE_FACTOR * 16, 1),
                                         (R + COARSE_FACTOR * 16 + 1, 2)])
def test_boundary_token_counts(T, n_coarse):
    _, two = _models()
    p = two.cfg.patch_size
    x, obs, real = _history(T, n=1)
    tokens, key, pos, coarse = two._history_tokens(x, obs, real)
    n_native = -(-min(T, R) // p)
    assert int(key.sum()) == n_coarse + n_native
    if n_coarse:
        assert int((key & coarse).sum()) == n_coarse and pos[coarse][-1] == -(R // p + (COARSE_FACTOR - 1) / 2)
        assert pos[~coarse][-1] == 0 and (pos.diff() > 0).all()


def test_each_step_is_in_exactly_one_token():
    """Changing step t changes the coarse tokens only if t < T - R, the native ones otherwise."""
    _, two = _models()
    T = R + 3 * COARSE_FACTOR * 16 + 5
    x, obs, real = _history(T, n=1, missing=0.0)
    base, _, _, coarse = two._history_tokens(x, obs, real)
    seen = torch.zeros(T, dtype=torch.bool)
    for t in range(T):
        x2 = x.clone()
        x2[0, t] += 1.0
        changed = (two._history_tokens(x2, obs, real)[0] != base)[0].any(-1)
        assert int(changed.sum()) == 1, t  # one token, never two
        assert bool(changed[coarse].any()) == (t < T - R), t
        seen[t] = True
    assert seen.all()


def test_coarse_values_are_block_means_with_observed_fraction():
    _, two = _models()
    p, f = two.cfg.patch_size, COARSE_FACTOR
    T = R + f * p
    x = torch.arange(T, dtype=torch.float32)[None]
    obs = torch.ones_like(x, dtype=torch.bool)
    obs[0, :f] = False  # first block fully missing
    obs[0, f] = False  # second block 3/4 observed
    tokens, key, _, coarse = two._history_tokens(x, obs, obs | True)
    tok = tokens[0, coarse]
    assert tok.shape == (1, 2 * p) and key[0, coarse].all()
    assert tok[0, 0] == 0 and tok[0, p] == 0  # missing block: value 0, fraction 0
    torch.testing.assert_close(tok[0, 1], torch.tensor((f + 1 + f + 2 + f + 3) / 3))
    assert tok[0, p + 1] == 0.75 and tok[0, p + 2] == 1.0
    torch.testing.assert_close(tok[0, 2], x[0, 2 * f:3 * f].mean())


def test_left_padding_does_not_change_the_forecast():
    _, two = _models()
    x, obs, real = _history(R + 300)
    with torch.no_grad():
        ref = two.forecast_series(x, obs, real, 64)
        for pad in (1, 37, 64, 200):
            padded = (_left_pad(x, pad), _left_pad(obs, pad, False), _left_pad(real, pad, False))
            torch.testing.assert_close(two.forecast_series(*padded, 64), ref, atol=1e-5, rtol=1e-5)


def test_long_history_uses_the_coarse_tokens():
    """Reversing the far past keeps the history mean/std and the native window: only the coarse
    tokens see the change."""
    _, two = _models()
    x, obs, real = _history(R + 500, missing=0.0)
    with torch.no_grad():
        a = two.forecast_series(x, obs, real, 32)
        x2 = x.clone()
        x2[:, :256] = x[:, :256].flip(-1)
        b = two.forecast_series(x2, obs, real, 32)
    assert not torch.allclose(a, b)


def test_single_observation_and_training_step():
    _, two = _models()
    x, obs, real = _history(R + 200, n=3)
    obs[0] = False
    obs[0, 10] = True  # one observation, inside the coarse part
    obs[1, : R + 199] = False  # one observation, the last step
    two.train()
    q = two.forecast_series(x, obs, real, 32)
    assert torch.isfinite(q).all()
    q.square().mean().backward()
    assert two.coarse_scale.grad is not None and torch.isfinite(two.coarse_scale.grad).all()
