"""JEPA forecaster: shapes, monotone anchored quantiles, no leakage, latent loss, EMA."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.models import MODEL_PRESETS, V1_QUANTILES, JepaForecaster, build_model
from tsfm.models.jepa import NORMALIZATIONS, last_observed
from tsfm.training import split_batch, to_torch
from tsfm.training.trainer import make_optimizer

CONFIGS = Path(__file__).parents[2] / "configs"
Q = len(V1_QUANTILES)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(MODEL_PRESETS["jepa_e1"]).eval()


@pytest.fixture(scope="module")
def source():
    return SyntheticEpisodeSource(load_config(CONFIGS / "train_v2.yaml"), split="debug")


def _batch(episodes):
    return to_torch(collate_episodes(episodes, pad_to_multiple=32))


@torch.no_grad()
def _run(model, batch, **kw):
    inputs, _ = split_batch(batch)
    return model(**inputs, **kw)


def test_parameter_count(model):
    assert isinstance(model, JepaForecaster)
    assert 4.0e6 < model.num_parameters() < 5.0e6  # target encoder excluded
    assert not any(p.requires_grad for p in model.target_encoder.parameters())
    assert build_model(MODEL_PRESETS["jepa_e0"]).num_parameters() < model.num_parameters()


@pytest.mark.parametrize("horizon", [1, 100, 1024, 1500])
def test_any_horizon_monotone(model, source, horizon):
    out = _run(model, _batch([source.episode(i) for i in range(4)]), horizon=horizon)
    assert out["quantiles"].shape[2:] == (horizon, Q)
    assert (out["quantiles"].diff(dim=-1) >= 0).all()


def test_median_is_anchored_on_last_value(source):
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["jepa_tiny"]).eval()
    torch.nn.init.zeros_(m.head.fc2.weight), torch.nn.init.zeros_(m.head.fc2.bias)
    torch.nn.init.zeros_(m.head.skip.weight), torch.nn.init.zeros_(m.head.skip.bias)
    batch = _batch([source.episode(i) for i in range(4)])
    inputs, _ = split_batch(batch)
    out = m(**inputs, horizon=32)
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    x = batch["input_values"][:, 0, :origin]
    ok = batch["input_mask"][:, 0, :origin] & batch["padding_mask"][:, 0, :origin]
    expected = last_observed(x, ok)
    torch.testing.assert_close(out["prediction"][:, 0], expected[:, None].expand(-1, 32))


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


def test_jepa_loss_backward_and_ema(source):
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["jepa_tiny"]).train()
    inputs, labels = split_batch(_batch([source.episode(i) for i in range(6)]))
    out = m(**inputs)
    assert out["pred_latents"].shape[1] == out["quantiles"].shape[2] // m.cfg.patch_size
    loss, stats = m.jepa_loss(out, inputs, labels)
    assert torch.isfinite(loss) and loss > 0 and stats["jepa_target_std"] > 0
    loss.backward()
    assert all(p.grad is None for p in m.target_encoder.parameters())
    assert m.encoder.embed.fc1.weight.grad is not None  # through the predictor into the context encoder

    opt = make_optimizer(m, 1e-2, 0.0)
    assert not {id(p) for g in opt.param_groups for p in g["params"]} & {id(p) for p in m.target_encoder.parameters()}
    opt.step()
    before = m.target_encoder.embed.fc1.weight.clone()
    m.ema_update(0.5)
    torch.testing.assert_close(m.target_encoder.embed.fc1.weight, 0.5 * (before + m.encoder.embed.fc1.weight))


def test_jepa_loss_ignores_history_labels_leak(source):
    """The target encoder changes the loss only through the future: a different
    future gives a different JEPA loss, the forecast itself is unchanged."""
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["jepa_tiny"]).train()
    inputs, labels = split_batch(_batch([source.episode(i) for i in range(4)]))
    out = m(**inputs)
    l1, _ = m.jepa_loss(out, inputs, labels)
    shifted = dict(labels, target_future=labels["target_future"] + 3.0)
    l2, _ = m.jepa_loss(out, inputs, shifted)
    assert not torch.isclose(l1, l2)


NORM_PRESETS = ["jepa_e0_n1", "jepa_e0_n2", "jepa_e0_n3", "jepa_e0_n4"]


def _tiny(norm):
    torch.manual_seed(0)
    cfg = dataclasses.replace(MODEL_PRESETS["jepa_tiny"], use_jepa=False, normalization=norm)
    return build_model(cfg)


@pytest.mark.parametrize("preset", NORM_PRESETS)
def test_norm_presets_differ_from_e0_only_by_normalization(preset):
    assert dataclasses.replace(MODEL_PRESETS[preset], normalization="median_mad") == MODEL_PRESETS["jepa_e0"]
    assert build_model(MODEL_PRESETS[preset]).num_parameters() == build_model(MODEL_PRESETS["jepa_e0"]).num_parameters()


@pytest.mark.parametrize("norm", NORMALIZATIONS[1:])
def test_renormalized_quantiles_monotone_finite_and_leak_free(source, norm):
    m = _tiny(norm).eval()
    batch = _batch([source.episode(i) for i in range(8)])
    out = _run(m, batch, horizon=1024)
    q = out["quantiles"]
    assert torch.isfinite(q).all() and (q.diff(dim=-1) >= 0).all()
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    noisy = dict(batch)
    noisy["input_values"] = batch["input_values"].clone()
    noisy["input_values"][..., origin:] = 1e3
    assert torch.equal(_run(m, noisy, horizon=1024)["quantiles"], q)


@pytest.mark.parametrize("norm", ["mean_std", "last_diff"])
def test_affine_renormalization_is_affine_equivariant(norm):
    """mean_std / last_diff forecasts commute with an affine change of the input."""
    m = _tiny(norm).eval()
    x = torch.randn(3, 256).cumsum(-1)
    obs = torch.ones_like(x, dtype=torch.bool)
    with torch.no_grad():
        q = m.forecast_series(x, obs, obs, 64)
        q2 = m.forecast_series(3.0 * x + 7.0, obs, obs, 64)
    torch.testing.assert_close(q2, 3.0 * q + 7.0, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("norm", ["median_mad_asinh", "mean_std_asinh", "last_diff"])
def test_median_anchored_in_model_space(source, norm):
    m = _tiny(norm).eval()
    torch.nn.init.zeros_(m.head.fc2.weight), torch.nn.init.zeros_(m.head.fc2.bias)
    torch.nn.init.zeros_(m.head.skip.weight), torch.nn.init.zeros_(m.head.skip.bias)
    batch = _batch([source.episode(i) for i in range(4)])
    out = _run(m, batch, horizon=32)
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    x = batch["input_values"][:, 0, :origin]
    ok = batch["input_mask"][:, 0, :origin] & batch["padding_mask"][:, 0, :origin]
    torch.testing.assert_close(out["prediction"][:, 0], last_observed(x, ok)[:, None].expand(-1, 32),
                               rtol=1e-4, atol=1e-4)


ARCH_PRESETS = ["jepa_e0_n3_p8", "jepa_e0_n3_p32", "jepa_e0_n3_gate", "jepa_e0_n3_anchor", "jepa_e0_n3_causal",
                "jepa_e0_n3_dense05", "jepa_e0_n3_dense10", "jepa_e0_n3_dense25"]
ARCH_FIELDS = ("patch_size", "gated_attn", "anchor_mix", "causal_encoder", "dense_weight")


def _n3_diff(preset):
    return {f.name for f in dataclasses.fields(MODEL_PRESETS[preset])
            if getattr(MODEL_PRESETS[preset], f.name) != getattr(MODEL_PRESETS["jepa_e0_n3"], f.name)}


@pytest.mark.parametrize("preset", ARCH_PRESETS)
def test_arch_presets_differ_from_n3_by_one_change(preset):
    diff = _n3_diff(preset)
    expected = {"causal_encoder", "dense_weight"} if "dense" in preset else None
    assert diff == expected if expected else (len(diff) == 1 and diff <= set(ARCH_FIELDS))


def _tiny_like(preset):
    torch.manual_seed(0)
    return dataclasses.replace(MODEL_PRESETS["jepa_tiny"], use_jepa=False, normalization="mean_std_asinh",
                               **{k: getattr(MODEL_PRESETS[preset], k) for k in ARCH_FIELDS})


@pytest.mark.parametrize("preset", ARCH_PRESETS)
@pytest.mark.parametrize("horizon", [1, 100, 1024])
def test_arch_presets_monotone_and_leak_free(source, preset, horizon):
    m = build_model(_tiny_like(preset)).eval()
    batch = _batch([source.episode(i) for i in range(4)])
    q = _run(m, batch, horizon=horizon)["quantiles"]
    assert q.shape[2:] == (horizon, Q) and torch.isfinite(q).all() and (q.diff(dim=-1) >= 0).all()
    origin = batch["input_values"].shape[-1] - batch["target_future"].shape[-1]
    noisy = dict(batch)
    noisy["input_values"] = batch["input_values"].clone()
    noisy["input_values"][..., origin:] = 1e3
    assert torch.equal(_run(m, noisy, horizon=horizon)["quantiles"], q)


def test_gate_parameter_count_and_gradient(source):
    n3 = build_model(MODEL_PRESETS["jepa_e0_n3"]).num_parameters()
    gate = build_model(MODEL_PRESETS["jepa_e0_n3_gate"])
    cfg = gate.cfg
    assert gate.num_parameters() - n3 == (cfg.n_layers + cfg.n_pred_layers) * (cfg.d_model ** 2 + cfg.d_model)
    for preset in ("jepa_e0_n3_p8", "jepa_e0_n3_p32"):  # only the patch embedding and head sizes change
        assert abs(build_model(MODEL_PRESETS[preset]).num_parameters() - n3) < 0.05 * n3
    inputs, labels = split_batch(_batch([source.episode(i) for i in range(4)]))
    out = gate.train()(**inputs)
    out["quantiles"][out["target_channels"]].sum().backward()
    assert gate.encoder.blocks[0].attn.gate.weight.grad is not None


def test_causal_encoder_ignores_later_patches():
    m = build_model(_tiny_like("jepa_e0_n3_causal")).eval()
    p = m.cfg.patch_size
    tokens = torch.randn(2, 12, 2 * p)
    keys = torch.ones(2, 12, dtype=torch.bool)
    keys[1, :3] = False  # left padding: padded rows only see themselves, outputs stay finite
    pos = torch.arange(12) - 11
    changed = tokens.clone()
    changed[:, 8:] += 5.0
    with torch.no_grad():
        h, h2 = m.encoder(tokens, pos, keys), m.encoder(changed, pos, keys)
    assert torch.isfinite(h).all()
    torch.testing.assert_close(h[:, :8], h2[:, :8])
    assert not torch.allclose(h[:, 8:], h2[:, 8:])
    bi = build_model(_tiny_like("jepa_e0_n3")).eval()
    with torch.no_grad():
        assert not torch.allclose(bi.encoder(tokens, pos, keys)[:, :8], bi.encoder(changed, pos, keys)[:, :8])


def test_dense_loss_trains_only_in_training_mode(source):
    m = build_model(_tiny_like("jepa_e0_n3_dense10"))
    inputs, _ = split_batch(_batch([source.episode(i) for i in range(4)]))
    out = m.train()(**inputs)
    assert torch.isfinite(out["dense_loss"]) and out["dense_loss"] > 0
    out["dense_loss"].backward()
    assert m.dense_head.weight.grad is not None and m.encoder.embed.fc1.weight.grad is not None
    assert "dense_loss" not in m.eval()(**inputs)
    with pytest.raises(ValueError, match="causal"):
        build_model(dataclasses.replace(MODEL_PRESETS["jepa_e0_n3"], dense_weight=0.1))


def test_dense_loss_target_is_the_next_patch():
    """A dense head that copies the true next patch gets zero loss; the first patch is never a target."""
    m = build_model(_tiny_like("jepa_e0_n3_dense10"))
    p = m.cfg.patch_size
    tokens = torch.cat([torch.randn(1, 5, p), torch.ones(1, 5, p)], -1)
    keys = torch.ones(1, 5, dtype=torch.bool)
    h = torch.zeros(1, 5, m.cfg.d_model)
    h[0, :4, :p] = tokens[0, 1:, :p]  # position i holds patch i + 1
    with torch.no_grad():
        m.dense_head.weight.zero_(), m.dense_head.bias.zero_()
        m.dense_head.weight[:, :p] = torch.eye(p)
    assert m.dense_loss(h, tokens, keys).item() == pytest.approx(0.0, abs=1e-6)
    assert m.dense_loss(h + 1.0, tokens, keys).item() > 0


def test_anchor_candidates_on_a_line():
    from tsfm.models.jepa import ANCHOR_DAMPING, anchor_candidates

    p = 16
    x = torch.arange(100, dtype=torch.float32)[None]
    obs = torch.ones_like(x, dtype=torch.bool)
    a = anchor_candidates(x, obs, 10, p)
    assert a.shape == (1, 10, 3)
    torch.testing.assert_close(a[0, :, 0], torch.full((10,), 99.0))
    torch.testing.assert_close(a[0, :, 1], torch.full((10,), x[0, -2 * p:].mean().item()))
    h = torch.arange(1, 11, dtype=torch.float32)
    torch.testing.assert_close(a[0, :, 2], 99.0 + ANCHOR_DAMPING * (1 - ANCHOR_DAMPING ** h) / (1 - ANCHOR_DAMPING))
    short = anchor_candidates(x[:, :5], obs[:, :5], 4, p)  # shorter than 2p: no NaN, zero slope
    assert torch.isfinite(short).all() and torch.equal(short[0, :, 2], short[0, :, 0])


def test_anchor_mix_starts_near_last_value_and_can_pick_any_anchor(source):
    m = build_model(_tiny_like("jepa_e0_n3_anchor")).eval()
    torch.nn.init.zeros_(m.head.fc2.weight), torch.nn.init.zeros_(m.head.fc2.bias)
    torch.nn.init.zeros_(m.head.skip.weight), torch.nn.init.zeros_(m.head.skip.bias)
    x = torch.randn(3, 200).cumsum(-1)
    obs = torch.ones_like(x, dtype=torch.bool)
    with torch.no_grad():
        m.anchor_logits.bias.copy_(torch.tensor([100.0, 0.0, 0.0]))
        q = m.forecast_series(x, obs, obs, 32)
        torch.testing.assert_close(q[..., m.median_index], x[:, -1:].expand(-1, 32), rtol=1e-4, atol=1e-4)
        m.anchor_logits.bias.copy_(torch.tensor([0.0, 100.0, 0.0]))
        q = m.forecast_series(x, obs, obs, 32)
    assert not torch.allclose(q[..., m.median_index], x[:, -1:].expand(-1, 32))
    assert m.num_parameters() == build_model(_tiny_like("jepa_e0_n3")).num_parameters() + 3 * (m.cfg.d_model + 1)


def test_model_space_loss_outputs_round_trip(source):
    m = _tiny("mean_std_asinh").train()
    batch = _batch([source.episode(i) for i in range(4)])
    inputs, labels = split_batch(batch)
    out = m(**inputs)
    assert {"quantiles_model", "space_loc", "space_scale"} <= out.keys()
    t = out["target_channels"]
    B, C, H, Q = out["quantiles"].shape
    back = torch.sinh(out["quantiles_model"]) * out["space_scale"][..., None, None] + out["space_loc"][..., None, None]
    torch.testing.assert_close(back[t], out["quantiles"][t], rtol=1e-4, atol=1e-4)
    y = labels["target_future"]
    ym = m.to_model_space(y.reshape(-1, y.shape[-1]), out["space_loc"].reshape(-1), out["space_scale"].reshape(-1))
    assert torch.isfinite(ym).all()
    assert "quantiles_model" not in build_model(MODEL_PRESETS["jepa_tiny"]).train()(**inputs)
