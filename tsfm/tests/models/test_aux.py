"""Cycle 15 auxiliary fusion: exact B without auxiliary input, no access to any future value,
information reaches the forecast, channel-order invariance, ordered quantiles, resource limit, and the
GIFT auxiliary loader (cut at the origin, same tasks)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tsfm.data import Episode, Role, collate_episodes
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.models.aux_fusion import AuxConfig, AuxForecaster
from tsfm.training import split_batch, to_torch

ROOT = Path(__file__).parents[2]
B0 = ROOT / "runs/c11/c11_B_s0/last.pt"
GIFT = ROOT / "data/gift_eval"


def _episode(rng, C=4, L=300, H=40, n_t=1):
    v = np.cumsum(rng.standard_normal((C, L + H)), 1).astype(np.float32)
    obs = np.ones((C, L + H), bool)
    obs[:, L:] = False
    obs[:, rng.integers(0, L, 10)] = False
    roles = np.array([Role.TARGET] * n_t + [Role.PAST_ONLY] * (C - n_t), np.int8)
    return Episode(values=v, observed_mask=obs, loss_mask=np.zeros((C, H), bool), roles=roles,
                   context_length=L, prediction_length=H, origin=L)


def _inputs(eps):
    inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=32)))
    return inputs


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    base = build_model(MODEL_PRESETS["tsfm"]).eval()
    zero = AuxForecaster(base, AuxConfig(aux_length=256)).eval()
    trained = AuxForecaster(base, AuxConfig(aux_length=256)).eval()
    trained.fusion.load_state_dict(zero.fusion.state_dict())
    torch.nn.init.normal_(trained.fusion.out.weight, std=0.05)  # stands in for trained weights
    return base, zero, trained


@torch.no_grad()
def test_no_aux_is_exactly_B(models):
    base, _, trained = models
    rng = np.random.default_rng(0)
    eps = [_episode(rng, C=1) for _ in range(3)]  # target only
    x = _inputs(eps)
    a, b = base(**x, horizon=1024)["quantiles"], trained(**x, horizon=1024)["quantiles"]
    assert torch.equal(a, b)
    # auxiliary channels present but switched off, or fully unobserved: still B
    eps2 = [_episode(rng) for _ in range(3)]
    x2 = _inputs(eps2)
    assert torch.equal(base(**x2, horizon=1024)["quantiles"], trained(**x2, horizon=1024, use_aux=False)["quantiles"])
    x3 = dict(x2)
    m = x3["input_mask"].clone()
    m[:, 1:] = False
    x3["input_mask"] = m
    assert torch.equal(base(**x3, horizon=1024)["quantiles"], trained(**x3, horizon=1024)["quantiles"])


@torch.no_grad()
def test_zero_init_with_aux_is_exactly_B(models):
    base, zero, _ = models
    x = _inputs([_episode(np.random.default_rng(1)) for _ in range(3)])
    assert torch.equal(base(**x, horizon=1024)["quantiles"], zero(**x, horizon=1024)["quantiles"])


@torch.no_grad()
def test_mixed_batch_rows_without_aux_are_B(models):
    base, _, trained = models
    rng = np.random.default_rng(2)
    eps = [_episode(rng, C=1), _episode(rng, C=4), _episode(rng, C=1)]
    x = _inputs(eps)
    a, b = base(**x, horizon=1024)["quantiles"], trained(**x, horizon=1024)["quantiles"]
    assert torch.equal(a[[0, 2], 0], b[[0, 2], 0])
    assert not torch.allclose(a[1, 0], b[1, 0])  # the row with auxiliary channels does change


@torch.no_grad()
def test_no_future_access(models):
    """Every value at or after the origin, of the target and of the auxiliary channels, and their
    masks, can be anything: the forecast is bit-identical."""
    _, _, trained = models
    rng = np.random.default_rng(3)
    eps = [_episode(rng, C=5) for _ in range(2)]
    x = _inputs(eps)
    ref = trained(**x, horizon=1024)["quantiles"]
    origin = int(x["lengths"][0, 0]) + int(x["padding_mask"][0, 0].to(torch.int8).argmax())
    y = dict(x)
    v, m = x["input_values"].clone(), x["input_mask"].clone()
    v[..., origin:] = torch.randn_like(v[..., origin:]) * 1e3
    m[..., origin:] = True
    y["input_values"], y["input_mask"] = v, m
    assert torch.equal(ref, trained(**y, horizon=1024)["quantiles"])


@torch.no_grad()
def test_aux_history_reaches_the_forecast(models):
    _, zero, trained = models
    rng = np.random.default_rng(4)
    x = _inputs([_episode(rng, C=3)])
    origin = int(x["lengths"][0, 0]) + int(x["padding_mask"][0, 0].to(torch.int8).argmax())
    y = dict(x)
    v = x["input_values"].clone()
    v[0, 1, origin - 16 : origin] += 5.0  # last patch of one auxiliary channel
    y["input_values"] = v
    assert not torch.allclose(trained(**x, horizon=64)["quantiles"], trained(**y, horizon=64)["quantiles"])
    # zero-initialized module: receives the input, outputs exactly B
    assert torch.equal(zero(**x, horizon=64)["quantiles"], zero(**y, horizon=64)["quantiles"])


@torch.no_grad()
def test_channel_order_invariance_and_ordered_quantiles(models):
    _, _, trained = models
    ep = _episode(np.random.default_rng(5), C=4)
    perm = Episode(values=ep.values[[0, 3, 1, 2]], observed_mask=ep.observed_mask[[0, 3, 1, 2]], loss_mask=ep.loss_mask,
                   roles=ep.roles, context_length=ep.context_length, prediction_length=ep.prediction_length, origin=ep.origin)
    a = trained(**_inputs([ep]), horizon=1024)["quantiles"][0, 0]
    b = trained(**_inputs([perm]), horizon=1024)["quantiles"][0, 0]
    assert torch.allclose(a, b, atol=1e-5)
    assert (a.diff(dim=-1) >= 0).all()


@torch.no_grad()
def test_resource_limit_and_history_only_selection(models):
    _, _, trained = models
    rng = np.random.default_rng(6)
    ep = _episode(rng, C=13)  # 12 auxiliary channels > max_aux = 8
    x = _inputs([ep])
    origin = int(x["lengths"][0, 0]) + int(x["padding_mask"][0, 0].to(torch.int8).argmax())
    av, ao, ar, present = trained.gather_aux(x["input_values"], x["input_mask"], x["padding_mask"],
                                             x["channel_roles"], origin)
    assert present.sum() == 8 and av.shape[1:] == (8, 256)
    v = x["input_values"].clone()
    v[..., origin:] = torch.randn_like(v[..., origin:])
    sel2 = trained.gather_aux(v, x["input_mask"], x["padding_mask"], x["channel_roles"], origin)[0]
    assert torch.equal(av, sel2)


def test_parameter_budget():
    torch.manual_seed(0)
    m = AuxForecaster(build_model(MODEL_PRESETS["tsfm"]))
    n = m.num_parameters()
    assert n["total"] == 4_690_848 and n["fusion_trainable"] == 442_944 and n["total"] <= 5_000_000
    assert all(not p.requires_grad for p in m.base.parameters())


@pytest.mark.skipif(not (GIFT / "ett1/W").exists() or not B0.exists(), reason="needs GIFT data and B0")
def test_gift_aux_cut_and_B_reproduced():
    from tsfm.benchmarks.aux_eval import aux_predictor, load_aux
    from tsfm.benchmarks.gift_eval import all_configs, load_task
    from tsfm.benchmarks.predictor import model_predictor
    from tsfm.training.trainer import load_model

    for name in ("ett1/W/short", "bizitobs_l2c/H/short"):
        cfg = next(c for c in all_configs() if c.config_name.startswith(name.rsplit("/", 1)[0]) and c.term == "short")
        task = load_task(GIFT, cfg, "dev")
        aux = load_aux(GIFT, cfg, task)
        assert len(aux) == len(task.contexts)
        assert all(a.shape[1] == len(c) for a, c in zip(aux, task.contexts))  # cut at the origin
        b = load_model(B0)
        ref = model_predictor(b, "cpu", 64, 4096, full_horizon=True)(task.contexts, task.prediction_length, task.seasonality)
        m = AuxForecaster(b)  # zero init
        got = aux_predictor(m, "cpu", 64, 4096, full_horizon=True)(task.contexts, aux, task.prediction_length)
        assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1])
        off = aux_predictor(m, "cpu", 64, 4096, full_horizon=True)(task.contexts, [a[:0] for a in aux], task.prediction_length)
        assert np.array_equal(ref[1], off[1])
