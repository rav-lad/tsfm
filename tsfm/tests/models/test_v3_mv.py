"""Tests for Phase B (tsfm_v3_mv): zero-init gated GroupAttention, partial init,
differential LR, upgraded multivariate generator, and grouped GIFT-Eval predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tsfm.benchmarks.predictor import model_predictor
from tsfm.data import Episode, Role, SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.validation import check_episode
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.training import split_batch, to_torch
from tsfm.training.trainer import TrainConfig, Trainer, load_model

CONFIG_V3_MV = Path(__file__).parents[2] / "configs" / "v3_mv_finetune.yaml"


def _make_mv_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    eps = []
    # Ep 0: 3 all-TARGET channels (L=64, H=24)
    for C, L, roles in [
        (3, 64, [Role.TARGET, Role.TARGET, Role.TARGET]),
        (1, 64, [Role.TARGET]),
        (4, 48, [Role.TARGET, Role.PAST_ONLY, Role.TARGET, Role.KNOWN_FUTURE]),
    ]:
        H = 24
        vals = rng.normal(0.0, 2.0, size=(C, L + H)).astype(np.float32)
        obs = np.zeros((C, L + H), dtype=bool)
        obs[:, :L] = True
        obs[0, 5] = False  # missing point in history
        loss_m = np.zeros((C, H), dtype=bool)
        for c, r in enumerate(roles):
            if r == Role.TARGET:
                loss_m[c] = True
            if r == Role.KNOWN_FUTURE:
                obs[c, L:] = True
        eps.append(
            Episode(
                values=vals,
                observed_mask=obs,
                loss_mask=loss_m,
                roles=np.array(roles, dtype=np.int8),
                context_length=L,
                prediction_length=H,
                origin=L,
            )
        )
    return to_torch(collate_episodes(eps, pad_to_multiple=8), "cpu")


def test_v3_mv_presets_and_group_layers():
    m = build_model(MODEL_PRESETS["tsfm_v3_mv"])
    n_params = m.num_parameters()
    assert 9_000_000 < n_params < 9_500_000, f"unexpected tsfm_v3_mv params: {n_params}"
    group_idxs = [i for i, blk in enumerate(m.blocks) if blk.group_attn is not None]
    assert group_idxs == [1, 3, 5, 7, 9]

    tiny = build_model(MODEL_PRESETS["tiny_v3_mv"])
    assert [i for i, blk in enumerate(tiny.blocks) if blk.group_attn is not None] == [1, 3]


def test_zero_init_exact_equivalence_to_univariate_v3():
    torch.manual_seed(42)
    base = build_model(MODEL_PRESETS["tiny_v3"]).eval()
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).eval()
    res = mv.load_state_dict(base.state_dict(), strict=False)
    assert not res.unexpected_keys
    assert res.missing_keys and all(".group_attn." in k for k in res.missing_keys)

    batch = _make_mv_batch(seed=1)
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out_base = base(**inputs)
        out_mv = mv(**inputs)

    torch.testing.assert_close(out_mv["prediction"], out_base["prediction"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_mv["quantiles"], out_base["quantiles"], atol=1e-5, rtol=1e-5)


def test_group_attention_cross_channel_and_padding_isolation():
    torch.manual_seed(7)
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).eval()
    # Open gates so cross-channel attention is active
    with torch.no_grad():
        for blk in mv.blocks:
            if blk.group_attn is not None:
                blk.group_attn.gate.fill_(0.5)

    batch = _make_mv_batch(seed=2)
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out0 = mv(**inputs)

    # 1) Non-constant perturbation on channel 1 of episode 0 MUST change channel 0 of episode 0,
    #    and MUST NOT change episode 1 or episode 2 (constant shifts are absorbed by per-channel norm).
    inputs_pert = {k: v.clone() for k, v in inputs.items()}
    inputs_pert["input_values"][0, 1, :64] += torch.linspace(-5.0, 5.0, 64)
    with torch.no_grad():
        out1 = mv(**inputs_pert)
    diff_ep0_ch0 = (out1["prediction"][0, 0] - out0["prediction"][0, 0]).abs().max().item()
    assert diff_ep0_ch0 > 1e-4, f"expected cross-channel influence, got {diff_ep0_ch0}"
    torch.testing.assert_close(out1["prediction"][1], out0["prediction"][1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out1["prediction"][2], out0["prediction"][2], atol=0.0, rtol=0.0)

    # 2) Perturbing a padded channel (episode 0, channel 3 where role == -1) has ZERO effect.
    inputs_pad = {k: v.clone() for k, v in inputs.items()}
    inputs_pad["input_values"][0, 3, :] = 12345.0
    with torch.no_grad():
        out_pad = mv(**inputs_pad)
    torch.testing.assert_close(out_pad["prediction"], out0["prediction"], atol=0.0, rtol=0.0)

    # 3) Single-channel episode (episode 1) padded to C=4 matches standalone C=1 bit-for-bit.
    solo_inputs = {k: v[1:2, :1] if v.ndim >= 2 and k != "lengths" else v[1:2] for k, v in inputs.items()}
    with torch.no_grad():
        out_solo = mv(**solo_inputs)
    torch.testing.assert_close(out_solo["prediction"][0, 0], out0["prediction"][1, 0], atol=1e-5, rtol=1e-5)


def test_zero_future_leakage_and_k_invariance():
    torch.manual_seed(9)
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).eval()
    with torch.no_grad():
        for blk in mv.blocks:
            if blk.group_attn is not None:
                blk.group_attn.gate.fill_(0.6)

    batch = _make_mv_batch(seed=3)
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out_ref = mv(**inputs, horizon=24)

    # Perturb all future entries (even KNOWN_FUTURE channels — model must strictly ignore future)
    inputs_fut = {k: v.clone() for k, v in inputs.items()}
    inputs_fut["input_values"][..., 64:] = 99999.0
    with torch.no_grad():
        out_fut = mv(**inputs_fut, horizon=24)
    torch.testing.assert_close(out_fut["prediction"], out_ref["prediction"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_fut["quantiles"], out_ref["quantiles"], atol=0.0, rtol=0.0)

    # Strict K-invariance: horizon=24 == horizon=128[:, :24]
    with torch.no_grad():
        out_long = mv(**inputs, horizon=128)
    torch.testing.assert_close(out_long["prediction"][..., :24], out_ref["prediction"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_long["quantiles"][..., :24, :], out_ref["quantiles"], atol=1e-5, rtol=1e-5)


def test_zero_init_gate_receives_nonzero_gradient_step1():
    torch.manual_seed(11)
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).train()
    batch = _make_mv_batch(seed=4)
    inputs, labels = split_batch(batch)
    opt = torch.optim.AdamW(mv.parameters(), lr=1e-3)

    # Step 1: gate starts at 0, must receive non-zero finite gradient
    out = mv(**inputs)
    loss = ((out["prediction"] - labels["target_future"]) ** 2 * labels["loss_mask"]).mean()
    loss.backward()
    gates = [blk.group_attn.gate for blk in mv.blocks if blk.group_attn is not None]
    assert all(g.grad is not None and torch.isfinite(g.grad).all() and g.grad.abs().sum() > 0 for g in gates)
    opt.step()
    opt.zero_grad()

    # Step 2: qkv and out now also receive non-zero finite gradients
    out2 = mv(**inputs)
    loss2 = ((out2["prediction"] - labels["target_future"]) ** 2 * labels["loss_mask"]).mean()
    loss2.backward()
    for blk in mv.blocks:
        if blk.group_attn is not None:
            assert blk.group_attn.qkv.weight.grad is not None
            assert blk.group_attn.qkv.weight.grad.abs().sum() > 0
            assert blk.group_attn.out.weight.grad.abs().sum() > 0


def test_grouped_multivariate_predictor_zero_init_and_active():
    torch.manual_seed(13)
    base = build_model(MODEL_PRESETS["tiny_v3"]).eval()
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).eval()
    mv.load_state_dict(base.state_dict(), strict=False)

    rng = np.random.default_rng(10)
    # 7-variate item (like ett1) + 5-variate non-negative item + 1 univariate item
    contexts, item_ids = [], []
    for d in range(7):
        contexts.append(rng.normal(10.0, 2.0, size=96).astype(np.float32))
        item_ids.append(f"ett_item0_dim{d}@96")
    for d in range(5):
        contexts.append(np.abs(rng.normal(2.0, 1.0, size=64)).astype(np.float32))
        item_ids.append(f"pos_item1_dim{d}@64")
    contexts.append(rng.normal(0.0, 1.0, size=80).astype(np.float32))
    item_ids.append("uni_item2@80")

    pred_uni = model_predictor(base, "cpu", batch_size=8, max_context=128, symmetric=True, clip_nonnegative=True)
    pred_mv = model_predictor(
        mv, "cpu", batch_size=8, max_context=128, symmetric=True, clip_nonnegative=True, multivariate_group=True
    )
    assert getattr(pred_mv, "accepts_item_ids", False) is True
    assert getattr(pred_uni, "accepts_item_ids", False) is False

    fc_u, fq_u = pred_uni(contexts, 24, 1)
    fc_m, fq_m = pred_mv(contexts, 24, 1, item_ids=item_ids)
    np.testing.assert_allclose(fc_m, fc_u, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(fq_m, fq_u, atol=1e-4, rtol=1e-4)
    # Non-negative items stayed >= 0
    assert (fc_m[7:12] >= 0.0).all() and (fq_m[7:12] >= 0.0).all()

    # Open gates: grouped prediction now differs on multivariate items, stays identical on univariate item
    with torch.no_grad():
        for blk in mv.blocks:
            if blk.group_attn is not None:
                blk.group_attn.gate.fill_(0.5)
    fc_m2, fq_m2 = pred_mv(contexts, 24, 1, item_ids=item_ids)
    assert np.isfinite(fc_m2).all() and np.isfinite(fq_m2).all()
    assert np.abs(fc_m2[:7] - fc_u[:7]).max() > 1e-4
    np.testing.assert_allclose(fc_m2[12], fc_u[12], atol=1e-4, rtol=1e-4)
    assert (np.diff(fq_m2, axis=-1) >= -1e-5).all()  # non-crossing quantiles


def test_v3_mv_finetune_config_and_all_target_systems():
    cfg = load_config(CONFIG_V3_MV)
    src = SyntheticEpisodeSource(cfg, split="debug", seed=123)
    systems_seen: set[str] = set()
    channels_seen: set[int] = set()
    eps = []
    for i in range(60):
        ep = src.episode(i)
        check_episode(ep)
        channels_seen.add(ep.n_channels)
        sys_name = ep.meta.get("latent_parameters", {}).get("system")
        if sys_name:
            systems_seen.add(sys_name)
        if len(eps) < 8:
            eps.append(ep)
    assert 1 in channels_seen and max(channels_seen) >= 4
    assert {"factor_group", "var_seasonal", "cointegrated_group", "null_independent"}.issubset(systems_seen)
    batch = to_torch(collate_episodes(eps, pad_to_multiple=8), "cpu")
    inputs, _ = split_batch(batch)
    mv = build_model(MODEL_PRESETS["tiny_v3_mv"]).eval()
    with torch.no_grad():
        out = mv(**inputs)
    assert torch.isfinite(out["prediction"]).all() and torch.isfinite(out["quantiles"]).all()


def test_trainer_partial_init_differential_lr_and_ema(tmp_path):
    # Stage A: train tiny_v3 for 2 steps
    run_a = tmp_path / "stageA"
    cfg_a = TrainConfig(
        model="tiny_v3",
        data_config=str(CONFIG_V3_MV),
        run_dir=str(run_a),
        total_episodes=8,
        batch_size=4,
        lr=1e-3,
        warmup_steps=1,
        num_workers=0,
        device="cpu",
        seed=0,
        log_every=2,
        eval_every=2,
        val_suites=[],
        ema_decay=0.99,
    )
    Trainer(cfg_a).train()
    assert (run_a / "ema.pt").exists()

    # Strict init without allow_partial_init must still fail
    with pytest.raises(ValueError, match="differs from preset"):
        Trainer(
            TrainConfig(
                model="tiny_v3_mv",
                data_config=str(CONFIG_V3_MV),
                run_dir=str(tmp_path / "fail_strict"),
                total_episodes=8,
                batch_size=4,
                num_workers=0,
                device="cpu",
                val_suites=[],
                init_from=str(run_a / "ema.pt"),
                allow_partial_init=False,
            )
        )

    # Partial init + 3x LR on group_attn + EMA + resume
    run_b = tmp_path / "stageB"
    cfg_b = TrainConfig(
        model="tiny_v3_mv",
        data_config=str(CONFIG_V3_MV),
        run_dir=str(run_b),
        total_episodes=16,
        batch_size=4,
        lr=1e-4,
        new_param_lr_mult=3.0,
        warmup_steps=2,
        num_workers=0,
        device="cpu",
        seed=1,
        log_every=2,
        eval_every=2,
        stop_after_steps=2,
        val_suites=[],
        ema_decay=0.99,
        init_from=str(run_a / "ema.pt"),
        allow_partial_init=True,
    )
    tr = Trainer(cfg_b)
    base_lrs = sorted({round(lr, 8) for lr in tr.sched.base_lrs})
    assert base_lrs == [1e-4, 3e-4]
    step0_lrs = sorted({round(g["lr"], 8) for g in tr.opt.param_groups})
    assert step0_lrs == [5e-5, 1.5e-4]  # warmup_steps=2 -> factor 1/2 at step 0
    tr.train()
    assert (run_b / "ema.pt").exists() and tr.step == 2

    # Resume for remaining 2 steps and verify load_model works on ema.pt
    cfg_b.stop_after_steps = None
    tr2 = Trainer(cfg_b, resume=True)
    tr2.train()
    assert tr2.step == 4
    loaded = load_model(run_b / "ema.pt", "cpu")
    assert loaded.cfg.group_attention is True
