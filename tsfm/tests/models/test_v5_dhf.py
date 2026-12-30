"""Strict tests for TSFM v5 (~10M Causal DHF + Context GroupAttention + native real MV corpus)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from tsfm.benchmarks.predictor import model_predictor
from tsfm.data import Episode, Role, SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.real_corpus import RealPackedCorpus, pack_arrow_corpus
from tsfm.data.validation import check_episode
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.models.forecaster_v5 import causal_prefix_features
from tsfm.training import split_batch, to_torch
from tsfm.training.trainer import TrainConfig, Trainer, load_model

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def _write_fake_mv_arrow_corpus(root: Path) -> None:
    rng = np.random.default_rng(123)
    sub1 = root / "mini_uni"
    sub1.mkdir(parents=True, exist_ok=True)
    t1 = [
        (5.0 + 2.0 * np.sin(np.arange(800, dtype=np.float32) / 12.0) + rng.normal(0, 0.2, 800)).astype(np.float32).tolist()
        for _ in range(8)
    ]
    tbl1 = pa.table({"item_id": [f"u{i}" for i in range(8)], "target": t1})
    with pa.OSFile(str(sub1 / "data-00000.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl1.schema) as w:
            w.write_table(tbl1)

    sub2 = root / "mini_mv"
    sub2.mkdir(parents=True, exist_ok=True)
    t2 = []
    for _ in range(6):
        base = np.sin(np.arange(700, dtype=np.float32) / 24.0)
        arr = np.stack([base * (d + 1) + rng.normal(0, 0.3, 700) for d in range(5)], axis=0).astype(np.float32)
        t2.append(arr.tolist())
    tbl2 = pa.table({"item_id": [f"m{i}" for i in range(6)], "target": t2})
    with pa.OSFile(str(sub2 / "data-00000.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl2.schema) as w:
            w.write_table(tbl2)


def test_v5_param_count_and_architecture():
    m = build_model(MODEL_PRESETS["tsfm_v5"])
    n_params = m.num_parameters()
    assert 9_500_000 < n_params < 10_600_000, f"unexpected tsfm_v5 param count: {n_params}"
    group_idxs = [i for i, blk in enumerate(m.blocks) if blk.group_attn is not None]
    assert group_idxs == [1, 3, 5, 7, 9]
    assert m.dhf_aux_head is not None


def test_causal_prefix_exact_causality_and_affine_invariance():
    torch.manual_seed(0)
    N, T, p = 4, 96, 8
    x = torch.randn(N, T) * 5.0 + 100.0
    obs = torch.ones(N, T, dtype=torch.bool)
    obs[0, :10] = False  # leading missing / left padding
    obs[1, 25] = False  # interior gap
    real = torch.ones(N, T, dtype=torch.bool)
    real[0, :8] = False

    f0 = causal_prefix_features(x, obs, real, patch_size=p, local_window=32)

    # 1) Strict causality: perturbing steps >= 48 (patch >= 6) must leave patches 0..5 untouched bit-for-bit!
    x_fut = x.clone()
    x_fut[:, 48:] += 9999.0
    f_fut = causal_prefix_features(x_fut, obs, real, patch_size=p, local_window=32)
    for key in ("tokens", "loc_p", "scale_p", "last_u_p"):
        torch.testing.assert_close(f_fut[key][:, :6], f0[key][:, :6], atol=0.0, rtol=0.0)

    # 2) Strict affine invariance (cancels collate_episodes RobustScaler, zero leakage from L into prefix p!):
    x_aff = x * 37.5 - 12345.6
    f_aff = causal_prefix_features(x_aff, obs, real, patch_size=p, local_window=32)
    torch.testing.assert_close(f_aff["tokens"], f0["tokens"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(f_aff["last_u_p"], f0["last_u_p"], atol=1e-4, rtol=1e-4)


def test_dhf_prefix_truncation_equivalence_univariate_and_multivariate():
    """Gold-standard DHF theorem: interior DHF origin p_m inside a full-length forward pass MUST
    produce the EXACT same forecast as truncating the series at (p_m + 1) * patch_size and running
    standard inference — for BOTH univariate and multivariate groups!"""
    torch.manual_seed(42)
    model = build_model(MODEL_PRESETS["tiny_v5"]).eval()

    # Multivariate batch: B=2, C=3 (all valid), L=96 (12 patches of 8)
    B, C, L, p = 2, 3, 96, 8
    N = B * C
    x_full = torch.randn(N, L) * 3.0 + 10.0
    obs_full = torch.ones(N, L, dtype=torch.bool)
    real_full = torch.ones(N, L, dtype=torch.bool)
    valid_ch = torch.ones(B, C, dtype=torch.bool)

    # Origin patch p_m = 5 -> first (5+1)*8 = 48 steps!
    origin_p = 5
    L_trunc = (origin_p + 1) * p
    H_short = model.cfg.dhf_short_patches * p  # 4 * 8 = 32 steps
    override = torch.full((N, 1), origin_p, dtype=torch.long)

    with torch.no_grad():
        model._train_aux = None
        _ = model.forecast_series(
            x_full, obs_full, real_full, horizon=H_short, valid_ch=valid_ch,
            enable_dhf=True, dhf_origins_override=override,
        )
        aux = model._train_aux
        assert aux is not None and "q_dhf" in aux
        q_dhf = aux["q_dhf"][:, 0]  # [N, H_short, Q]
        loc_dhf = aux["dhf_loc"][:, 0]
        scale_dhf = aux["dhf_scale"][:, 0]
        pred_dhf = torch.sinh(q_dhf.clamp(-20.0, 20.0)) * scale_dhf[:, None, None] + loc_dhf[:, None, None]

        # Standard inference on the prefix truncated at L_trunc = 48 (zero knowledge of steps 48..95!)
        model._train_aux = None
        pred_trunc = model.forecast_series(
            x_full[:, :L_trunc], obs_full[:, :L_trunc], real_full[:, :L_trunc],
            horizon=H_short, valid_ch=valid_ch, enable_dhf=False,
        )

    torch.testing.assert_close(pred_dhf, pred_trunc, atol=1e-4, rtol=1e-4)


def test_v5_zero_future_leakage_group_attn_and_k_invariance():
    torch.manual_seed(7)
    model = build_model(MODEL_PRESETS["tiny_v5"]).eval()
    rng = np.random.default_rng(7)
    eps = [
        Episode(
            values=rng.normal(0, 2, (3, 88)).astype(np.float32),
            observed_mask=np.c_[np.ones((3, 64), bool), np.zeros((3, 24), bool)],
            loss_mask=np.ones((3, 24), bool),
            roles=np.full(3, Role.TARGET, np.int8),
            context_length=64,
            prediction_length=24,
            origin=64,
        ),
        Episode(
            values=rng.normal(0, 2, (1, 72)).astype(np.float32),
            observed_mask=np.c_[np.ones((1, 48), bool), np.zeros((1, 24), bool)],
            loss_mask=np.ones((1, 24), bool),
            roles=np.array([Role.TARGET], np.int8),
            context_length=48,
            prediction_length=24,
            origin=48,
        ),
    ]
    batch = to_torch(collate_episodes(eps, pad_to_multiple=8), "cpu")
    inputs, _ = split_batch(batch)

    with torch.no_grad():
        out_24 = model(**inputs, horizon=24)
        out_128 = model(**inputs, horizon=128)
    # 1) Strict K-invariance
    torch.testing.assert_close(out_128["prediction"][..., :24], out_24["prediction"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_128["quantiles"][..., :24, :], out_24["quantiles"], atol=1e-5, rtol=1e-5)

    # 2) Zero future leakage
    inp_fut = {k: v.clone() for k, v in inputs.items()}
    inp_fut["input_values"][..., 64:] = 99999.0
    with torch.no_grad():
        out_fut = model(**inp_fut, horizon=24)
    torch.testing.assert_close(out_fut["prediction"], out_24["prediction"], atol=0.0, rtol=0.0)

    # 3) Non-constant perturbation on ch1 affects ch0 in ep0, does NOT affect ep1 or padded channels
    inp_ch = {k: v.clone() for k, v in inputs.items()}
    inp_ch["input_values"][0, 1, :64] += torch.linspace(-5.0, 5.0, 64)
    with torch.no_grad():
        out_ch = model(**inp_ch, horizon=24)
    assert (out_ch["prediction"][0, 0] - out_24["prediction"][0, 0]).abs().max().item() > 1e-4
    torch.testing.assert_close(out_ch["prediction"][1], out_24["prediction"][1], atol=0.0, rtol=0.0)

    # 4) Perturbing padded channels (ep1, ch1 & ch2 where role == -1) has zero effect
    inp_pad = {k: v.clone() for k, v in inputs.items()}
    inp_pad["input_values"][1, 1:, :] = 12345.0
    with torch.no_grad():
        out_pad = model(**inp_pad, horizon=24)
    torch.testing.assert_close(out_pad["prediction"], out_24["prediction"], atol=0.0, rtol=0.0)


def test_native_multivariate_real_corpus_packing_and_sampling(tmp_path):
    arrow_dir = tmp_path / "arrows_mv"
    packed_dir = tmp_path / "packed_mv"
    _write_fake_mv_arrow_corpus(arrow_dir)

    man = pack_arrow_corpus(arrow_dir, packed_dir, min_length=48, preserve_multivariate=True, max_group_channels=8)
    assert man["n_subsets"] == 2
    assert man["n_mv_items"] == 6
    assert man["n_series"] == 8 + 6  # 8 uni + 6 native [5, 700] MV items

    cfg = load_config(CONFIG_DIR / "v5_stage2_hybrid.yaml")
    corpus = RealPackedCorpus(packed_dir, cfg, seed=7, mv_prob=0.6, subsample_prob=0.4, max_mv_channels=5)
    n_uni, n_mv, n_decoy = 0, 0, 0
    for i in range(40):
        ep = corpus.episode(i)
        check_episode(ep)
        if ep.n_channels == 1:
            n_uni += 1
        else:
            n_mv += 1
            assert (ep.roles == Role.TARGET).all()
            n_decoy += int(ep.meta.get("decoy_injected", False))
    assert n_uni > 5 and n_mv > 10 and n_decoy >= 1

    # Deterministic replay
    a, b = corpus.episode(99), corpus.episode(99)
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.observed_mask, b.observed_mask)


def test_v5_trainer_dhf_loss_multivariate_real_and_ema_resume(tmp_path):
    arrow_dir = tmp_path / "arrows_mv"
    packed_dir = tmp_path / "packed_mv"
    _write_fake_mv_arrow_corpus(arrow_dir)
    pack_arrow_corpus(arrow_dir, packed_dir, min_length=48, preserve_multivariate=True)

    run_dir = tmp_path / "v5_smoke"
    tcfg = TrainConfig(
        model="tiny_v5",
        data_config=str(CONFIG_DIR / "v5_stage2_hybrid.yaml"),
        run_dir=str(run_dir),
        total_episodes=16,
        batch_size=4,
        lr=1e-3,
        warmup_steps=1,
        num_workers=0,
        device="cpu",
        seed=0,
        log_every=2,
        eval_every=2,
        stop_after_steps=2,
        val_suites=[],
        linear_loss_weight=0.15,
        ema_decay=0.99,
        dhf_loss_weight=0.50,
        dhf_aux_weight=0.25,
        real_corpus_dir=str(packed_dir),
        real_mix_prob=0.5,
        real_mv_prob=0.5,
        real_subsample_prob=0.3,
    )
    tr1 = Trainer(tcfg)
    tr1.train()
    assert tr1.step == 2 and (run_dir / "ema.pt").exists()

    tcfg.stop_after_steps = None
    tr2 = Trainer(tcfg, resume=True)
    tr2.train()
    assert tr2.step == 4

    # Reload ema.pt and test grouped multivariate predictor end-to-end
    loaded = load_model(run_dir / "ema.pt", "cpu")
    assert loaded.cfg.causal_dhf is True and loaded.cfg.group_attention is True
    rng = np.random.default_rng(3)
    ctxs = [rng.normal(5.0, 1.0, 96).astype(np.float32) for _ in range(4)]
    iids = [f"item0_dim{d}@96" for d in range(4)]
    pred_mv = model_predictor(loaded, "cpu", batch_size=8, max_context=128, symmetric=True, clip_nonnegative=True, multivariate_group=True)
    fc, fq = pred_mv(ctxs, 24, 1, item_ids=iids)
    assert fc.shape == (4, 24) and fq.shape == (4, 24, 9)
    assert np.isfinite(fc).all() and np.isfinite(fq).all()
    assert (np.diff(fq, axis=-1) >= -1e-5).all()


def test_v5_strided_aux_head_long_context_and_flash_fastpath(tmp_path):
    """When P > 256 (e.g. L=2400 -> P=300), dhf_aux_head caps origins at <=256 ending at P-1
    and _dhf_losses computes exact finite gradients cleanly."""
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    L, H = 2400, 48  # P = 300 > 256, exact discrete length -> key_mask.all() == True
    eps = [
        Episode(
            values=rng.normal(0, 1, (2, L + H)).astype(np.float32),
            observed_mask=np.c_[np.ones((2, L), bool), np.zeros((2, H), bool)],
            loss_mask=np.ones((2, H), bool),
            roles=np.full(2, Role.TARGET, np.int8),
            context_length=L,
            prediction_length=H,
            origin=L,
        )
    ]
    batch = to_torch(collate_episodes(eps, pad_to_multiple=8), "cpu")
    inputs, labels = split_batch(batch)
    tcfg = TrainConfig(
        model="tiny_v5",
        data_config=str(CONFIG_DIR / "v5_stage3_polish.yaml"),
        run_dir=str(tmp_path / "strided"),
        total_episodes=4,
        batch_size=1,
        num_workers=0,
        device="cpu",
        val_suites=[],
        dhf_loss_weight=0.30,
        dhf_aux_weight=0.15,
    )
    tr = Trainer(tcfg)
    tr.model.train()
    out = tr.model(**inputs)
    pack = out["dhf_pack"]
    aux_idx = pack["aux_idx"]
    assert aux_idx.numel() <= 256
    assert int(aux_idx[-1].item()) == (L // 8) - 1
    assert pack["q_aux"].shape[1] == aux_idx.numel()
    loss = tr.loss(out, labels) + tr._dhf_losses(pack, labels, inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in tr.model.dhf_aux_head.parameters())
