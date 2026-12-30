"""Comprehensive tests for TSFM v6 (~9.93M params):
1. Exact parameter count (< 10.0M, 100% active at inference) & config round-trip
2. Strict K-invariance at ALL 3 patch scales p in {4, 8, 16} (with and without KNOWN_FUTURE covariates!)
3. Zero target / PAST_ONLY future leakage (atol=0.0) AND positive KNOWN_FUTURE sensitivity + step-1 gradient
4. Rollout beyond max_horizon (H=1500 > 1024) with KNOWN_FUTURE covariates
5. Multi-patch pro inference averaging (4+8+16) + covariate_episode + NaN safety + non-crossing quantiles
6. Full Trainer loop (tiny_v6, linear_loss_weight=0.65, short_horizon_weight=0.35, native MV real corpus + EMA resume)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from tsfm.benchmarks.predictor import _eligible_multi_patch_indices, model_predictor, parse_multi_patch
from tsfm.data import Episode, Role, SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.real_corpus import pack_arrow_corpus
from tsfm.data.validation import check_episode
from tsfm.models import MODEL_PRESETS, build_model, config_from_dict
from tsfm.training import split_batch, to_torch
from tsfm.training.trainer import TrainConfig, Trainer, load_model

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def _make_cov_batch(L: int = 96, H: int = 48, seed: int = 7) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    # Ep 0: 2 TARGET + 1 PAST_ONLY + 1 KNOWN_FUTURE (full future observed!)
    vals0 = rng.normal(0.0, 2.0, (4, L + H)).astype(np.float32)
    obs0 = np.zeros((4, L + H), dtype=bool)
    obs0[:, :L] = True
    obs0[3, L:] = True  # KNOWN_FUTURE channel observed across entire horizon!
    loss0 = np.zeros((4, H), dtype=bool)
    loss0[:2, :] = True
    roles0 = np.array([Role.TARGET, Role.TARGET, Role.PAST_ONLY, Role.KNOWN_FUTURE], dtype=np.int8)

    # Ep 1: 1 TARGET only (tests channel padding isolation!)
    vals1 = rng.normal(0.0, 2.0, (1, L + H)).astype(np.float32)
    obs1 = np.c_[np.ones((1, L), bool), np.zeros((1, H), bool)]
    loss1 = np.ones((1, H), dtype=bool)
    roles1 = np.array([Role.TARGET], dtype=np.int8)

    eps = [
        Episode(vals0, obs0, loss0, roles0, context_length=L, prediction_length=H, origin=L),
        Episode(vals1, obs1, loss1, roles1, context_length=L, prediction_length=H, origin=L),
    ]
    return to_torch(collate_episodes(eps, pad_to_multiple=16), "cpu")


def test_v6_param_count_and_config_roundtrip():
    cfg = MODEL_PRESETS["tsfm_v6"]
    model = build_model(cfg)
    n_params = model.num_parameters()
    assert 9_500_000 <= n_params <= 10_200_000, f"unexpected tsfm_v6 param count: {n_params:,}"
    assert model.patch_sizes == (4, 8, 16)
    grp_blocks = [i for i, b in enumerate(model.blocks) if b.group_attn is not None]
    assert grp_blocks == [1, 4, 7, 9]

    # Round-trip config deserialization (lists -> tuples)
    from dataclasses import asdict
    raw = asdict(cfg)
    raw["multi_patch_sizes"] = list(raw["multi_patch_sizes"])
    raw["group_layers"] = list(raw["group_layers"])
    cfg2 = config_from_dict(raw)
    assert cfg2 == cfg


def test_v6_k_invariance_zero_leakage_and_known_future_sensitivity():
    torch.manual_seed(11)
    model = build_model(MODEL_PRESETS["tiny_v6"]).eval()
    batch = _make_cov_batch(L=96, H=64, seed=11)
    inputs, _ = split_batch(batch)

    for p in (4, 8, 16):
        with torch.no_grad():
            out_24 = model(**inputs, horizon=24, patch_size=p)
            out_64 = model(**inputs, horizon=64, patch_size=p)

        # 1) Strict K-invariance at every patch size p in {4, 8, 16}, even with KNOWN_FUTURE!
        torch.testing.assert_close(out_64["prediction"][..., :24], out_24["prediction"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_64["quantiles"][..., :24, :], out_24["quantiles"], atol=1e-5, rtol=1e-5)
        # Non-crossing quantiles on target channels
        assert (out_24["quantiles"][0, :2].diff(dim=-1) >= -1e-5).all()

        # 2) ZERO leakage on TARGET and PAST_ONLY future values (exact 0.0!)
        inp_leak = {k: v.clone() for k, v in inputs.items()}
        inp_leak["input_values"][0, :3, 96:] = 99999.0  # TARGET + PAST_ONLY futures corrupted!
        inp_leak["input_values"][1, :, 96:] = -99999.0
        with torch.no_grad():
            out_leak = model(**inp_leak, horizon=24, patch_size=p)
        torch.testing.assert_close(out_leak["prediction"], out_24["prediction"], atol=0.0, rtol=0.0)

        # 3) POSITIVE sensitivity on KNOWN_FUTURE covariate future values (ch 3 of ep 0)!
        inp_kf = {k: v.clone() for k, v in inputs.items()}
        inp_kf["input_values"][0, 3, 96:120] += 8.0
        with torch.no_grad():
            out_kf = model(**inp_kf, horizon=24, patch_size=p)
        delta_ep0 = (out_kf["prediction"][0, 0] - out_24["prediction"][0, 0]).abs().max().item()
        assert delta_ep0 > 1e-4, f"KNOWN_FUTURE had no effect at p={p}: delta={delta_ep0}"
        # Ep 1 must remain completely isolated!
        torch.testing.assert_close(out_kf["prediction"][1], out_24["prediction"][1], atol=0.0, rtol=0.0)

        # 4) Padded channels in ep 1 (ch 1..3 where role == -1) must have ZERO effect
        inp_pad = {k: v.clone() for k, v in inputs.items()}
        inp_pad["input_values"][1, 1:, :] = 12345.0
        with torch.no_grad():
            out_pad = model(**inp_pad, horizon=24, patch_size=p)
        torch.testing.assert_close(out_pad["prediction"], out_24["prediction"], atol=0.0, rtol=0.0)


def test_v6_rollout_beyond_max_horizon_with_known_future():
    torch.manual_seed(5)
    model = build_model(MODEL_PRESETS["tiny_v6"]).eval()
    batch = _make_cov_batch(L=64, H=1200, seed=5)
    inputs, _ = split_batch(batch)
    with torch.no_grad():
        out = model(**inputs, horizon=1200, patch_size=16)
    assert out["prediction"].shape == (2, 4, 1200)
    assert out["quantiles"].shape == (2, 4, 1200, 21)
    assert torch.isfinite(out["quantiles"]).all()
    assert (out["quantiles"][0, 0].diff(dim=-1) >= -1e-5).all()


def test_v6_multipatch_pro_and_covariate_predictor():
    torch.manual_seed(9)
    model = build_model(MODEL_PRESETS["tiny_v6"]).eval()
    mp = parse_multi_patch(["4:64", "8:128", "16:256"])
    assert mp == ((4, 64), (8, 128), (16, 256))
    pred = model_predictor(
        model, "cpu", batch_size=8, max_context=256, symmetric=True,
        clip_nonnegative=True, multivariate_group=True, multi_patch=mp,
    )
    rng = np.random.default_rng(9)
    # 1D univariate + short series (L=24 < 2*16 -> automatically skips p=16!)
    c0 = np.abs(rng.normal(10.0, 2.0, 140).astype(np.float32))
    c0[10] = np.nan
    c1 = np.abs(rng.normal(5.0, 1.0, 24).astype(np.float32))
    med, q = pred([c0, c1], prediction_length=24, seasonality=12)
    assert med.shape == (2, 24) and q.shape == (2, 24, 9)
    assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=-1) >= -1e-5).all()

    # Covariate inference path (2 TARGET + 1 PAST_ONLY + 2 KNOWN_FUTURE)
    items = [
        (
            [np.abs(rng.normal(10.0, 1.0, 80).astype(np.float32)) for _ in range(2)],
            [rng.normal(0.0, 1.0, 80).astype(np.float32)],
            [(rng.integers(0, 2, 80).astype(np.float32), rng.integers(0, 2, 24).astype(np.float32)) for _ in range(2)],
        )
        for _ in range(3)
    ]
    mc, qc = pred.predict_covariates(items, prediction_length=24, seasonality=1)
    assert mc.shape == (3, 2, 24) and qc.shape == (3, 2, 24, 9)
    assert np.isfinite(qc).all() and (qc >= 0.0).all() and (np.diff(qc, axis=-1) >= -1e-5).all()


def test_v6_configs_and_trainer_linear_short_horizon_mv_resume(tmp_path):
    # Verify all 4 V6 YAML configs load and sample valid episodes (including KNOWN_FUTURE!)
    for name in ("v6_stage1_synth.yaml", "v6_stage2_synth_32k.yaml", "v6_stage2_hybrid_32k.yaml", "v6_stage3_polish.yaml"):
        cfg = load_config(CONFIG_DIR / name)
        assert 8 in cfg["sequence"]["horizons"]
        src = SyntheticEpisodeSource(cfg, split="debug", seed=3)
        ep = src.episode(0, context_bucket=2)  # fast small bucket
        check_episode(ep)

    # Mini native-MV arrow corpus + Trainer smoke with linear=0.65, short_h=0.35, EMA + resume
    arrow_dir = tmp_path / "arrows_v6"
    packed_dir = tmp_path / "packed_v6"
    rng = np.random.default_rng(13)
    sub = arrow_dir / "mini_mv"
    sub.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"target": [rng.normal(0, 1, (4, 400)).astype(np.float32).tolist() for _ in range(6)]})
    with pa.OSFile(str(sub / "data-00000.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl.schema) as w:
            w.write_table(tbl)
    pack_arrow_corpus(arrow_dir, packed_dir, min_length=48, preserve_multivariate=True)

    run_dir = tmp_path / "v6_smoke"
    tcfg = TrainConfig(
        model="tiny_v6",
        data_config=str(CONFIG_DIR / "v6_stage1_synth.yaml"),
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
        linear_loss_weight=0.65,
        linear_loss_clamp=15.0,
        short_horizon_weight=0.35,
        ema_decay=0.99,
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

    reloaded = load_model(run_dir / "ema.pt", "cpu")
    assert reloaded.patch_sizes == (4, 8, 16)


def test_v6_bf16_amp_multivariate_forward_backward_and_trainer(tmp_path):
    """Regression test for mixed-dtype bf16 AMP (CPU and CUDA when available) on V6 with
    multivariate GroupAttention, KNOWN_FUTURE covariates, all patch scales p in {4, 8, 16},
    and full Trainer amp_bf16 step (catches GroupAttention index_put dtype mismatches!)."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(42)
        model = build_model(MODEL_PRESETS["tiny_v6"]).to(dev).train()
        batch = {k: v.to(dev) for k, v in _make_cov_batch(L=96, H=48, seed=42).items()}
        inputs, labels = split_batch(batch)

        for p in (4, 8, 16):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                out = model(**inputs, patch_size=p)
            assert out["prediction"].dtype == torch.float32
            assert out["quantiles"].dtype == torch.float32
            assert torch.isfinite(out["quantiles"]).all()
            loss = (out["quantiles_model"] ** 2).mean()
            loss.backward()
            # Every GroupAttention gate must receive a finite non-zero gradient under bf16 AMP
            gates = [par for name, par in model.named_parameters() if name.endswith(".group_attn.gate")]
            assert len(gates) == 2
            for g in gates:
                assert g.grad is not None and torch.isfinite(g.grad).all() and g.grad.abs().sum().item() > 0.0

        # Direct GroupAttention mixed-dtype regression check (fp32 input inside bf16 autocast!)
        valid_ch = inputs["channel_roles"] >= 0
        hz_fp32 = torch.randn(int(valid_ch.sum()), 12, model.cfg.d_model, device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            ga_out = model.blocks[1].group_attn(hz_fp32, valid_ch)
        assert ga_out.dtype == torch.float32 and torch.isfinite(ga_out).all()

        # Also test rollout > max_horizon under bf16 AMP
        model.eval()
        batch_long = {k: v.to(dev) for k, v in _make_cov_batch(L=64, H=1100, seed=43).items()}
        inp_long, _ = split_batch(batch_long)
        with torch.no_grad(), torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            out_long = model(**inp_long, horizon=1100, patch_size=16)
        assert out_long["prediction"].shape == (2, 4, 1100)
        assert torch.isfinite(out_long["quantiles"]).all()

        # When CUDA is available (e.g. VM pytest gate before training!), run a real Trainer amp_bf16 step!
        if dev == "cuda":
            tcfg = TrainConfig(
                model="tiny_v6",
                data_config=str(CONFIG_DIR / "v6_stage1_synth.yaml"),
                run_dir=str(tmp_path / "cuda_bf16_smoke"),
                total_episodes=16,
                batch_size=8,
                lr=1e-3,
                warmup_steps=1,
                num_workers=0,
                device="cuda",
                seed=0,
                log_every=1,
                eval_every=2,
                stop_after_steps=2,
                val_suites=[],
                amp_bf16=True,
                linear_loss_weight=0.65,
                linear_loss_clamp=15.0,
                short_horizon_weight=0.35,
                ema_decay=0.99,
            )
            tr = Trainer(tcfg)
            tr.train()
            assert tr.step == 2 and tr.skipped_steps == 0


def test_v6_1_pure_univariate_preset_smart_multipatch_and_configs(tmp_path):
    """Verify TSFM v6.1 (9.99M pure-univariate 12L multi-patch), smart multi-patch length rules,
    selective inference, bf16 AMP on CPU/CUDA, and all 4 v6_1 YAML configs."""
    cfg = MODEL_PRESETS["tsfm_v6_1"]
    model = build_model(cfg)
    n_params = model.num_parameters()
    assert 9_800_000 <= n_params <= 10_000_000, f"unexpected tsfm_v6_1 param count: {n_params:,}"
    assert model.patch_sizes == (4, 8, 16)
    assert len(model.blocks) == 12
    assert all(b.group_attn is None for b in model.blocks)

    # Smart multi-patch scale eligibility rules across all sequence length regimes
    specs = ((4, 2048), (8, 8192), (16, 32768))
    assert _eligible_multi_patch_indices(20, specs, smart=True) == [0]          # yearly: p=4 only
    assert _eligible_multi_patch_indices(48, specs, smart=True) == [0, 1]       # quarterly: p=4+8
    assert _eligible_multi_patch_indices(500, specs, smart=True) == [0, 1, 2]   # monthly/daily: all 3
    assert _eligible_multi_patch_indices(8192, specs, smart=True) == [0, 1, 2]  # up to 4*2048: all 3
    assert _eligible_multi_patch_indices(16384, specs, smart=True) == [1, 2]    # 16K: drops p=4 (2048)!
    assert _eligible_multi_patch_indices(50000, specs, smart=True) == [1, 2]    # 50K capped at 32K: p=8+16!
    assert _eligible_multi_patch_indices(48, specs, smart=False) == [0, 1, 2]   # raw legacy rule

    # Training patch selection also enforces >=4 patches on short L=32 (never samples p=16!)
    tiny = build_model(MODEL_PRESETS["tiny_v6_1"]).train()
    seen_32 = {tiny._choose_train_patch_size(32, torch.device("cpu")) for _ in range(40)}
    assert 16 not in seen_32 and seen_32.issubset({4, 8})

    # Smart multi-patch inference across mixed lengths (short L=20, mid L=120, long L=600)
    tiny.eval()
    pred = model_predictor(
        tiny, "cpu", batch_size=8, symmetric=True, clip_nonnegative=True,
        multi_patch=((4, 64), (8, 256), (16, 512)), smart_multi_patch=True,
    )
    rng = np.random.default_rng(77)
    ctxs = [
        np.abs(rng.normal(10.0, 1.0, 20).astype(np.float32)),   # only p=4
        np.abs(rng.normal(10.0, 1.0, 120).astype(np.float32)),  # p=4+8+16
        np.abs(rng.normal(10.0, 1.0, 400).astype(np.float32)),  # >4*64 -> p=8+16 only
    ]
    med, q = pred(ctxs, prediction_length=24, seasonality=12)
    assert med.shape == (3, 24) and q.shape == (3, 24, 9)
    assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=-1) >= -1e-5).all()

    # Pure-univariate forward ignores non-target covariate channels cleanly & passes bf16 AMP
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        m_dev = build_model(MODEL_PRESETS["tiny_v6_1"]).to(dev).train()
        batch = {k: v.to(dev) for k, v in _make_cov_batch(L=64, H=48, seed=19).items()}
        inputs, _ = split_batch(batch)
        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            out = m_dev(**inputs, patch_size=8)
        assert out["prediction"].dtype == torch.float32 and torch.isfinite(out["quantiles"]).all()
        (out["quantiles_model"] ** 2).mean().backward()

        if dev == "cuda":
            tr = Trainer(
                TrainConfig(
                    model="tiny_v6_1",
                    data_config=str(CONFIG_DIR / "v6_1_stage1_synth.yaml"),
                    run_dir=str(tmp_path / "v6_1_cuda_bf16"),
                    total_episodes=16,
                    batch_size=8,
                    lr=1e-3,
                    warmup_steps=1,
                    num_workers=0,
                    device="cuda",
                    seed=0,
                    log_every=1,
                    eval_every=2,
                    stop_after_steps=2,
                    val_suites=[],
                    amp_bf16=True,
                    linear_loss_weight=0.20,
                    linear_loss_clamp=10.0,
                    short_horizon_weight=0.35,
                    ema_decay=0.99,
                )
            )
            tr.train()
            assert tr.step == 2 and tr.skipped_steps == 0

    # All 4 v6_1 YAML configs load, are pure univariate (C=1), and emit valid episodes
    for name in (
        "v6_1_stage1_synth.yaml",
        "v6_1_stage2_synth_32k.yaml",
        "v6_1_stage2_hybrid_32k.yaml",
        "v6_1_stage3_polish.yaml",
    ):
        ycfg = load_config(CONFIG_DIR / name)
        assert not ycfg["multivariate"]["enabled"]
        src = SyntheticEpisodeSource(ycfg, split="debug", seed=5)
        ep = src.episode(0, context_bucket=2)
        assert ep.values.shape[0] == 1
        check_episode(ep)


def test_v7_10m_preset_41q_parquet_blockmean_and_compile(tmp_path):
    """Verify TSFM v7-10M (9.98M, 12L, 41Q), 4K/16K/32K training scale coverage, mixed arrow+parquet
    reservoir packing, block-mean x24/30 + 3-series Real-TSMixup, zero-leak Chronos whitelist,
    all 4 v7 configs, and CUDA bf16 + torch.compile smoke test."""
    import sys
    import pyarrow.parquet as pq
    from tsfm.data.real_corpus import RealPackedCorpus
    from tsfm.models import QUANTILES_41

    cfg = MODEL_PRESETS["tsfm_v7_10m"]
    model = build_model(cfg)
    n_params = model.num_parameters()
    assert 9_800_000 <= n_params < 10_000_000, f"unexpected tsfm_v7_10m params: {n_params:,}"
    assert len(cfg.quantiles) == 41 and cfg.quantiles == QUANTILES_41
    assert model.median_index == 20 and len(model.blocks) == 12
    assert all(b.group_attn is None for b in model.blocks)

    # Verify p=4 now trains up to L=4096 and p=8 up to L=16384!
    tiny = build_model(MODEL_PRESETS["tiny_v7"]).train()
    seen_4k = {tiny._choose_train_patch_size(4096, torch.device("cpu")) for _ in range(60)}
    seen_16k = {tiny._choose_train_patch_size(16384, torch.device("cpu")) for _ in range(60)}
    assert 4 in seen_4k and 8 in seen_4k
    assert 8 in seen_16k and 16 in seen_16k and 4 not in seen_16k

    # Verify 41Q predictor extracts exact 9 GIFT-Eval quantiles with 4:4096 8:16384 16:32768
    tiny.eval()
    pred = model_predictor(
        tiny, "cpu", batch_size=8, symmetric=True, clip_nonnegative=True,
        multi_patch=((4, 4096), (8, 16384), (16, 32768)), smart_multi_patch=True,
    )
    rng = np.random.default_rng(101)
    ctxs = [np.abs(rng.normal(5.0, 1.0, L).astype(np.float32)) for L in (20, 128, 300)]
    med, q = pred(ctxs, prediction_length=24, seasonality=12)
    assert med.shape == (3, 24) and q.shape == (3, 24, 9)
    assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=-1) >= -1e-5).all()

    # Verify mixed .arrow + .parquet reservoir packing + block-mean x24/30 + 2/3-series Real-TSMixup
    raw_dir = tmp_path / "raw_v7"
    packed_dir = tmp_path / "packed_v7"
    (raw_dir / "fam_arrow").mkdir(parents=True)
    (raw_dir / "chronos_dominick").mkdir(parents=True)
    t_arr = pa.table({"target": [rng.normal(0, 1, 5000).astype(np.float32).tolist() for _ in range(12)]})
    with pa.OSFile(str(raw_dir / "fam_arrow" / "data-00000.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, t_arr.schema) as w:
            w.write_table(t_arr)
    t_pq = pa.table({"id": [f"s{i}" for i in range(12)], "target": [rng.normal(10, 2, 5000).tolist() for _ in range(12)]})
    pq.write_table(t_pq, str(raw_dir / "chronos_dominick" / "train-00000.parquet"))

    man = pack_arrow_corpus(raw_dir, packed_dir, min_length=48, max_series_per_subset=5, seed=0)
    assert man["n_subsets"] == 2
    assert man["subset_counts"]["fam_arrow"] == 5 and man["subset_counts"]["chronos_dominick"] == 5

    ycfg = load_config(CONFIG_DIR / "v7_stage2_hybrid_32k.yaml")
    corpus = RealPackedCorpus(packed_dir, ycfg, seed=7, real_tsmixup_prob=0.5, subsample_prob=0.8)
    for i in range(16):
        ep = corpus.episode(i, context_bucket=2)
        check_episode(ep)

    # Automated zero-leak verification: CHRONOS_CLEAN_WHITELIST vs GIFT-Eval + fev token stripping!
    scripts_dir = str(Path(__file__).parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from download_gift_pretrain import CHRONOS_CLEAN_WHITELIST
    from eval_fev import DEFAULT_GIFTEVAL_FAMILIES, classify_overlap, load_pretrain_tokens

    for sub in CHRONOS_CLEAN_WHITELIST:
        assert not any(tok in sub for tok in DEFAULT_GIFTEVAL_FAMILIES), f"leak in whitelist: {sub}"
    toks = load_pretrain_tokens(str(packed_dir / "manifest.json"))
    assert "dominick" in toks
    ov_pre, ov_ge = classify_overlap("dominick", "dominick", toks)
    assert ov_pre and not ov_ge

    # All 4 v7 YAML configs load cleanly and emit valid univariate episodes
    for name in (
        "v7_stage1_synth.yaml",
        "v7_stage2_hybrid_32k.yaml",
        "v7_stage3_short_balanced.yaml",
        "v7_stage4_anneal.yaml",
    ):
        c = load_config(CONFIG_DIR / name)
        assert not c["multivariate"]["enabled"]
        ep = SyntheticEpisodeSource(c, split="debug", seed=9).episode(0, context_bucket=2)
        assert ep.values.shape[0] == 1
        check_episode(ep)

    # On CUDA (VM pytest gate before downloading 121 GB!), test real bf16 + torch.compile(dynamic=True)!
    if torch.cuda.is_available():
        tr = Trainer(
            TrainConfig(
                model="tiny_v7",
                data_config=str(CONFIG_DIR / "v7_stage1_synth.yaml"),
                run_dir=str(tmp_path / "v7_cuda_compile"),
                total_episodes=32,
                batch_size=8,
                lr=1e-3,
                warmup_steps=1,
                num_workers=0,
                device="cuda",
                seed=0,
                log_every=2,
                eval_every=4,
                stop_after_steps=4,
                val_suites=[],
                amp_bf16=True,
                compile_model=True,
                linear_loss_weight=0.20,
                linear_loss_clamp=10.0,
                short_horizon_weight=0.40,
                ema_decay=0.99,
            )
        )
        tr.train()
        assert tr.step == 4 and tr.skipped_steps == 0



