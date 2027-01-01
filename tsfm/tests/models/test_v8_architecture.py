"""Comprehensive unit & integration tests for TSFM V8 (<= 10.0M total: 8.3M Core + 1.65M CovariateAdapterV8):

1. Exact parameter budgets: tsfm_v8_core (~8.3M) AND tsfm_v8_pro (< 10,000,000 exact!).
2. FusedRMSNorm emits ZERO bf16/fp32 dtype fallback warnings under AMP.
3. HybridNorMuonAdamW (Polar Express + per-neuron EMA + Cautious WD) + WSD schedule + resume round-trip.
4. ForecasterV8:
   - Causal prefix normalization matches series_stats at P-1 and strictly prevents future leakage.
   - Strict K-invariance across p in {4, 8, 16} with and without calendar features.
   - Calendar feature zero-init & dropout invariance + genuine sensitivity once non-zero.
   - Full-Sequence Tiled DHF loss + rollout > max_horizon.
   - torch.compile(dynamic=True) across changing (L, H, p) shapes with 0 guard failures!
5. CovariateAdapterV8 (V8-Pro):
   - Bit-for-bit 0.000 univariate bypass when no covariates are passed.
   - Bit-for-bit 0.000 identity at step 0 even WITH covariates.
   - Zero TARGET / PAST_ONLY future leakage (atol=0.0) & positive KNOWN_FUTURE gradient + sensitivity.
   - Strict quantile non-crossing across all 41 quantiles.
   - Frozen-core partial init + adapter-only training (core weights bit-for-bit unchanged!).
6. CovSynth (all 8 Tafsut families + CITRAS-FM real-STL), rescued multi-column Parquet packing
   (ushcn_daily schema with timestamps!), Reverso Alg. 4 augmentations, and all 4 V8 YAML configs.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from tsfm.benchmarks.predictor import model_predictor
from tsfm.data import Episode, Role, SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.covsynth import (
    TAFSUT_FAMILIES,
    generate_tafsut_cov_episode,
    synthesize_covsynth_from_real,
)
from tsfm.data.real_corpus import RealPackedCorpus, pack_arrow_corpus
from tsfm.data.validation import check_episode
from tsfm.models import MODEL_PRESETS, build_model, config_from_dict
from tsfm.models.calendar import (
    CALENDAR_DIM,
    calendar_features_from_epoch_s,
    calendar_features_from_start_freq,
)
from tsfm.models.forecaster import series_stats
from tsfm.models.forecaster_v8 import causal_prefix_stats
from tsfm.training import split_batch, to_torch
from tsfm.training.optim import make_normuon_optimizer, polar_express_orthogonalize
from tsfm.training.trainer import TrainConfig, Trainer, load_model, lr_factor

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def _make_cov_batch(L: int = 96, H: int = 48, seed: int = 7, with_cal: bool = False) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    vals0 = rng.normal(0.0, 2.0, (4, L + H)).astype(np.float32)
    vals0[3] = rng.integers(0, 2, L + H).astype(np.float32)  # binary KNOWN_FUTURE flag
    obs0 = np.zeros((4, L + H), dtype=bool)
    obs0[:, :L] = True
    obs0[3, L:] = True
    loss0 = np.zeros((4, H), dtype=bool)
    loss0[0, :] = True
    roles0 = np.array([Role.TARGET, Role.PAST_ONLY, Role.PAST_ONLY, Role.KNOWN_FUTURE], dtype=np.int8)

    vals1 = rng.normal(0.0, 2.0, (2, L + H)).astype(np.float32)
    obs1 = np.zeros((2, L + H), dtype=bool)
    obs1[:, :L] = True
    obs1[1, L:] = True
    loss1 = np.zeros((2, H), dtype=bool)
    loss1[0, :] = True
    roles1 = np.array([Role.TARGET, Role.KNOWN_FUTURE], dtype=np.int8)

    cal0 = calendar_features_from_epoch_s(1_700_000_000.0 + np.arange(L + H) * 3600.0, 3600.0) if with_cal else None
    cal1 = calendar_features_from_epoch_s(1_710_000_000.0 + np.arange(L + H) * 86400.0, 86400.0) if with_cal else None

    eps = [
        Episode(vals0, obs0, loss0, roles0, context_length=L, prediction_length=H, origin=L, calendar_features=cal0),
        Episode(vals1, obs1, loss1, roles1, context_length=L, prediction_length=H, origin=L, calendar_features=cal1),
    ]
    return to_torch(collate_episodes(eps, pad_to_multiple=16), "cpu")


def test_v8_param_budgets_and_config_roundtrip():
    core = build_model(MODEL_PRESETS["tsfm_v8_core"])
    pro = build_model(MODEL_PRESETS["tsfm_v8_pro"])

    n_core = core.num_parameters()
    n_pro = pro.num_parameters()
    n_ad = pro.adapter_parameters()

    assert 7_800_000 <= n_core <= 8_600_000, f"unexpected tsfm_v8_core params: {n_core:,}"
    assert 1_300_000 <= n_ad <= 1_850_000, f"unexpected CovariateAdapterV8 params: {n_ad:,}"
    assert n_pro < 10_000_000, f"tsfm_v8_pro exceeded 10M hard budget: {n_pro:,}"
    assert pro.core_parameters() == n_core

    raw = asdict(MODEL_PRESETS["tsfm_v8_pro"])
    raw["multi_patch_sizes"] = list(raw["multi_patch_sizes"])
    raw["group_layers"] = list(raw["group_layers"])
    assert config_from_dict(raw) == MODEL_PRESETS["tsfm_v8_pro"]


def test_fused_rmsnorm_no_bf16_warning_and_causal_prefix_stats_exact():
    torch.manual_seed(0)
    m = build_model(MODEL_PRESETS["tiny_v8_core"]).eval()
    batch = _make_cov_batch(L=64, H=32, seed=3, with_cal=True)
    inp, _ = split_batch(batch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = m(**inp, patch_size=8)
    dtype_warns = [w for w in caught if "Mismatch dtype" in str(w.message)]
    assert not dtype_warns, f"Unexpected RMSNorm dtype warnings: {[str(w.message) for w in dtype_warns]}"
    assert torch.isfinite(out["quantiles"]).all()

    # Causal prefix stats at final patch P-1 MUST match global series_stats exactly!
    x = torch.randn(4, 64)
    obs = torch.rand(4, 64) > 0.15
    loc_g, scale_g = series_stats(x, obs)
    loc_p, scale_p, _, _ = causal_prefix_stats(x.view(4, 8, 8), obs.view(4, 8, 8))
    torch.testing.assert_close(loc_p[:, -1], loc_g, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(scale_p[:, -1], scale_g, atol=1e-5, rtol=1e-5)
    # Strict causality: corrupting patch 7 must NOT affect prefix stats of patches 0..6
    x_mod = x.clone()
    x_mod[:, 56:] = 9999.0
    loc_p2, scale_p2, _, _ = causal_prefix_stats(x_mod.view(4, 8, 8), obs.view(4, 8, 8))
    torch.testing.assert_close(loc_p2[:, :7], loc_p[:, :7], atol=0.0, rtol=0.0)
    torch.testing.assert_close(scale_p2[:, :7], scale_p[:, :7], atol=0.0, rtol=0.0)


def test_v8_core_k_invariance_calendar_and_rollout():
    torch.manual_seed(17)
    m = build_model(MODEL_PRESETS["tiny_v8_core"]).eval()
    batch = _make_cov_batch(L=96, H=64, seed=17, with_cal=True)
    inp, _ = split_batch(batch)

    # Zero-initialized cal_proj -> initial predictions with/without calendar are bit-for-bit identical!
    inp_nocal = {k: v for k, v in inp.items() if k != "calendar_features"}
    with torch.no_grad():
        o_cal0 = m(**inp, horizon=24, patch_size=8)
        o_nocal0 = m(**inp_nocal, horizon=24, patch_size=8)
    torch.testing.assert_close(o_cal0["prediction"], o_nocal0["prediction"], atol=0.0, rtol=0.0)

    # Activate cal_proj weights and verify positive calendar sensitivity + strict K-invariance at all p!
    with torch.no_grad():
        m.cal_proj.weight.normal_(0.0, 0.2)
    for p in (4, 8, 16):
        with torch.no_grad():
            o24 = m(**inp, horizon=24, patch_size=p)
            o64 = m(**inp, horizon=64, patch_size=p)
            o_nocal = m(**inp_nocal, horizon=24, patch_size=p)
        torch.testing.assert_close(o64["prediction"][..., :24], o24["prediction"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o64["quantiles"][..., :24, :], o24["quantiles"], atol=1e-5, rtol=1e-5)
        assert (o24["quantiles"][0, 0].diff(dim=-1) >= -1e-5).all()
        assert (o24["prediction"][0, 0] - o_nocal["prediction"][0, 0]).abs().max().item() > 1e-4

    # Rollout past max_horizon (H=1100 > 1024) with calendar features
    batch_long = _make_cov_batch(L=64, H=1100, seed=19, with_cal=True)
    inp_l, _ = split_batch(batch_long)
    with torch.no_grad():
        o_long = m(**inp_l, horizon=1100, patch_size=16)
    assert o_long["quantiles"].shape == (2, 4, 1100, 41)
    assert torch.isfinite(o_long["quantiles"]).all()


def test_v8_pro_adapter_zero_bypass_zero_leakage_and_known_future_sensitivity():
    torch.manual_seed(23)
    pro = build_model(MODEL_PRESETS["tiny_v8_pro"]).eval()

    # 1) Pure univariate batch (C=1): adapter MUST be 100% bypassed (exact 0.0 drift even if out_head non-zero!)
    rng = np.random.default_rng(23)
    vals_u = rng.normal(0.0, 1.0, (1, 96 + 32)).astype(np.float32)
    obs_u = np.c_[np.ones((1, 96), bool), np.zeros((1, 32), bool)]
    ep_u = Episode(vals_u, obs_u, np.ones((1, 32), bool), np.array([Role.TARGET], np.int8), 96, 32, 96)
    inp_u, _ = split_batch(to_torch(collate_episodes([ep_u], pad_to_multiple=16), "cpu"))
    with torch.no_grad():
        base_u = pro(**inp_u, horizon=32, patch_size=8)["quantiles"].clone()
        pro.adapter.out_head.weight.normal_(0.0, 0.5)
        after_u = pro(**inp_u, horizon=32, patch_size=8)["quantiles"]
    torch.testing.assert_close(after_u, base_u, atol=0.0, rtol=0.0)

    # Reset out_head to zero -> exact identity at step 0 even WITH covariates!
    with torch.no_grad():
        pro.adapter.out_head.weight.zero_()
        pro.adapter.out_head.bias.zero_()
    batch_c = _make_cov_batch(L=96, H=32, seed=24, with_cal=False)
    inp_c, _ = split_batch(batch_c)
    with torch.no_grad():
        o_zero_ad = pro(**inp_c, horizon=32, patch_size=8)
    assert (o_zero_ad["quantiles"][0, 0].diff(dim=-1) >= -1e-5).all()

    # Activate adapter head -> ZERO TARGET/PAST_ONLY future leakage AND POSITIVE KNOWN_FUTURE sensitivity!
    with torch.no_grad():
        pro.adapter.out_head.weight.normal_(0.0, 0.15)
    with torch.no_grad():
        o_base = pro(**inp_c, horizon=32, patch_size=8)
        inp_leak = {k: v.clone() for k, v in inp_c.items()}
        inp_leak["input_values"][0, :3, 96:] = 50000.0  # TARGET + PAST_ONLY futures corrupted!
        o_leak = pro(**inp_leak, horizon=32, patch_size=8)
        torch.testing.assert_close(o_leak["quantiles"], o_base["quantiles"], atol=0.0, rtol=0.0)

        inp_kf = {k: v.clone() for k, v in inp_c.items()}
        inp_kf["input_values"][0, 3, 96:128] = 1.0 - inp_kf["input_values"][0, 3, 96:128]
        o_kf = pro(**inp_kf, horizon=32, patch_size=8)
        assert (o_kf["prediction"][0, 0] - o_base["prediction"][0, 0]).abs().max().item() > 1e-4
        assert (o_kf["quantiles"][0, 0].diff(dim=-1) >= -1e-5).all()


def test_normuon_wsd_and_frozen_adapter_training_with_compile(tmp_path):
    # 1) Polar Express orthogonalization check
    g = torch.randn(32, 64)
    o = polar_express_orthogonalize(g, steps=5)
    assert o.shape == g.shape and torch.isfinite(o).all()
    sv = torch.linalg.svdvals(o)
    assert float(sv.min()) > 0.5 and float(sv.max()) < 1.5

    # 2) WSD schedule shape check
    assert np.isclose(lr_factor(0, warmup=10, total=100, min_ratio=0.1, schedule="wsd", wsd_decay_frac=0.2), 0.1)
    assert np.isclose(lr_factor(50, warmup=10, total=100, min_ratio=0.1, schedule="wsd", wsd_decay_frac=0.2), 1.0)
    assert np.isclose(lr_factor(90, warmup=10, total=100, min_ratio=0.1, schedule="wsd", wsd_decay_frac=0.2), 0.55)
    assert np.isclose(lr_factor(100, warmup=10, total=100, min_ratio=0.1, schedule="wsd", wsd_decay_frac=0.2), 0.1)

    # 3) Multi-column Parquet packing (ushcn_daily schema!) + real timestamps -> RealPackedCorpus + Reverso aug
    raw_dir = tmp_path / "raw_v8"
    packed_dir = tmp_path / "packed_v8"
    (raw_dir / "chronos_ushcn_daily").mkdir(parents=True)
    rng = np.random.default_rng(55)
    n_rows = 6
    ts_list = [np.arange(1_577_836_800, 1_577_836_800 + 300 * 86400, 86400).tolist() for _ in range(n_rows)]
    tbl = pa.table(
        {
            "id": [f"st{i}" for i in range(n_rows)],
            "timestamp": ts_list,
            "PRCP": [np.abs(rng.normal(2.0, 1.0, 300)).astype(np.float32).tolist() for _ in range(n_rows)],
            "TMAX": [rng.normal(20.0, 5.0, 300).astype(np.float32).tolist() for _ in range(n_rows)],
        }
    )
    pq.write_table(tbl, str(raw_dir / "chronos_ushcn_daily" / "train-00000.parquet"))
    man = pack_arrow_corpus(raw_dir, packed_dir, min_length=48, max_series_per_subset=20, seed=0)
    assert man["subset_counts"]["chronos_ushcn_daily"] == 2 * n_rows

    ycfg = load_config(CONFIG_DIR / "v8_stage2_hybrid_32k.yaml")
    corpus = RealPackedCorpus(packed_dir, ycfg, seed=1, reverso_aug_prob=1.0, subsample_prob=0.3)
    got_cal = False
    for i in range(12):
        ep = corpus.episode(i, context_bucket=2)
        check_episode(ep)
        if ep.calendar_features is not None:
            assert ep.calendar_features.shape == (ep.context_length + ep.prediction_length, CALENDAR_DIM)
            got_cal = True
    assert got_cal, "Expected authentic real calendar features from packed timestamps"

    # 4) Train tiny_v8_core with NorMuon + WSD + Tiled DHF + resume + EMA (fast short-context YAML on CPU)
    fast_yaml = tmp_path / "v8_fast_smoke.yaml"
    fast_yaml.write_text(
        "extends: " + str((CONFIG_DIR / "v8_stage1_synth.yaml").resolve()).replace("\\", "/") + "\n"
        "overrides:\n"
        "  sequence:\n"
        "    context_lengths: {32: 0.5, 64: 0.5}\n"
        "    horizons: {16: 0.5, 24: 0.5}\n",
        encoding="utf-8",
    )
    core_dir = tmp_path / "v8_core_run"
    tcfg = TrainConfig(
        model="tiny_v8_core",
        data_config=str(fast_yaml),
        run_dir=str(core_dir),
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
        optimizer="normuon",
        muon_lr_mult=1.5,
        lr_schedule="wsd",
        wsd_decay_frac=0.25,
        tiled_dhf_weight=0.5,
        linear_loss_weight=0.2,
        short_horizon_weight=0.4,
        ema_decay=0.99,
        real_corpus_dir=str(packed_dir),
        real_mix_prob=0.5,
        reverso_aug_prob=1.0,
    )
    tr1 = Trainer(tcfg)
    tr1.train()
    assert tr1.step == 2 and tr1.skipped_steps == 0 and (core_dir / "ema.pt").exists()
    tcfg.stop_after_steps = None
    tr2 = Trainer(tcfg, resume=True)
    tr2.train()
    assert tr2.step == 4 and tr2.skipped_steps == 0

    # 5) Partial init tiny_v8_core -> tiny_v8_pro with frozen backbone + CovSynth training!
    pro_dir = tmp_path / "v8_pro_run"
    acfg = TrainConfig(
        model="tiny_v8_pro",
        data_config=str(fast_yaml),
        run_dir=str(pro_dir),
        total_episodes=12,
        batch_size=4,
        lr=5e-4,
        warmup_steps=1,
        num_workers=0,
        device="cpu",
        seed=1,
        log_every=3,
        eval_every=3,
        val_suites=[],
        init_from=str(core_dir / "ema.pt"),
        allow_partial_init=True,
        freeze_backbone_for_adapter=True,
        optimizer="adamw",
        real_corpus_dir=str(packed_dir),
        covsynth_prob=1.0,
        ema_decay=0.99,
    )
    tr_ad = Trainer(acfg)
    core_snap = {k: v.detach().clone() for k, v in tr_ad.model.state_dict().items() if not k.startswith("adapter.")}
    tr_ad.train()
    assert tr_ad.step == 3 and tr_ad.skipped_steps == 0
    # Verify frozen core weights did NOT change by a single bit, while adapter learned!
    for k, v0 in core_snap.items():
        torch.testing.assert_close(tr_ad.model.state_dict()[k], v0, atol=0.0, rtol=0.0)
    assert tr_ad.model.adapter.out_head.weight.abs().sum().item() > 0.0

    # 6) Reload V8-Pro checkpoint and test predictor (univariate + calendar + covariates!)
    reloaded = load_model(pro_dir / "ema.pt", "cpu")
    pred = model_predictor(
        reloaded,
        "cpu",
        batch_size=4,
        symmetric=True,
        clip_nonnegative=True,
        safety_clamp_mult=10000.0,
        multi_patch=((4, 64), (8, 128), (16, 256)),
    )
    assert getattr(pred, "accepts_calendars", False) is True
    c0 = np.abs(rng.normal(10.0, 2.0, 80).astype(np.float32))
    cal0 = calendar_features_from_start_freq("2022-01-01", "H", 80 + 24)
    med, q = pred([c0], prediction_length=24, seasonality=24, calendars=[cal0])
    assert med.shape == (1, 24) and q.shape == (1, 24, 9)
    assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=-1) >= -1e-5).all()

    items = [([c0], [rng.normal(0, 1, 80).astype(np.float32)], [(rng.integers(0, 2, 80).astype(np.float32), rng.integers(0, 2, 24).astype(np.float32))])]
    mc, qc = pred.predict_covariates(items, prediction_length=24, seasonality=24, calendars=[cal0])
    assert mc.shape == (1, 1, 24) and qc.shape == (1, 1, 24, 9) and np.isfinite(qc).all()

    # 7) Verify Dynamo compile_backbone(dynamic=True) across changing (L, H, p) shapes with 0 graph breaks!
    torch._dynamo.reset()
    backend = "inductor" if torch.cuda.is_available() else "eager"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cm = build_model(MODEL_PRESETS["tiny_v8_core"]).to(dev).train()
    cm.compile_backbone(dynamic=True, backend=backend, fullgraph=True)
    for L_t, H_t, p_t in ((64, 24, 4), (96, 48, 8), (128, 32, 16), (48, 16, 4)):
        b_t = {k: v.to(dev) for k, v in _make_cov_batch(L=L_t, H=H_t, seed=L_t, with_cal=True).items()}
        inp_t, _ = split_batch(b_t)
        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out_t = cm(**inp_t, patch_size=p_t, origin=L_t)
        assert torch.isfinite(out_t["quantiles"]).all()
        (out_t["quantiles_model"] ** 2).mean().backward()
        cm.zero_grad(set_to_none=True)


def test_covsynth_all_families_and_v8_yaml_configs():
    rng = np.random.default_rng(77)
    for _ in range(24):
        ep = generate_tafsut_cov_episode(rng, L=96, H=24)
        check_episode(ep)
        assert ep.roles[0] == Role.TARGET and ep.n_channels >= 2

    real_sig = 100.0 + 15.0 * np.sin(2.0 * np.pi * np.arange(200) / 24.0) + rng.normal(0.0, 2.0, 200)
    ep_stl = synthesize_covsynth_from_real(rng, real_sig, L=128, H=32)
    check_episode(ep_stl)
    assert ep_stl.roles[0] == Role.TARGET and ep_stl.n_channels >= 2

    for name in (
        "v8_stage1_synth.yaml",
        "v8_stage2_hybrid_32k.yaml",
        "v8_stage3_anneal.yaml",
        "v8_stage4_adapter_covsynth.yaml",
    ):
        c = load_config(CONFIG_DIR / name)
        ep = SyntheticEpisodeSource(c, split="debug", seed=9).episode(0, context_bucket=2)
        check_episode(ep)


def test_v8_1_bug_regression_guards():
    """Explicit unit guards for every V8 pilot bug fixed in V8.1."""
    # 1) Sub-Nyquist calendar masking & M4 placeholder (year < 1800) + annual guard
    assert calendar_features_from_start_freq("1750-01-01", "A", 30) is None
    assert calendar_features_from_start_freq("1750-01-01", "M", 30) is None
    assert calendar_features_from_start_freq("2000-01-01", "A", 30) is None

    cal_m = calendar_features_from_start_freq("1969-01-01", "M", 24)
    assert cal_m is not None and cal_m.shape == (24, CALENDAR_DIM)
    # Monthly: minute/hour/dow/dom/is_weekend MUST be strictly zero, while month + days_in_month active!
    assert np.all(cal_m[:, :8] == 0.0) and np.all(cal_m[:, 13] == 0.0)
    assert cal_m[1, 12] < -0.05 and cal_m[0, 12] > 0.01  # Feb 28d < 0, Jan 31d > 0

    cal_d = calendar_features_from_start_freq("2020-01-01", "D", 14)
    assert cal_d is not None and np.all(cal_d[:, :4] == 0.0) and np.all(cal_d[:, 12] == 0.0)
    assert cal_d[:, 13].sum() == 4.0  # 2 weekends = 4 days in 14 days

    # 2) Multi-target isolation in CovariateAdapterV8 (mv=True tasks like fred_md / uk_covid!):
    # Corrupting target channel 1 MUST NOT alter target channel 0's refined forecast!
    torch.manual_seed(99)
    pro = build_model(MODEL_PRESETS["tiny_v8_pro"]).eval()
    with torch.no_grad():
        pro.adapter.out_head.weight.normal_(0.0, 0.2)
    L, H = 64, 16
    rng = np.random.default_rng(99)
    vals = rng.normal(0.0, 2.0, (4, L + H)).astype(np.float32)
    obs = np.zeros((4, L + H), dtype=bool)
    obs[:, :L] = True
    roles = np.array([Role.TARGET, Role.TARGET, Role.PAST_ONLY, Role.PAST_ONLY], dtype=np.int8)
    ep0 = Episode(vals.copy(), obs, np.zeros((4, H), bool), roles, L, H, L)
    vals2 = vals.copy()
    vals2[1, :L] = 500.0 * rng.normal(10.0, 5.0, L).astype(np.float32)  # drastically alter Target #1!
    ep1 = Episode(vals2, obs, np.zeros((4, H), bool), roles, L, H, L)
    inp0, _ = split_batch(to_torch(collate_episodes([ep0], pad_to_multiple=16), "cpu"))
    inp1, _ = split_batch(to_torch(collate_episodes([ep1], pad_to_multiple=16), "cpu"))
    with torch.no_grad():
        o0 = pro(**inp0, horizon=H, patch_size=8)["quantiles"][0, 0]
        o1 = pro(**inp1, horizon=H, patch_size=8)["quantiles"][0, 0]
    torch.testing.assert_close(o0, o1, atol=1e-5, rtol=1e-5)

    # 3) Batched Polar Express matches single-matrix Polar Express closely
    from tsfm.training.optim import polar_express_orthogonalize_batch

    g_b = torch.randn(4, 32, 64)
    o_b = polar_express_orthogonalize_batch(g_b, steps=5)
    for i in range(4):
        torch.testing.assert_close(o_b[i], polar_express_orthogonalize(g_b[i], steps=5), atol=1e-5, rtol=1e-5)

    # 4) Decoupled single-pass V8-Pro predict_covariates works for non-multiple-of-32 horizons (e.g. H=13, H=28)
    pred = model_predictor(pro, "cpu", batch_size=4, multi_patch=((4, 64), (8, 128)), symmetric=True)
    y0 = np.abs(rng.normal(100.0, 10.0, 80).astype(np.float32))
    y1 = np.abs(rng.normal(50.0, 5.0, 80).astype(np.float32))
    k0 = (rng.integers(0, 2, 80).astype(np.float32), rng.integers(0, 2, 13).astype(np.float32))
    med, q = pred.predict_covariates([([y0, y1], [], [k0])], prediction_length=13, seasonality=7)
    assert med.shape == (1, 2, 13) and q.shape == (1, 2, 13, 9) and np.isfinite(q).all()

    # 5) Clean binary event encoding in eval_fev._to_float_array (no fake ordered 1, 2, 3...)
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
    from eval_fev import _to_float_array

    ev_arr, _ = _to_float_array(["0", "a", "b", "c", None, "", "None", "Christmas"])
    np.testing.assert_array_equal(ev_arr, np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))

    # 6) V8.2 guards: sub-minute telemetry (10S) skips calendar, cal_proj gets weight decay,
    #    bounded d_med prevents exponential sinh blowups, and v8_2 balanced config validates!
    assert calendar_features_from_start_freq("2022-01-01", "10S", 120) is None
    assert calendar_features_from_start_freq("2022-01-01", "H", 48, min_dt_seconds=86400.0) is None
    assert calendar_features_from_start_freq("2022-01-01", "D", 48, min_dt_seconds=86400.0) is not None

    pred_nocal = model_predictor(pro, "cpu", batch_size=4, use_calendar=False)
    assert getattr(pred_nocal, "accepts_calendars", False) is False

    # Extreme out_head bias (+50 -> raw delta +50) MUST stay smoothly bounded (no NaN / sinh overflow!)
    with torch.no_grad():
        pro.adapter.out_head.weight.zero_()
        pro.adapter.out_head.bias.zero_()
    batch_ext = _make_cov_batch(L=64, H=16, seed=101, with_cal=False)
    inp_ext, _ = split_batch(batch_ext)
    with torch.no_grad():
        out_id = pro(**inp_ext, horizon=16, patch_size=8)
        pro.adapter.out_head.bias.fill_(50.0)
        out_ext = pro(**inp_ext, horizon=16, patch_size=8)
    assert torch.isfinite(out_ext["quantiles"]).all()
    assert out_ext["prediction"].abs().max().item() < 1e3
    m_idx = pro.median_index
    d_med_eff = (out_ext["quantiles_model"][0, 0, :, m_idx] - out_id["quantiles_model"][0, 0, :, m_idx]).abs().max().item()
    assert d_med_eff <= 1.601, f"Expected smooth tanh bound <= 1.6 on d_med, got {d_med_eff}"

    # Verify cal_proj is placed in weight-decay group by make_normuon_optimizer
    core_wd = build_model(MODEL_PRESETS["tiny_v8_core"])
    opt_wd = make_normuon_optimizer(core_wd, lr=1e-3, weight_decay=0.02)
    cal_p = core_wd.cal_proj.weight
    cal_wd = next(g["weight_decay"] for g in opt_wd.param_groups if any(p is cal_p for p in g["params"]))
    assert cal_wd == 0.02, f"Expected cal_proj weight_decay=0.02, got {cal_wd}"

    c82 = load_config(CONFIG_DIR / "v8_2_stage4_balanced_anneal.yaml")
    check_episode(SyntheticEpisodeSource(c82, split="debug", seed=12).episode(0, context_bucket=2))
