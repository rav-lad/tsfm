"""Tests for Option A (100% synthetic tsfm_v4 with diff_channel and upgraded priors)
and Option B (packed real Arrow corpus + deterministic hybrid synthetic/real training)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from tsfm.data import Episode, Role, SyntheticEpisodeSource, collate_episodes, load_config
from tsfm.data.real_corpus import RealPackedCorpus, corpus_family, pack_arrow_corpus
from tsfm.data.validation import check_episode
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.training import split_batch, to_torch
from tsfm.training.loader import SyntheticBatchDataset
from tsfm.training.trainer import TrainConfig, Trainer, load_model

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def _write_fake_arrow_corpus(root: Path) -> None:
    """Create a realistic miniature GiftEvalPretrain tree (1D univariate + 2D multivariate + NaNs)."""
    rng = np.random.default_rng(7)
    # Subset 1: univariate short & long series with occasional NaNs
    sub1 = root / "mini_energy"
    sub1.mkdir(parents=True, exist_ok=True)
    targets_1 = []
    for i in range(12):
        L = 120 if i < 4 else 1200
        t = np.arange(L, dtype=np.float32)
        y = (10.0 + 3.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.2, L)).astype(np.float32)
        if i % 3 == 0:
            y[10:15] = np.nan
        targets_1.append(y.tolist())
    tbl1 = pa.table({"item_id": [f"e{i}" for i in range(12)], "target": targets_1})
    with pa.OSFile(str(sub1 / "data-00000-of-00001.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl1.schema) as writer:
            writer.write_table(tbl1)

    # Subset 2: multivariate nested list [D, T]
    sub2 = root / "mini_weather"
    sub2.mkdir(parents=True, exist_ok=True)
    targets_2 = []
    for i in range(5):
        arr = (5.0 + rng.normal(0, 1.5, size=(4, 600))).astype(np.float32)
        targets_2.append(arr.tolist())
    tbl2 = pa.table({"item_id": [f"w{i}" for i in range(5)], "target": targets_2})
    with pa.OSFile(str(sub2 / "data-00000-of-00001.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl2.schema) as writer:
            writer.write_table(tbl2)


def test_tsfm_v4_preset_diff_channel_k_invariance_and_no_leakage():
    m = build_model(MODEL_PRESETS["tsfm_v4"])
    n_params = m.num_parameters()
    assert 15_000_000 < n_params < 16_500_000, f"unexpected tsfm_v4 param count: {n_params}"
    assert m.cfg.diff_channel is True and m.cfg.dual_scale is True and m.cfg.patch_size == 8

    torch.manual_seed(0)
    tiny = build_model(MODEL_PRESETS["tiny_v4"]).eval()
    cfg = load_config(CONFIG_DIR / "v4_finetune.yaml")
    src = SyntheticEpisodeSource(cfg, split="debug", seed=11)
    eps = [src.episode(i) for i in range(6)]
    batch = to_torch(collate_episodes(eps, pad_to_multiple=8), "cpu")
    inputs, _ = split_batch(batch)

    with torch.no_grad():
        out_short = tiny(**inputs, horizon=24)
        out_long = tiny(**inputs, horizon=128)
    assert torch.isfinite(out_short["prediction"]).all()
    assert torch.isfinite(out_short["quantiles"]).all()
    # Strict K-invariance
    torch.testing.assert_close(out_long["prediction"][..., :24], out_short["prediction"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_long["quantiles"][..., :24, :], out_short["quantiles"], atol=1e-5, rtol=1e-5)

    # Zero future leakage
    inputs_pert = {k: v.clone() for k, v in inputs.items()}
    origin = int(inputs["padding_mask"][0, 0].to(torch.int8).argmax() + inputs["lengths"][0, 0])
    inputs_pert["input_values"][..., origin:] = 99999.0
    with torch.no_grad():
        out_pert = tiny(**inputs_pert, horizon=24)
    torch.testing.assert_close(out_pert["prediction"], out_short["prediction"], atol=0.0, rtol=0.0)


def test_v4_configs_short_context_bucket_and_upgraded_priors():
    for name in (
        "v4_pretrain.yaml",
        "v4_long_context.yaml",
        "v4_finetune.yaml",
        "v3_hybrid.yaml",
        "v4_synth_long.yaml",
        "v4_hybrid_balanced.yaml",
    ):
        cfg = load_config(CONFIG_DIR / name)
        src = SyntheticEpisodeSource(cfg, split="debug", seed=17)
        lens = []
        for i in range(40):
            ep = src.episode(i)
            check_episode(ep)
            lens.append(ep.context_length)
        if name != "v4_pretrain.yaml":
            assert "32-128" in cfg["sequence"]["context_lengths"]
            assert any(L <= 128 for L in lens), f"{name}: short contexts <= 128 missing"


def test_corpus_family_collapses_yearly_climate_grids(tmp_path):
    assert corpus_family("cmip6_1855") == "cmip6"
    assert corpus_family("cmip6_2010") == "cmip6"
    assert corpus_family("era5_1989") == "era5"
    assert corpus_family("largest_2021") == "largest"
    assert corpus_family("PEMS07") == "PEMS07"
    assert corpus_family("lcl") == "lcl"

    # Verify 10 yearly cmip6 folders + 1 energy folder collapse into 2 balanced families!
    arrow_dir = tmp_path / "arrows_clim"
    rng = np.random.default_rng(0)
    for yr in range(1990, 2000):
        d = arrow_dir / f"cmip6_{yr}"
        d.mkdir(parents=True, exist_ok=True)
        tbl = pa.table({"target": [rng.normal(0, 1, 200).astype(np.float32).tolist() for _ in range(10)]})
        with pa.OSFile(str(d / "data-00000.arrow"), "wb") as sink:
            with pa.ipc.new_stream(sink, tbl.schema) as w:
                w.write_table(tbl)
    d_en = arrow_dir / "lcl"
    d_en.mkdir(parents=True, exist_ok=True)
    tbl_e = pa.table({"target": [rng.normal(0, 1, 200).astype(np.float32).tolist() for _ in range(10)]})
    with pa.OSFile(str(d_en / "data-00000.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, tbl_e.schema) as w:
            w.write_table(tbl_e)

    packed = tmp_path / "packed_clim"
    man = pack_arrow_corpus(arrow_dir, packed, min_length=48)
    assert man["n_subsets"] == 2
    assert set(man["subset_counts"]) == {"cmip6", "lcl"}
    corpus = RealPackedCorpus(packed, load_config(CONFIG_DIR / "v4_hybrid_balanced.yaml"), seed=0)
    p_map = dict(zip(corpus.subset_names, corpus._subset_p.tolist()))
    # 100 vs 10 series with power 0.25 -> 100^0.25 / (100^0.25 + 10^0.25) = 0.640 (not 91%!)
    assert 0.55 < p_map["cmip6"] < 0.70 and 0.30 < p_map["lcl"] < 0.45


def test_pack_arrow_corpus_and_real_packed_corpus(tmp_path):
    arrow_dir = tmp_path / "arrows"
    packed_dir = tmp_path / "packed"
    _write_fake_arrow_corpus(arrow_dir)

    manifest = pack_arrow_corpus(arrow_dir, packed_dir, min_length=48, max_series_per_subset=100)
    assert manifest["n_subsets"] == 2
    assert manifest["n_series"] == 12 + 5 * 4  # 12 uni + 20 flattened mv variates
    assert (packed_dir / "values.bin").exists() and (packed_dir / "index.npz").exists()

    cfg = load_config(CONFIG_DIR / "v3_hybrid.yaml")
    corpus = RealPackedCorpus(packed_dir, cfg, seed=42, real_tsmixup_prob=0.5, subsample_prob=0.5)
    subsets_seen = set()
    mixups = 0
    for i in range(40):
        ep = corpus.episode(i)
        check_episode(ep)
        subsets_seen.add(ep.meta["subset"])
        mixups += int(ep.meta["real_tsmixup"])
    assert subsets_seen == {"mini_energy", "mini_weather"}
    assert mixups > 0

    # Deterministic replay for the same sample_id (even with temporal subsampling enabled)
    ep_a = corpus.episode(123)
    ep_b = corpus.episode(123)
    np.testing.assert_array_equal(ep_a.values, ep_b.values)
    np.testing.assert_array_equal(ep_a.observed_mask, ep_b.observed_mask)


def test_hybrid_dataset_and_trainer_resume_exact(tmp_path):
    arrow_dir = tmp_path / "arrows"
    packed_dir = tmp_path / "packed"
    _write_fake_arrow_corpus(arrow_dir)
    pack_arrow_corpus(arrow_dir, packed_dir)

    cfg_path = CONFIG_DIR / "v3_hybrid.yaml"
    ds = SyntheticBatchDataset(
        cfg_path, split="train", batch_size=8, start_batch=0, num_batches=2,
        pad_to_multiple=8, real_corpus_dir=packed_dir, real_mix_prob=0.5,
    )
    b0 = ds.batch(0)
    b0_again = ds.batch(0)
    np.testing.assert_array_equal(b0["input_values"], b0_again["input_values"])
    np.testing.assert_array_equal(b0["target_future"], b0_again["target_future"])

    # Full Trainer smoke test with hybrid mix + EMA + resume on tiny_v3_mv
    run_dir = tmp_path / "hybrid_run"
    tcfg = TrainConfig(
        model="tiny_v3_mv",
        data_config=str(cfg_path),
        run_dir=str(run_dir),
        total_episodes=16,
        batch_size=4,
        lr=2e-4,
        warmup_steps=1,
        num_workers=0,
        device="cpu",
        seed=0,
        log_every=2,
        eval_every=2,
        stop_after_steps=2,
        val_suites=[],
        ema_decay=0.99,
        real_corpus_dir=str(packed_dir),
        real_mix_prob=0.5,
        real_subsample_prob=0.3,
    )
    tr1 = Trainer(tcfg)
    tr1.train()
    assert tr1.step == 2 and (run_dir / "ema.pt").exists()

    tcfg.stop_after_steps = None
    tr2 = Trainer(tcfg, resume=True)
    tr2.train()
    assert tr2.step == 4
    m = load_model(run_dir / "ema.pt", "cpu")
    assert m.cfg.group_attention is True


def test_v4_stage3_short_horizon_loss_and_flash_fastpath(tmp_path):
    """Verify v4_hybrid_stage3 config (discrete buckets up to 16384), short_horizon_weight > 0,
    and bit-exactness of AsymmetricBlock FlashAttention fast path (key_mask=None vs all-True)."""
    cfg = load_config(CONFIG_DIR / "v4_hybrid_stage3.yaml")
    assert 16384 in cfg["sequence"]["context_lengths"]
    assert 8 in cfg["sequence"]["horizons"]

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ep = Episode(
        values=rng.normal(0, 1, (1, 128 + 96)).astype(np.float32),
        observed_mask=np.c_[np.ones((1, 128), bool), np.zeros((1, 96), bool)],
        loss_mask=np.ones((1, 96), bool),
        roles=np.array([Role.TARGET], np.int8),
        context_length=128,
        prediction_length=96,
        origin=128,
    )
    batch = to_torch(collate_episodes([ep], pad_to_multiple=8), "cpu")
    inputs, labels = split_batch(batch)

    t0 = Trainer(
        TrainConfig(
            model="tiny_v4",
            data_config=str(CONFIG_DIR / "v4_hybrid_stage3.yaml"),
            run_dir=str(tmp_path / "sh0"),
            total_episodes=4,
            batch_size=1,
            num_workers=0,
            device="cpu",
            val_suites=[],
            linear_loss_weight=0.15,
            short_horizon_weight=0.0,
        )
    )
    t1 = Trainer(
        TrainConfig(
            model="tiny_v4",
            data_config=str(CONFIG_DIR / "v4_hybrid_stage3.yaml"),
            run_dir=str(tmp_path / "sh1"),
            total_episodes=4,
            batch_size=1,
            num_workers=0,
            device="cpu",
            val_suites=[],
            linear_loss_weight=0.15,
            short_horizon_weight=0.35,
        )
    )
    t1.model.load_state_dict(t0.model.state_dict())
    t0.model.train()
    t1.model.train()
    out0 = t0.model(**inputs)
    out1 = t1.model(**inputs)
    l0 = t0.loss(out0, labels)
    l1 = t1.loss(out1, labels)
    assert torch.isfinite(l0) and torch.isfinite(l1)
    assert l1.item() > l0.item() * 1.15  # short-horizon boost adds [:48] + [:16] terms
    l1.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in t1.model.parameters())

    # Exact equivalence of AsymmetricBlock key_mask=None vs all-True key_mask
    blk = t0.model.blocks[0].eval()
    h = torch.randn(2, 16, blk.norm1.normalized_shape[0])
    z = torch.randn(2, 6, blk.norm1.normalized_shape[0])
    pos_h = torch.arange(16) - 15
    pos_z = torch.arange(1, 7)
    km = torch.ones(2, 16, dtype=torch.bool)
    zm = torch.cat([km[:, None, None, :].expand(2, 1, 6, 16), torch.tril(torch.ones(6, 6, dtype=torch.bool))[None, None].expand(2, 1, 6, 6)], dim=-1)
    with torch.no_grad():
        h_a, z_a = blk(h, z, pos_h, pos_z, None, zm)
        h_b, z_b = blk(h, z, pos_h, pos_z, km, zm)
    torch.testing.assert_close(h_a, h_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_a, z_b, atol=1e-5, rtol=1e-5)
