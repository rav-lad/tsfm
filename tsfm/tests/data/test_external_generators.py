"""Tafsut / CauKer generator backends (research 08). Generic contract tests (shape, finite,
reproducible, diverse) already run on every REGISTRY family in test_generators.py."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource
from tsfm.data.generators import REGISTRY
from tsfm.data.generators.cauker import CauKerGenerator, kernel_bank, sample_spectral_fft
from tsfm.data.generators.composite import CompositeGenerator
from tsfm.data.generators.gaussian_process import Kernel, sample_exact, sample_rff
from tsfm.data.generators.tafsut import TafsutGenerator, fill_nan
from tsfm.data.validation import check_record

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
GEN_CONFIGS = sorted(CONFIGS.glob("train_gen_*.yaml"))


# ------------------------------------------------------------------ Tafsut
def test_tafsut_preset_loads_24_components_with_report_weights():
    g = TafsutGenerator()
    assert len(g.names) == 24
    assert g.p.sum() == pytest.approx(1.0)
    canon = sum(p for n, p in zip(g.names, g.p) if "canonical" in n)
    assert canon == pytest.approx(0.05, abs=1e-6)  # five canonical laws, 5 % in total


def test_tafsut_include_exclude_and_weights():
    g = TafsutGenerator(include=["canonical"])
    assert len(g.names) == 5 and all("canonical" in n for n in g.names)
    g = TafsutGenerator(exclude=["canonical", "intermittent"])
    assert not any("canonical" in n or "intermittent" in n for n in g.names)
    name = "adapt__target__long_memory"
    g = TafsutGenerator(component_weights={n: 0.0 for n in TafsutGenerator().names if n != name})
    assert g.names == [name]
    rec = g.sample(np.random.default_rng(0), 300, 200)
    assert rec.metadata["kind"] == name
    assert rec.metadata["latent_parameters"]["C"] == 200
    with pytest.raises(ValueError):
        TafsutGenerator(include=["no_such_component"])


def test_tafsut_context_shorter_than_min_and_long_series():
    g = TafsutGenerator()
    for L, ctx in [(40, 32), (5000, 4096)]:
        rec = g.sample(np.random.default_rng(1), L, ctx)
        assert rec.values.shape == (L, 1)
        check_record(rec)


@pytest.mark.parametrize("ctx", [32, 64, 128])
def test_tafsut_short_contexts_never_crash(ctx):
    """train_v6 uses 32- and 64-point contexts; some Tafsut components (latent calendars) raise
    ValueError there and must fall back to another component instead of killing the worker."""
    g = TafsutGenerator()
    fallbacks = 0
    for s in range(150):
        rec = g.sample(np.random.default_rng(s), ctx + 48 + 10, ctx)
        check_record(rec)
        fallbacks += len(rec.metadata["latent_parameters"]["component_fallbacks"]) > 0
    assert fallbacks < 0.5 * 150


def test_fill_nan():
    y, f = fill_nan(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]))
    assert f == pytest.approx(0.6)
    assert np.allclose(y, [1, 1, 2, 3, 3])
    y, f = fill_nan(np.full(3, np.nan))
    assert f == 1.0 and np.all(y == 0)


# ------------------------------------------------------------------ CauKer
def test_constant_kernel_exact_and_rff():
    x = np.arange(400) / 1024
    terms = [[Kernel("constant", {"variance": 4.0})]]
    a = np.array([sample_exact(np.random.default_rng(s), terms, x)[0] for s in range(300)])
    b = np.array([sample_rff(np.random.default_rng(s), terms, x, 64) for s in range(300)])
    for s in (a, b):
        assert np.allclose(s.std(axis=1), 0, atol=1e-2)  # constant paths
        assert s[:, 0].std() == pytest.approx(2.0, rel=0.2)


@pytest.mark.parametrize("kernel", [Kernel("rbf", {"variance": 2.0, "lengthscale": 0.05}),
                                    Kernel("periodic", {"variance": 1.0, "period": 24 / 1024, "lengthscale": 1.0})])
def test_fft_spectral_sampler_matches_exact_covariance(kernel):
    x = np.arange(300) / 1024
    K = kernel.matrix(x)
    S = np.array([sample_spectral_fft(np.random.default_rng(s), [[kernel]], x, 384) for s in range(1500)])
    emp = S.T @ S / len(S)
    for lag in (0, 1, 5, 12, 30):
        assert np.diag(emp, lag).mean() == pytest.approx(np.diag(K, lag).mean(), abs=0.1 * K[0, 0])


def test_kernel_bank_matches_kernelsynth():
    bank = kernel_bank(1024)
    labels = [lab for lab, _ in bank]
    assert len(bank) == 21 + 3 + 3 + 3 + 2 + 1
    assert labels.count("periodic4") == 3  # KernelSynth lists period 4 three times (W, M, Q)
    dot10 = dict(bank)["dot10"]
    assert [[k.kind for k in t] for t in dot10] == [["linear"], ["constant"]]


def test_cauker_ablation_switches():
    rng = np.random.default_rng(0)
    g = CauKerGenerator(use_scm=False)
    assert all(g.sample(rng, 300, 256).metadata["latent_parameters"]["n_nodes"] == 1 for _ in range(10))
    g = CauKerGenerator(output="non_root", activations=["linear"])
    for _ in range(20):
        m = g.sample(rng, 300, 256).metadata
        assert m["kind"] == "scm:linear"
    g = CauKerGenerator(composition=False, use_mean=False, use_scm=False)
    m = g.sample(rng, 300, 256).metadata["latent_parameters"]["nodes"][0]
    assert "mean" not in m and "+" not in m["kernel"] and "*" not in m["kernel"]


def test_cauker_rff_path_and_lags():
    g = CauKerGenerator(max_lag=20, output="non_root")
    for s in range(10):
        rec = g.sample(np.random.default_rng(s), 3000, 2048)
        check_record(rec)
        nodes = rec.metadata["latent_parameters"]["nodes"]
        assert any(n["method"] == "rff" for n in nodes if n["role"] == "root")
        assert all(max(n["lags"]) <= 20 for n in nodes if n["role"] == "node")


def test_cauker_activation_mix():
    g = CauKerGenerator()
    kinds = Counter(g.sample(np.random.default_rng(s), 200, 128).metadata["kind"] for s in range(300))
    assert kinds["gp_root"] > 0
    assert sum(v for k, v in kinds.items() if k.startswith("scm:")) > 100
    assert {k.split(":")[1] for k in kinds if k.startswith("scm:")} == {"linear", "relu", "sigmoid", "sin", "mod", "leaky_relu"}


# ------------------------------------------------------------------ mixtures
def test_composite_ignores_external_families_unless_named():
    base = {f: REGISTRY[f]() for f in ("trend_seasonal", "autoregressive", "tafsut", "cauker")}
    assert set(CompositeGenerator(components=base).components) == {"trend_seasonal", "autoregressive"}
    c = CompositeGenerator(components=base, component_mix={"trend_seasonal": 1, "tafsut": 1})
    assert set(c.component_mix) == {"trend_seasonal", "tafsut"}


def test_baseline_composite_unchanged_by_external_families():
    """The baseline part of a hybrid mix produces the same composites as in train_v6."""
    v6 = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml"))
    e3 = SyntheticEpisodeSource(load_config(CONFIGS / "train_gen_e3_base_tafsut.yaml"))
    assert v6.generators["composite"].component_mix == e3.generators["composite"].component_mix
    for i in range(5):
        a = v6.episode(i, family="composite")
        b = e3.episode(i, family="composite")
        assert np.array_equal(a.values, b.values)


@pytest.mark.parametrize("path", GEN_CONFIGS, ids=lambda p: p.stem)
def test_gen_configs_produce_valid_episodes(path):
    cfg = load_config(path)
    src = SyntheticEpisodeSource(cfg)
    assert not src.dropped_families
    assert sum(src.mix.values()) == pytest.approx(1.0)
    fams = Counter(src.episode(i).meta["family"] for i in range(120))
    for fam, w in src.mix.items():
        if w >= 0.3:
            assert fams[fam] > 0.5 * w * 120, (fam, fams)
