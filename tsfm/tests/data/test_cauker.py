"""CauKer generator and the mixtures of the training configs. Generic contract tests (shape, finite,
reproducible, diverse) already run on every REGISTRY family in test_generators.py."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tsfm.data.config import deep_merge, load_config
from tsfm.data.dataset import SyntheticEpisodeSource
from tsfm.data.generators import REGISTRY
from tsfm.data.generators.cauker import CauKerGenerator, kernel_bank, sample_spectral_fft
from tsfm.data.generators.composite import CompositeGenerator
from tsfm.data.generators.gaussian_process import Kernel, sample_exact, sample_rff
from tsfm.data.validation import check_record

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RECIPE = [CONFIGS / f"{n}.yaml" for n in ("pretrain", "long_context", "finetune")]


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
    base = {f: REGISTRY[f]() for f in ("trend_seasonal", "autoregressive", "cauker")}
    assert set(CompositeGenerator(components=base).components) == {"trend_seasonal", "autoregressive"}
    c = CompositeGenerator(components=base, component_mix={"trend_seasonal": 1, "cauker": 1})
    assert set(c.component_mix) == {"trend_seasonal", "cauker"}


def test_baseline_composite_unchanged_by_external_families():
    """The baseline part of a hybrid mix produces the same composites as in base_mix."""
    base = SyntheticEpisodeSource(load_config(CONFIGS / "base_mix.yaml"))
    uncapped = deep_merge(load_config(CONFIGS / "pretrain.yaml"), {"sequence": {"max_horizon_ratio": None}})
    hybrid = SyntheticEpisodeSource(uncapped)  # same length draws as base_mix
    assert base.generators["composite"].component_mix == hybrid.generators["composite"].component_mix
    for i in range(5):
        a = base.episode(i, family="composite")
        b = hybrid.episode(i, family="composite")
        assert np.array_equal(a.values, b.values)


@pytest.mark.parametrize("path", RECIPE, ids=lambda p: p.stem)
def test_recipe_configs_produce_valid_episodes(path):
    cfg = load_config(path)
    src = SyntheticEpisodeSource(cfg)
    assert not src.dropped_families
    assert sum(src.mix.values()) == pytest.approx(1.0)
    fams = Counter(src.episode(i).meta["family"] for i in range(120))
    for fam, w in src.mix.items():
        if w >= 0.3:
            assert fams[fam] > 0.5 * w * 120, (fam, fams)
