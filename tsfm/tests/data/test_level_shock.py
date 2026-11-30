"""Level-shock prior of the regime_sde generator (campaign experiment 04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource
from tsfm.data.generators import RegimeSDEGenerator
from tsfm.data.holdouts import suite_configs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SHOCK = {"fraction": 1.0}


def test_disabled_by_default_and_same_stream_when_off():
    a = RegimeSDEGenerator().sample(np.random.default_rng(3), 1500, 512)
    b = RegimeSDEGenerator(level_shock={"fraction": 0.0}).sample(np.random.default_rng(3), 1500, 512)
    np.testing.assert_array_equal(a.values, b.values)
    assert "level_shock" not in a.metadata["latent_parameters"]


@pytest.mark.parametrize("kind", ["regime_ou", "regime_drift", "stochastic_vol", "jump_diffusion", "regime_gbm"])
def test_shock_is_added_on_top_of_the_unchanged_base_path(kind):
    for s in range(20):
        base = RegimeSDEGenerator(kinds={kind: 1.0}).sample(np.random.default_rng(s), 1500, 512)
        shock = RegimeSDEGenerator(kinds={kind: 1.0}, level_shock=SHOCK).sample(np.random.default_rng(s), 1500, 512)
        info = shock.metadata["latent_parameters"]["level_shock"]
        t0 = info["t0"]
        assert 512 - 256 <= t0 < 512 and info["age_at_context_end"] == 512 - t0
        np.testing.assert_array_equal(shock.values[:t0], base.values[:t0])
        y, y0 = shock.values[:, 0], base.values[:, 0]
        s_path = np.log(y / y0) if info["multiplicative"] else y - y0
        atol = 1e-9 if info["multiplicative"] else 1e-10 * max(1.0, float(np.abs(y0).max()))
        assert abs(s_path[t0] - info["shock"]) <= 1e-6 * abs(info["shock"]) + atol
        if info["persist"]:
            np.testing.assert_allclose(s_path[t0:], info["shock"], rtol=1e-6, atol=atol)
        else:
            h = info["half_life"]
            np.testing.assert_allclose(s_path[t0 + int(h)], info["shock"] * 2 ** (-int(h) / h), rtol=1e-5, atol=atol)
        assert np.all(np.isfinite(shock.values))
        if info["multiplicative"]:
            assert shock.values.min() >= 0


def test_training_bands_are_excluded_and_validation_bands_only():
    train = RegimeSDEGenerator(level_shock={**SHOCK, "half_life_band": [16, 32], "amplitude_band": [8, 12]})
    val = RegimeSDEGenerator(level_shock={**SHOCK, "half_life_band": [16, 32], "amplitude_band": [8, 12],
                                          "band_mode": "only"})
    persist = []
    for s in range(300):
        i = train.sample(np.random.default_rng(s), 800, 512).metadata["latent_parameters"]["level_shock"]
        assert not 16 <= i["half_life"] <= 32 and not 8 <= i["amplitude"] <= 12
        assert 2 <= i["half_life"] <= 512 and 3 <= i["amplitude"] <= 30
        j = val.sample(np.random.default_rng(s), 800, 512).metadata["latent_parameters"]["level_shock"]
        assert 16 <= j["half_life"] <= 32 and 8 <= j["amplitude"] <= 12
        persist.append(j["persist"])
    assert 0.4 < np.mean(persist) < 0.6


def test_short_history_keeps_the_shock_inside_the_context():
    gen = RegimeSDEGenerator(level_shock=SHOCK)
    for s in range(50):
        i = gen.sample(np.random.default_rng(s), 100, 32).metadata["latent_parameters"]["level_shock"]
        assert 16 <= i["t0"] < 32


def test_config_shocks_only_the_configured_fraction_of_regime_sde_and_no_composite():
    cfg = load_config(CONFIGS / "train_v6_shock.yaml")
    ctrl = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml"), split="train")
    src = SyntheticEpisodeSource(cfg, split="train")
    assert src.mix == ctrl.mix and src.seed == ctrl.seed
    assert "level_shock" not in src.generators["composite"].components["regime_sde"].params
    n_sde = n_shock = 0
    for i in range(1500):
        ep, ep0 = src.episode(i), ctrl.episode(i)
        assert ep.meta["family"] == ep0.meta["family"] and ep.origin == ep0.origin
        shocked = "level_shock" in ep.meta["latent_parameters"]
        if ep.meta["family"] == "regime_sde":
            n_sde += 1
            n_shock += shocked
        else:
            assert not shocked
        if not shocked:  # untouched records: the same episode as the control stream
            np.testing.assert_array_equal(ep.values, ep0.values)
            np.testing.assert_array_equal(ep.observed_mask, ep0.observed_mask)
    assert n_sde > 150 and 0.12 < n_shock / n_sde < 0.28


def test_validation_suite_every_record_is_shocked_before_the_origin():
    spec, suites = suite_configs(CONFIGS / "holdout_shock.yaml")
    src = SyntheticEpisodeSource(suites["val3_level_shock"]["config"], split=suites["val3_level_shock"]["split"])
    for i in range(60):
        ep = src.episode(i)
        info = ep.meta["latent_parameters"]["level_shock"]
        assert info["t0"] < ep.origin and 16 <= info["half_life"] <= 32
