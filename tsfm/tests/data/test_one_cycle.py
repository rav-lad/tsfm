"""One-cycle periods and weekly-only calendar records (campaign experiment 06)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource
from tsfm.data.generators import CalendarSeasonalGenerator, TrendSeasonalGenerator
from tsfm.data.holdouts import suite_configs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_one_cycle_periods_and_unchanged_rng():
    gen = TrendSeasonalGenerator(one_cycle_probability=1.0)
    for s in range(200):
        rng = np.random.default_rng(s)
        P, info = gen.period(rng, 1024)
        assert 1024 / 1.5 <= P <= 1024 and info["period_source"] == "one_cycle"
        ref = np.random.default_rng(s)
        TrendSeasonalGenerator().period(ref, 1024)
        assert rng.random() == ref.random()  # the record rng advanced exactly as without the prior


def test_one_cycle_share():
    gen = TrendSeasonalGenerator(one_cycle_probability=0.15)
    n = sum(gen.period(np.random.default_rng(s), 512)[1]["period_source"] == "one_cycle" for s in range(2000))
    assert 0.12 < n / 2000 < 0.18


def test_weekly_only_replaces_the_daily_cycle():
    gen = CalendarSeasonalGenerator(frequencies={"5T": 1.0}, weekly_only_probability=1.0)
    n_weekly = 0
    for s in range(60):
        rec = gen.sample(np.random.default_rng(s), 6048, 2048)
        lat = rec.metadata["latent_parameters"]
        assert np.all(np.isfinite(rec.values))
        if lat["profile"] == "solar":
            continue
        n_weekly += 1
        assert rec.metadata["kind"] == "5T:weekly_only"
    assert n_weekly > 40


def test_weekly_only_noise_free_profile_has_no_daily_but_a_weekly_cycle():
    gen = CalendarSeasonalGenerator(frequencies={"5T": 1.0}, weekly_only_probability=1.0,
                                    noise_regimes={"low_noise": 1.0})
    found = 0
    for s in range(80):
        rec = gen.sample(np.random.default_rng(s), 2016 * 4, 2048)
        lat = rec.metadata["latent_parameters"]
        if lat["profile"] != "weekly_only" or "cycle_amp_phi" in lat or lat.get("noise_to_signal", 1) > 0.05:
            continue
        x = rec.values[:, 0]
        x = (x - x.mean()) / x.std()
        ac = lambda L: float(np.mean(x[L:] * x[:-L]))
        assert ac(2016) > 0.6 and ac(2016) > ac(288)
        found += 1
    assert found >= 3


def test_config_keeps_the_control_stream_for_other_families():
    src = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6_onecycle.yaml"), split="train")
    ctrl = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml"), split="train")
    assert src.mix == ctrl.mix and src.seed == ctrl.seed
    changed = 0
    for i in range(800):
        ep, ep0 = src.episode(i), ctrl.episode(i)
        assert ep.meta["family"] == ep0.meta["family"] and ep.origin == ep0.origin
        np.testing.assert_array_equal(ep.observed_mask, ep0.observed_mask)
        if ep.meta["family"] in ("regime_sde", "autoregressive"):  # no period draw
            np.testing.assert_array_equal(ep.values, ep0.values)
        changed += not np.array_equal(ep.values, ep0.values)
    assert 0 < changed < 400


def test_validation_suites_build():
    spec, suites = suite_configs(CONFIGS / "holdout_onecycle.yaml")
    a = SyntheticEpisodeSource(suites["val3_one_cycle"]["config"], split=suites["val3_one_cycle"]["split"])
    b = SyntheticEpisodeSource(suites["val3_weekly_5t"]["config"], split=suites["val3_weekly_5t"]["split"])
    for i in range(30):
        ea, eb = a.episode(i), b.episode(i)
        assert np.all(np.isfinite(ea.values)) and np.all(np.isfinite(eb.values))
        assert eb.meta["latent_parameters"]["frequency"] == "5T"


def test_weekly_config_changes_only_calendar_records():
    src = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6_weekly.yaml"), split="train")
    ctrl = SyntheticEpisodeSource(load_config(CONFIGS / "train_v6.yaml"), split="train")
    assert src.mix == ctrl.mix and src.seed == ctrl.seed
    changed = 0
    for i in range(800):
        ep, ep0 = src.episode(i), ctrl.episode(i)
        assert ep.meta["family"] == ep0.meta["family"] and ep.origin == ep0.origin
        np.testing.assert_array_equal(ep.observed_mask, ep0.observed_mask)
        if ep.meta["family"] not in ("calendar_seasonal", "composite"):  # composites reuse the calendar generator
            np.testing.assert_array_equal(ep.values, ep0.values)
        else:
            changed += not np.array_equal(ep.values, ep0.values)
    assert 0 < changed < 160
