"""Sprint D2 generator unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from tsfm.data.episode import Support
from tsfm.data.generators import REGISTRY
from tsfm.data.generators.autoregressive import ar_max_root_inverse, pacf_to_ar
from tsfm.data.generators.base import sample_period
from tsfm.data.validation import check_record

FAMILIES = sorted(REGISTRY)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("length,ctx", [(160, 128), (1500, 1024)])
def test_shape_finite_support_metadata(family, length, ctx):
    gen = REGISTRY[family]()
    for seed in range(60):
        rec = gen.sample(np.random.default_rng(seed), length, ctx)
        assert rec.values.shape == (length, 1)
        check_record(rec)  # finite, no overflow, support, metadata keys
        assert rec.metadata["family"] == family
        assert rec.metadata["predictability_hint"] in {"easy", "medium", "hard", "unpredictable"}


@pytest.mark.parametrize("family", FAMILIES)
def test_reproducible(family):
    gen = REGISTRY[family]()
    a = gen.sample(np.random.default_rng(42), 600, 512)
    b = gen.sample(np.random.default_rng(42), 600, 512)
    c = gen.sample(np.random.default_rng(43), 600, 512)
    assert np.array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)


@pytest.mark.parametrize("family", FAMILIES)
def test_kind_diversity(family):
    gen = REGISTRY[family]()
    kinds = {gen.sample(np.random.default_rng(s), 400, 256).metadata["kind"] for s in range(200)}
    assert len(kinds) >= 4


def test_pacf_parametrisation_is_always_stable():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        phi = pacf_to_ar(rng.uniform(-0.99, 0.99, rng.integers(1, 8)))
        assert ar_max_root_inverse(phi) < 1.0


def test_ar_metadata_matches_stationarity():
    gen = REGISTRY["autoregressive"]()
    for s in range(300):
        lat = gen.sample(np.random.default_rng(s), 300, 256).metadata["latent_parameters"]
        if lat["stationary"]:
            assert lat["max_inverse_root"] < 1.0


def test_counts_are_nonnegative_integers():
    gen = REGISTRY["events_counts"]()
    n_int = 0
    for s in range(300):
        rec = gen.sample(np.random.default_rng(s), 500, 256)
        if rec.metadata["support"] == Support.INTEGER:
            n_int += 1
            assert rec.values.min() >= 0 and np.all(rec.values == np.round(rec.values))
    assert n_int > 50


def test_zero_inflation_is_applied():
    gen = REGISTRY["events_counts"](kinds={"intermittent_demand": 1.0})
    for s in range(50):
        rec = gen.sample(np.random.default_rng(s), 2000, 1024)
        p0 = rec.metadata["latent_parameters"]["zero_inflation"]
        assert (rec.values == 0).mean() >= p0 - 0.05


def test_dominant_frequency_of_clean_sine():
    # Noise-free G1-style check: the FFT peak matches the configured period.
    gen = REGISTRY["complex_periodic"](waveforms={"sine": 1.0})
    hits = 0
    for s in range(40):
        rec = gen.sample(np.random.default_rng(s), 2048, 1024)
        lat = rec.metadata["latent_parameters"]
        if lat["noise_regime"] != "low_noise" or "fm_depth" in lat or lat["amplitude_modulation"] != "none":
            continue
        x = rec.values[:, 0] - rec.values[:, 0].mean()
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        f_peak = np.argmax(spec[1:]) + 1
        assert abs(len(x) / f_peak - lat["period"]) / lat["period"] < 0.1
        hits += 1
    assert hits >= 3


def test_periods_mostly_identifiable():
    rng = np.random.default_rng(0)
    ctx = 256
    periods = [sample_period(rng, ctx) for _ in range(5000)]
    unamb = [P for P, info in periods if not info["ambiguous"]]
    assert all(P <= ctx / 1.5 + 1e-9 for P in unamb)
    frac_amb = 1 - len(unamb) / len(periods)
    assert 0.02 < frac_amb < 0.10


def test_calendar_cycles_fit_the_context_and_avoid_the_holdout_band():
    gen = REGISTRY["calendar_seasonal"](period_ratio_band=[0.1, 0.14])
    for s in range(300):
        ctx = int(np.random.default_rng(s).choice([64, 256, 1024]))
        lat = gen.sample(np.random.default_rng(s), ctx + 100, ctx).metadata["latent_parameters"]
        assert lat["period"] * 1.5 <= ctx
        assert not 0.1 <= lat["period"] / ctx <= 0.14


def test_calendar_solar_is_nonnegative_with_night_zeros():
    gen = REGISTRY["calendar_seasonal"](frequencies={"H": 1.0})
    n_solar = 0
    for s in range(200):
        rec = gen.sample(np.random.default_rng(s), 1000, 512)
        if rec.metadata["latent_parameters"]["profile"] != "solar":
            continue
        n_solar += 1
        assert rec.metadata["support"] == Support.NONNEGATIVE
        assert (rec.values >= 0).all() and (rec.values == 0).mean() > 0.2
    assert n_solar >= 10


def test_cycle13_config_without_10s():
    """configs/train_c13_N.yaml: the calendar generator (alone or inside composite) never draws 10S;
    the family shares are those of B (the change is internal to the calendar generator)."""
    from pathlib import Path

    from tsfm.data.config import load_config
    from tsfm.data.dataset import SyntheticEpisodeSource

    root = Path(__file__).resolve().parents[2] / "configs"
    n_src = SyntheticEpisodeSource(load_config(root / "train_c13_N.yaml"))
    b_src = SyntheticEpisodeSource(load_config(root / "train_c10_cal25.yaml"))
    assert n_src.mix == b_src.mix
    gen = n_src.generators["calendar_seasonal"]
    assert "10S" not in gen.params["frequencies"]
    freqs = {gen.sample(np.random.default_rng(s), 6000, 4096).metadata["latent_parameters"]["frequency"]
             for s in range(400)}
    assert "10S" not in freqs and {"5T", "H"} <= freqs
    for i in range(300):  # same family draw per sample id in both configs
        assert n_src.episode(i).meta["family"] == b_src.episode(i).meta["family"]


def test_cycle13_motif_drift():
    """configs/train_c13_M.yaml: same mix as B; with drift off the calendar output is unchanged; with
    drift on only the shape of the primary cycle of intraday (non-10S) series changes, the rest of
    the episode (frequency, level, profile kind, length) is identical, and the latents are in range."""
    from pathlib import Path

    from tsfm.data.config import load_config
    from tsfm.data.dataset import SyntheticEpisodeSource
    from tsfm.data.generators.calendar_seasonal import INTRADAY

    root = Path(__file__).resolve().parents[2] / "configs"
    m_src = SyntheticEpisodeSource(load_config(root / "train_c13_M.yaml"))
    b_src = SyntheticEpisodeSource(load_config(root / "train_c10_cal25.yaml"))
    assert m_src.mix == b_src.mix
    gm, gb = m_src.generators["calendar_seasonal"], b_src.generators["calendar_seasonal"]
    assert gm.params["motif_drift"]["p"] == 0.5 and "motif_drift" not in gb.params
    drifted = 0
    for s in range(300):
        yb = gb.sample(np.random.default_rng(s), 3000, 2400)
        ym = gm.sample(np.random.default_rng(s), 3000, 2400)
        lb, lm = yb.metadata["latent_parameters"], ym.metadata["latent_parameters"]
        assert (lb["frequency"], lb["profile"], lb["level"]) == (lm["frequency"], lm["profile"], lm["level"])
        if "motif_drift_tau" in lm:
            drifted += 1
            assert lm["frequency"] in INTRADAY and lm["frequency"] != "10S"
            assert 2.0 <= lm["motif_drift_tau"] <= 30.0 and 0.3 <= lm["motif_drift_rho"] <= 1.0
            assert not np.allclose(yb.values, ym.values)
        else:
            np.testing.assert_array_equal(yb.values, ym.values)
    assert 40 <= drifted <= 160  # p = 0.5 of the intraday non-10S draws
    for i in range(200):  # same family and lengths per sample id
        eb, em = b_src.episode(i), m_src.episode(i)
        assert (eb.meta["family"], eb.context_length, eb.prediction_length) == \
            (em.meta["family"], em.context_length, em.prediction_length)
        if eb.meta["family"] not in ("calendar_seasonal", "composite"):
            np.testing.assert_array_equal(eb.values, em.values)


def test_cycle13_motif_drift_visible():
    """configs/train_c13_V.yaml (arm V): M's drift kept only where the generator context holds >= 2
    anchors (tau <= C / (2 P)); kept episodes bit-identical to M's, dropped ones identical to no drift."""
    from pathlib import Path

    from tsfm.data.config import load_config
    from tsfm.data.dataset import SyntheticEpisodeSource

    root = Path(__file__).resolve().parents[2] / "configs"
    v_src = SyntheticEpisodeSource(load_config(root / "train_c13_V.yaml"))
    m_src = SyntheticEpisodeSource(load_config(root / "train_c13_M.yaml"))
    assert v_src.mix == m_src.mix
    gv, gm = v_src.generators["calendar_seasonal"], m_src.generators["calendar_seasonal"]
    assert gv.params["motif_drift"]["visible"] is True and "visible" not in gm.params["motif_drift"]
    n_v = n_m = 0
    for s in range(400):
        C = int(np.random.default_rng(10_000 + s).integers(200, 5000))
        yv = gv.sample(np.random.default_rng(s), C + 500, C)
        ym = gm.sample(np.random.default_rng(s), C + 500, C)
        lv, lm = yv.metadata["latent_parameters"], ym.metadata["latent_parameters"]
        assert (lv["frequency"], lv["profile"], lv["level"]) == (lm["frequency"], lm["profile"], lm["level"])
        n_m += "motif_drift_tau" in lm
        if "motif_drift_tau" in lv:
            n_v += 1
            assert lv["motif_drift_tau"] == lm["motif_drift_tau"] <= C / (2 * lv["period"])
            np.testing.assert_array_equal(yv.values, ym.values)  # kept: identical to M
        elif "motif_drift_tau" in lm:
            assert lm["motif_drift_tau"] > C / (2 * lm["period"])  # dropped only when not visible
            g0 = type(gv)(**{k: v for k, v in gv.params.items() if k != "motif_drift"})
            np.testing.assert_array_equal(yv.values, g0.sample(np.random.default_rng(s), C + 500, C).values)
        else:
            np.testing.assert_array_equal(yv.values, ym.values)
    assert 0.2 * n_m < n_v < n_m
