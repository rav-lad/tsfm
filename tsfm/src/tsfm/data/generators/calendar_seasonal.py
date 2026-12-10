"""G8 — calendar seasonality: nested periods of a real sampling frequency.

G1 draws its seasonal periods independently. Real series sampled at a calendar
frequency carry *nested* cycles instead (5-minute data: day 288 and week 2016;
hourly: 24 and 168; daily: week 7 and year 365.25), with daily profiles that are
far from sinusoids (solar output is zero at night, offices follow opening hours,
electricity peaks in the morning and the evening, 10-second ops metrics follow
hourly flat-top job windows) and a weekly modulation
(weekends). This family samples a frequency, its cycles, a profile for the
primary cycle and a slowly varying per-cycle amplitude:

    y_t = level * (1 + trend(t)) * profile(t) * week(t) * amp(cycle(t)) (+ year) + noise

``kind`` is ``<freq>:<profile>``. Solar profiles are non-negative and exactly
zero at night (support NONNEGATIVE).
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.signal import lfilter

from ..episode import Support
from .base import HINT_BY_NOISE, Generator, choose, log_uniform
from .trend_seasonal import _season_shape, _trend

# frequency -> (primary period, secondary periods) in steps
FREQUENCIES = {
    "10S": (360.0, (8640.0,)),  # hourly jobs of ops metrics (bizitobs): primary cycle = one hour
    "5T": (288.0, (2016.0,)),
    "10T": (144.0, (1008.0,)),
    "15T": (96.0, (672.0,)),
    "30T": (48.0, (336.0,)),
    "H": (24.0, (168.0,)),
    "D": (7.0, (365.25,)),
    "W": (52.18, ()),
    "M": (12.0, ()),
}
INTRADAY = ("10S", "5T", "10T", "15T", "30T", "H")  # primary cycle = one day (one hour for 10S)
FREQ_P = {"10S": 0.08, "5T": 0.12, "10T": 0.1, "15T": 0.13, "30T": 0.05, "H": 0.26, "D": 0.14, "W": 0.06, "M": 0.06}
INTRADAY_PROFILES = {"smooth": 0.25, "solar": 0.12, "business": 0.15, "two_peaks": 0.18, "pulse": 0.1, "trapezoid": 0.2}
STEP_PROFILES = {"smooth": 0.4, "steps": 0.6}  # D (day of week), W, M: one value per position in the cycle


def _bump(x: np.ndarray, centre: float, width: float) -> np.ndarray:
    """Gaussian bump on the circle [0, 1)."""
    d = (x - centre + 0.5) % 1.0 - 0.5
    return np.exp(-0.5 * (d / width) ** 2)


def _profile(rng: np.random.Generator, x: np.ndarray, kind: str, period: float) -> tuple[np.ndarray, dict]:
    """Profile of the primary cycle, ``x`` = position in the cycle in [0, 1). Max |profile| = 1."""
    if kind == "smooth":
        s, info = _season_shape(rng, 2 * np.pi * x)
        return 1.0 + 0.8 * s * rng.uniform(0.3, 1.0), info
    if kind == "solar":
        # daylight fraction > 0.5: with mostly-zero histories the median/MAD scale collapses
        day = float(rng.uniform(0.62, 0.75))
        noon = float(rng.uniform(0.45, 0.55))
        gamma = float(rng.uniform(0.7, 1.5))
        d = np.abs((x - noon + 0.5) % 1.0 - 0.5)
        s = np.where(d < day / 2, np.abs(np.cos(np.pi * d / day)) ** gamma, 0.0)  # exactly 0 at night
        return s, {"daylight": day, "noon": noon, "gamma": gamma}
    if kind == "business":
        open_, close = sorted(rng.uniform(0.2, 0.85, 2))
        close = max(close, open_ + 0.15)
        sharp = log_uniform(rng, 0.01, 0.05)
        s = 1 / (1 + np.exp(-(x - open_) / sharp)) - 1 / (1 + np.exp(-(x - close) / sharp))
        base = float(rng.uniform(0.15, 0.5))
        if rng.random() < 0.4:  # lunch dip
            s = s * (1 - rng.uniform(0.2, 0.6) * _bump(x, (open_ + close) / 2, 0.03))
        return base + (1 - base) * s, {"open": open_, "close": close, "base": base}
    if kind == "two_peaks":
        c1, c2 = float(rng.uniform(0.25, 0.4)), float(rng.uniform(0.7, 0.85))
        w1, w2 = rng.uniform(0.03, 0.1, 2)
        a2 = float(rng.uniform(0.5, 1.5))
        base = float(rng.uniform(0.2, 0.7))
        s = base + _bump(x, c1, w1) + a2 * _bump(x, c2, w2)
        return s / s.max(), {"peaks": [c1, c2], "second_peak": a2, "base": base}
    if kind == "pulse":
        c, w = float(rng.uniform(0, 1)), float(rng.uniform(0.03, 0.08))
        base = float(rng.uniform(0.2, 0.5))  # a flat base would also collapse the MAD
        return base + (1 - base) * _bump(x, c, w), {"centre": c, "width": w, "base": base}
    if kind == "trapezoid":  # flat-top job / batch window with linear ramps (bizitobs 10S)
        start, duty = float(rng.uniform(0, 1)), float(rng.uniform(0.1, 0.85))
        ramp = float(rng.uniform(0.01, 0.12))
        base = float(rng.uniform(0.15, 0.7))  # not 0: a flat zero base collapses the MAD
        d = (x - start) % 1.0
        s = np.clip(np.minimum(d / ramp, (duty - d) / ramp), 0.0, 1.0)
        if rng.random() < 0.5:  # inverted: high plateau with periodic dips
            s = 1.0 - s
        return base + (1 - base) * s, {"start": start, "duty": duty, "ramp": ramp, "base": base}
    # steps: one random value per position (day of week, month of year), lightly smoothed
    n = int(round(period))
    vals = 1.0 + rng.normal(0, rng.uniform(0.1, 0.4), n)
    if rng.random() < 0.6 and n == 7:  # weekend effect
        start = int(rng.integers(7))
        vals[[start, (start + 1) % 7]] *= rng.uniform(0.3, 0.85)
    vals = np.clip(vals, 0.05, None)
    return vals[np.floor(x * n).astype(int) % n] / vals.max(), {"values": vals.tolist()}


def _motif_drift(rng_base: np.random.Generator, rng: np.random.Generator, t: np.ndarray, x: np.ndarray,
                 kind: str, period: float, cfg: dict, context_length: int | None = None
                 ) -> tuple[np.ndarray, dict] | None:
    """Slow evolution of the shape of the primary cycle (cycle 13, arm M).

    The profile glides from one anchor shape to the next every ``tau`` cycles (smoothstep in
    calendar time, so no jump inside or between cycles). Each anchor is
    ``(1 - rho) * base + rho * new``, with ``base`` the series' own profile and ``new`` a fresh draw
    of the same profile kind: the motif stays recognisable but its shape and its position in the
    cycle wander, so that the correlation between cycles decays with their distance, as in many
    real intraday series (DIAGNOSTIC.md, section 7). Applied with probability ``p``.

    ``rng_base`` is a copy of the generator taken just before the base profile was drawn (gives the
    same base shape on a fine grid). The randomness of the drift comes from a stream seeded by the
    state of ``rng`` *without advancing it*, so the rest of the episode (trend, level, noise,
    augmentations, cut) is identical with and without the drift.

    ``visible`` (cycle 13, arm V; off by default, so M's output is unchanged): keep only the drift
    that is identifiable from the history. ``tau`` and ``rho`` are drawn exactly as in M; when the
    context would hold fewer than two anchors (``tau > C / (2 P)``, C = context length, P = period)
    the episode gets no drift. The drifting episodes of V are therefore the subset of M's whose drift
    is visible, bit-identical to M's.
    """
    st = rng.bit_generator.state["state"]
    key = st["state"] if isinstance(st, dict) else int(np.asarray(st).ravel()[0])
    sub = np.random.default_rng([0xC13D, int(key) % 2**63])
    if sub.random() >= cfg.get("p", 0.5):
        return None
    lo, hi = cfg.get("tau", (2.0, 30.0))
    tau = float(np.exp(sub.uniform(np.log(lo), np.log(hi))))  # cycles between anchors
    rho = float(sub.uniform(*cfg.get("rho", (0.3, 1.0))))  # share of a new shape in each anchor
    if cfg.get("visible") and tau > context_length / (2.0 * period):
        return None  # arm V: fewer than two anchors in the history
    G = 1024
    grid = np.arange(G) / G
    base, _ = _profile(rng_base, grid, kind, period)
    u = (t - t[0]) / (period * tau) + sub.uniform(0, 1)
    n_anchor = int(np.floor(u[-1])) + 2
    anchors = np.empty((n_anchor, G))
    for j in range(n_anchor):
        new, _ = _profile(sub, grid, kind, period)
        anchors[j] = (1 - rho) * base + rho * new
    j = np.floor(u).astype(int)
    s = u - j
    s = s * s * (3 - 2 * s)  # smoothstep
    ix = np.floor(x * G).astype(int) % G
    prof = (1 - s) * anchors[j, ix] + s * anchors[j + 1, ix]
    return prof, {"motif_drift_tau": tau, "motif_drift_rho": rho}


class CalendarSeasonalGenerator(Generator):
    family = "calendar_seasonal"
    version = "0.2.0"

    def _frequency(self, rng: np.random.Generator, context_length: int) -> str:
        """A frequency whose primary cycle shows >= 1.5 times in the context (and avoids a holdout band)."""
        band = self.period_kw.get("band") if self.period_kw.get("band_mode") == "exclude" else None
        ok = {f: p for f, p in self.params.get("frequencies", FREQ_P).items()
              if FREQUENCIES[f][0] * 1.5 <= context_length
              and not (band and band[0] <= FREQUENCIES[f][0] / context_length <= band[1])}
        return choose(rng, ok or {"D": 1.0})

    def _sample(self, rng, length, context_length):
        freq = self._frequency(rng, context_length)
        P, secondary = FREQUENCIES[freq]
        t = np.arange(length, dtype=float) + rng.uniform(0, max((P, *secondary)))  # random calendar origin
        x = (t / P) % 1.0
        intraday = freq in INTRADAY
        kind = choose(rng, INTRADAY_PROFILES if intraday else STEP_PROFILES)
        drift = self.params.get("motif_drift")  # off unless configured: default output unchanged
        rng_base = copy.deepcopy(rng) if drift and intraday and freq != "10S" else None
        profile, pinfo = _profile(rng, x, kind, P)
        mult = np.ones(length)
        lat: dict = {"frequency": freq, "period": P, "profile": kind, **pinfo}
        if rng_base is not None:
            md = _motif_drift(rng_base, rng, t, x, kind, P, drift, context_length)
            if md is not None:
                profile, info = md
                lat.update(info)

        if intraday and freq != "10S" and rng.random() < 0.7:  # weekly modulation of the daily profile
            dow = np.floor(t / P).astype(int) % 7
            w = 1.0 + rng.normal(0, 0.05, 7)
            start = int(rng.integers(7))
            w[[start, (start + 1) % 7]] *= rng.uniform(0.3, 1.1)
            mult *= w[dow]
            lat["weekly_factors"] = w.tolist()
        if not intraday and secondary and rng.random() < 0.6:  # yearly cycle of daily data
            s, _ = _season_shape(rng, 2 * np.pi * t / secondary[0])
            a = float(rng.uniform(0.05, 0.4))
            mult *= 1.0 + a * s
            lat["yearly_amplitude"] = a
        if rng.random() < 0.6:  # per-cycle amplitude: slow AR(1) in log
            n_cyc = int(np.floor(t[-1] / P)) + 1
            phi, sig = float(rng.uniform(0.5, 0.98)), float(rng.uniform(0.03, 0.3))
            log_a = lfilter([1.0], [1.0, -phi], sig * np.sqrt(1 - phi**2) * rng.standard_normal(n_cyc))
            mult *= np.exp(log_a)[np.floor(t / P).astype(int)]
            lat.update(cycle_amp_phi=phi, cycle_amp_sigma=sig)

        trend, tp = _trend(rng, (t - t[0]) / context_length)
        trend = 0.3 * trend / (np.max(np.abs(trend)) + 1e-12) * rng.uniform(0, 1)
        level = log_uniform(rng, 0.5, 50.0)
        signal = level * (1.0 + trend) * profile * mult

        if kind == "solar":  # multiplicative cloud cover, exact zeros at night
            cloud = np.clip(1 - np.abs(lfilter([1.0], [1.0, -0.9], rng.normal(0, rng.uniform(0.02, 0.15), length))), 0, 1)
            y = np.clip(signal * cloud, 0.0, None)
            lat["noise_regime"] = "solar_cloud"
            hint = "medium"
            support = Support.NONNEGATIVE
        else:
            y, ninfo = self.noise(rng, signal)
            lat.update(ninfo)
            hint = HINT_BY_NOISE[ninfo["noise_regime"]]
            support = Support.REAL
        meta = {
            "kind": f"{freq}:{kind}",
            "support": support,
            "components": ["trend", "seasonality", "noise"],
            "predictability_hint": hint,
            "latent_parameters": {"level": level, **tp, **lat},
        }
        return y, meta
