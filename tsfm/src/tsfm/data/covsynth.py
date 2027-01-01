"""CovSynth: Causal Synthetic & Real-STL Covariate Episode Generator for CovariateAdapterV8.

Combines the two highest-ROI covariate training paradigms from the 2026 literature:
1. **Tafsut Table 5 (8 Causal Synthetic Covariate Families, arXiv:2611.38847):**
   - ``control`` (10%): pure-noise distractor covariates (teaches delta=0 when drivers are useless!)
   - ``latent_linear`` (20%): linear combination of 1..5 exogenous latent drivers
   - ``delayed_linear`` (15%): lagged drivers with delays d in 0..32 + moving-avg kernels {1,4,8,16}
   - ``nonlinear_structural`` (15%): monotone/gated nonlinear transforms (tanh, relu, quadratic, log1p)
   - ``functional_view`` (10%): derived rolling-mean / diff / envelope covariates
   - ``cointegration`` (10%): shared random-walk stochastic trend with error-correction coupling
   - ``event_gating`` (12%): 1..3 binary {0, 1} promo / holiday / outage flags (retail & energy!)
   - ``amplitude_modulation`` (8%): exogenous volatility / regime scaling
2. **CITRAS-FM ``CovSynth`` on Real Univariate Series (arXiv:2606.10798, Sec. II.C):**
   - Fast vectorized trend + seasonal + residual decomposition of ANY real univariate series
     from ``RealPackedCorpus``, synthesizing realistic noisy correlated Event (binary 0/1),
     Trend/Macro, and Seasonal/Weather covariates + random pure-noise distractors!
"""

from __future__ import annotations

import numpy as np

from .episode import Episode, Role
from .validation import check_episode

TAFSUT_FAMILIES: tuple[tuple[str, float], ...] = (
    ("control", 0.26),
    ("latent_linear", 0.16),
    ("delayed_linear", 0.11),
    ("nonlinear_structural", 0.11),
    ("functional_view", 0.06),
    ("cointegration", 0.08),
    ("event_gating", 0.16),
    ("amplitude_modulation", 0.06),
)


def _moving_avg(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.copy()
    cs = np.cumsum(np.r_[0.0, x], dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    for i in range(min(k, len(x))):
        out[i] = cs[i + 1] / float(i + 1)
    if len(x) > k:
        out[k:] = (cs[k + 1 :] - cs[1:-k]) / float(k)
    return out


def _base_driver(rng: np.random.Generator, T: int) -> np.ndarray:
    """Fast diverse exogenous driver: smooth seasonal, AR(1), trend+seasonal, or stepped level."""
    kind = int(rng.integers(0, 4))
    t = np.arange(T, dtype=np.float64)
    if kind == 0:  # multi-harmonic seasonal (weather/solar/calendar)
        per = float(rng.choice([7.0, 12.0, 24.0, 48.0, 52.0, 96.0, 168.0]))
        ph1, ph2 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
        y = np.sin(2 * np.pi * t / per + ph1) + 0.4 * np.cos(4 * np.pi * t / per + ph2)
        y += rng.normal(0.0, 0.25, T)
    elif kind == 1:  # AR(1) stationary driver
        phi = float(rng.uniform(0.5, 0.96))
        e = rng.normal(0.0, 1.0, T)
        y = np.zeros(T, dtype=np.float64)
        for i in range(1, T):
            y[i] = phi * y[i - 1] + e[i]
    elif kind == 2:  # piecewise step/price regime
        n_steps = int(rng.integers(2, max(3, min(12, T // 16))))
        cuts = np.sort(rng.choice(np.arange(1, T), size=min(n_steps, T - 1), replace=False))
        levels = rng.normal(0.0, 1.5, len(cuts) + 1)
        y = np.empty(T, dtype=np.float64)
        prev = 0
        for lvl, c in zip(levels, cuts):
            y[prev:c] = lvl
            prev = int(c)
        y[prev:] = levels[-1]
        y += rng.normal(0.0, 0.15, T)
    else:  # smooth trend + noise
        slope = float(rng.normal(0.0, 1.5)) / max(T, 1)
        y = slope * t + _moving_avg(rng.normal(0.0, 1.0, T), int(rng.choice([4, 8, 16])))
    s = float(np.std(y))
    return (y - float(np.mean(y))) / (s if s > 1e-6 else 1.0)


def _binary_event_driver(rng: np.random.Generator, T: int) -> np.ndarray:
    """Realistic binary {0, 1} promo / holiday / maintenance / weekend indicator."""
    mode = int(rng.integers(0, 3))
    out = np.zeros(T, dtype=np.float64)
    if mode == 0:  # periodic calendar event (e.g. weekend / payday / peak hour)
        per = int(rng.choice([7, 14, 24, 30, 52]))
        dur = int(rng.integers(1, max(2, min(4, per // 2))))
        phase = int(rng.integers(0, per))
        idx = (np.arange(T) + phase) % per
        out[idx < dur] = 1.0
    elif mode == 1:  # sparse random promo blocks (duration 1..7)
        rate = float(rng.uniform(0.01, 0.08))
        pos = 0
        while pos < T:
            if rng.random() < rate:
                dur = int(rng.integers(1, min(8, T - pos + 1)))
                out[pos : pos + dur] = 1.0
                pos += dur + int(rng.integers(2, 10))
            else:
                pos += 1
    else:  # Bernoulli spikes
        p_on = float(rng.uniform(0.03, 0.25))
        out = (rng.random(T) < p_on).astype(np.float64)
    return out


def _assign_roles_and_masks(
    rng: np.random.Generator,
    target: np.ndarray,
    covs: list[np.ndarray],
    L: int,
    H: int,
    family_name: str,
) -> Episode:
    """Pack 1 TARGET + K covariates with realistic KF / mixed / past-only availability and gaps."""
    C = 1 + len(covs)
    values = np.zeros((C, L + H), dtype=np.float32)
    observed = np.zeros((C, L + H), dtype=bool)
    roles = np.empty(C, dtype=np.int8)

    values[0] = target.astype(np.float32)
    observed[0, :L] = np.isfinite(values[0, :L])
    loss_mask = np.zeros((C, H), dtype=bool)
    loss_mask[0] = np.isfinite(values[0, L:])
    roles[0] = Role.TARGET

    # Availability profile (Tafsut Sec. 4.2): 55% all KF, 25% mixed KF+PAST, 15% all PAST, 5% partial KF gaps
    u_avail = float(rng.random())
    for j, cov in enumerate(covs, start=1):
        arr = cov.astype(np.float32)
        if u_avail < 0.55:
            role = Role.KNOWN_FUTURE
        elif u_avail < 0.80:
            role = Role.KNOWN_FUTURE if (j == 1 or rng.random() < 0.5) else Role.PAST_ONLY
        elif u_avail < 0.95:
            role = Role.PAST_ONLY
        else:
            role = Role.KNOWN_FUTURE
        roles[j] = role
        obs_c = np.isfinite(arr)
        if role == Role.PAST_ONLY:
            obs_c[L:] = False
        elif rng.random() < 0.15:
            # 15% random missing gaps inside covariate (teaches missing-covariate robustness)
            drop = rng.random(L + H) < float(rng.uniform(0.02, 0.12))
            if int((obs_c[:L] & ~drop[:L]).sum()) >= 4:
                obs_c &= ~drop
        observed[j] = obs_c
        values[j] = np.where(obs_c, arr, 0.0)

    # Zero out non-observed target history positions cleanly
    values[0, :L] = np.where(observed[0, :L], values[0, :L], 0.0)
    values[0, L:] = np.where(loss_mask[0], values[0, L:], 0.0)

    ep = Episode(
        values=values,
        observed_mask=observed,
        loss_mask=loss_mask,
        roles=roles,
        context_length=L,
        prediction_length=H,
        origin=L,
        meta={"family": f"covsynth_{family_name}"},
    )
    check_episode(ep)
    return ep


def _redundant_calendar_distractor(rng: np.random.Generator, T: int) -> np.ndarray:
    """Periodic calendar/integer distractor (e.g. DayOfWeek 0..6) already observable in target history."""
    per = int(rng.choice([7, 12, 24, 30]))
    phase = int(rng.integers(0, per))
    t = (np.arange(T) + phase) % per
    if rng.random() < 0.5:
        return t.astype(np.float64)
    return (t >= per - max(1, per // 4)).astype(np.float64)


def _nonstationary_shift_distractor(rng: np.random.Generator, T: int) -> np.ndarray:
    """Non-stationary rollout/level-shift/ramp distractor (e.g. Favorita onpromotion rollout:
    0 for early history then stepping/ramping sharply into the future without driving target!)."""
    out = np.zeros(T, dtype=np.float64)
    mode = int(rng.integers(0, 3))
    cp = int(rng.integers(max(1, int(0.30 * T)), max(2, int(0.88 * T))))
    scale = float(np.exp(rng.uniform(0.0, 5.0)))
    if mode == 0:  # zero then noisy rising ramp into the future
        n_tail = T - cp
        ramp = np.linspace(0.2, 1.0, n_tail) * (1.0 + rng.normal(0.0, 0.25, n_tail))
        out[cp:] = np.maximum(ramp, 0.0) * scale
    elif mode == 1:  # sudden permanent level jump near end of history or start of future
        out[:cp] = rng.normal(0.0, 0.1, cp) * scale
        out[cp:] = (float(rng.uniform(1.5, 5.0)) + rng.normal(0.0, 0.3, T - cp)) * scale
    else:  # non-stationary random walk with strong drift
        drift = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.05, 0.25))
        out = np.cumsum(drift + rng.normal(0.0, 0.3, T)) * scale
    return out


def _append_distractors(rng: np.random.Generator, covs: list[np.ndarray], T: int, max_total: int = 8) -> list[np.ndarray]:
    """Mix 1..4 pure-noise / redundant-calendar / non-stationary shift distractors alongside true drivers."""
    if len(covs) >= max_total or rng.random() >= 0.45:
        return covs
    n_extra = int(rng.integers(1, min(4, max_total - len(covs)) + 1))
    out = list(covs)
    for _ in range(n_extra):
        u = float(rng.random())
        if u < 0.30:
            out.append(_base_driver(rng, T))
        elif u < 0.55:
            out.append(_binary_event_driver(rng, T))
        elif u < 0.78:
            out.append(_redundant_calendar_distractor(rng, T))
        else:
            out.append(_nonstationary_shift_distractor(rng, T))
    rng.shuffle(out)
    return out


def generate_tafsut_cov_episode(rng: np.random.Generator, L: int, H: int) -> Episode:
    """Generate one causal synthetic covariate episode across Tafsut's 8 Table-5 families."""
    T = L + H
    names = [f[0] for f in TAFSUT_FAMILIES]
    probs = np.array([f[1] for f in TAFSUT_FAMILIES], dtype=np.float64)
    probs /= probs.sum()
    fam = names[int(rng.choice(len(names), p=probs))]

    n_cov = int(rng.integers(1, 7))
    base_y = _base_driver(rng, T)
    covs: list[np.ndarray] = []

    if fam == "control":
        # Pure-noise / binary / redundant-calendar / non-stationary shift distractors -> delta ~= 0!
        y = base_y + rng.normal(0.0, 0.2, T)
        if rng.random() < 0.35:
            y = np.maximum(3.0 + y, 0.1)
        for _ in range(n_cov):
            u = float(rng.random())
            if u < 0.30:
                covs.append(_base_driver(rng, T))
            elif u < 0.55:
                covs.append(_binary_event_driver(rng, T))
            elif u < 0.75:
                covs.append(_redundant_calendar_distractor(rng, T))
            else:
                covs.append(_nonstationary_shift_distractor(rng, T))
    elif fam == "latent_linear":
        covs = [_base_driver(rng, T) for _ in range(n_cov)]
        weights = rng.normal(0.0, 1.0, n_cov)
        y = 0.4 * base_y + sum(float(w) * c for w, c in zip(weights, covs)) + rng.normal(0.0, 0.25, T)
        covs = _append_distractors(rng, covs, T)
    elif fam == "delayed_linear":
        covs = [_base_driver(rng, T) for _ in range(n_cov)]
        y = 0.3 * base_y + rng.normal(0.0, 0.2, T)
        for c in covs:
            d = int(rng.integers(0, min(33, max(2, T // 8))))
            k = int(rng.choice([1, 4, 8, 16]))
            shifted = np.r_[np.full(d, c[0]), c[: T - d]] if d > 0 else c
            y += float(rng.normal(0.0, 0.9)) * _moving_avg(shifted, k)
        covs = _append_distractors(rng, covs, T)
    elif fam == "nonlinear_structural":
        covs = [_base_driver(rng, T) for _ in range(n_cov)]
        y = 0.35 * base_y + rng.normal(0.0, 0.2, T)
        for c in covs:
            nl = int(rng.integers(0, 4))
            w = float(rng.normal(0.0, 1.0))
            if nl == 0:
                y += w * np.tanh(1.5 * c)
            elif nl == 1:
                y += w * np.maximum(c, 0.0)
            elif nl == 2:
                y += w * np.sign(c) * np.log1p(np.abs(c))
            else:
                y += 0.35 * w * (c * c)
        covs = _append_distractors(rng, covs, T)
    elif fam == "functional_view":
        y = base_y + rng.normal(0.0, 0.2, T)
        covs.append(_moving_avg(y, int(rng.choice([4, 8, 16]))) + rng.normal(0.0, 0.2, T))
        if n_cov >= 2:
            covs.append(np.r_[0.0, np.diff(y)] + rng.normal(0.0, 0.25, T))
        for _ in range(max(0, n_cov - len(covs))):
            covs.append(_base_driver(rng, T))
    elif fam == "cointegration":
        # Shared stochastic random-walk trend + error correction
        rw = np.cumsum(rng.normal(0.0, 0.3, T))
        covs = [rw + float(rng.uniform(0.3, 1.2)) * _base_driver(rng, T) for _ in range(n_cov)]
        beta = float(rng.uniform(0.5, 1.8)) * float(rng.choice([-1.0, 1.0]))
        y = beta * rw + 0.5 * base_y + rng.normal(0.0, 0.25, T)
        covs = _append_distractors(rng, covs, T)
    elif fam == "event_gating":
        # Realistic retail/energy daily & weekly events with strict precedence:
        #   1) promos lift demand (blocks or spikes)
        #   2) store closures / holidays strictly override promos -> demand drops near 0!
        #   3) includes isolated 1-step shocks in the future + noisy distractors (rossmann/m5/rohlik!)
        n_promo = int(rng.integers(1, 3))
        promo_covs = [_binary_event_driver(rng, T) for _ in range(n_promo)]
        has_closure = rng.random() < 0.65
        closure_cov: np.ndarray | None = None
        if has_closure:
            closure_cov = np.zeros(T, dtype=np.float64)
            if rng.random() < 0.60:
                ph = int(rng.integers(0, 7))
                closure_cov[(np.arange(T) + ph) % 7 == 6] = 1.0
            n_hol = int(rng.integers(2, max(3, min(14, T // 20))))
            hol_idx = rng.choice(T, size=min(n_hol, T), replace=False)
            closure_cov[hol_idx] = 1.0
            if rng.random() < 0.50:
                closure_flag = 1.0 - closure_cov  # "Open" encoding (like Rossmann!)
            else:
                closure_flag = closure_cov.copy()
        else:
            closure_flag = None

        cont_covs = [_base_driver(rng, T) for _ in range(int(rng.integers(0, 2)))]
        t_idx = np.arange(T, dtype=np.float64)
        y = np.maximum(3.5 + 0.6 * np.sin(2.0 * np.pi * t_idx / 7.0) + 0.7 * base_y, 0.3)
        for pc in promo_covs:
            y = y * (1.0 + float(rng.uniform(0.25, 1.5)) * pc) + float(rng.uniform(0.15, 1.5)) * pc
        for cc in cont_covs:
            y = np.maximum(y + float(rng.normal(0.0, 0.4)) * cc, 0.1)
        y = np.maximum(y + rng.normal(0.0, 0.15, T), 0.05)
        if closure_cov is not None:
            drop_frac = float(rng.uniform(0.85, 1.0)) if rng.random() < 0.75 else 1.0
            y = y * (1.0 - drop_frac * closure_cov)

        covs = list(promo_covs)
        if closure_flag is not None:
            covs.append(closure_flag)
        covs.extend(cont_covs)
        covs = _append_distractors(rng, covs, T)
    else:  # amplitude_modulation
        env = np.exp(0.6 * np.clip(_base_driver(rng, T), -2.5, 2.5))
        y = env * base_y + rng.normal(0.0, 0.2, T)
        covs = [np.log(env)] + [_base_driver(rng, T) for _ in range(max(0, n_cov - 1))]
        covs = _append_distractors(rng, covs, T)

    # Random overall scale/offset on target (keeps covariates naturally decoupled in scale!)
    scale_y = float(np.exp(rng.uniform(-2.0, 4.0)))
    offset_y = float(rng.normal(0.0, 2.0)) * scale_y if fam != "event_gating" else 0.0
    y = y * scale_y + offset_y
    return _assign_roles_and_masks(rng, y, covs, L, H, fam)


def synthesize_covsynth_from_real(
    rng: np.random.Generator,
    real_series: np.ndarray,
    L: int,
    H: int,
) -> Episode:
    """CITRAS-FM CovSynth (arXiv:2606.10798, Sec. II.C) + 25% pure-control real distractors."""
    T = L + H
    y = np.asarray(real_series[:T], dtype=np.float64)
    fin = np.isfinite(y)
    if not fin.all():
        med = float(np.nanmedian(y[fin])) if fin.any() else 0.0
        y_clean = np.where(fin, y, med)
    else:
        y_clean = y

    # 28% pure-control on real target windows: noise / binary / redundant calendar / non-stationary shift
    if rng.random() < 0.28:
        n_d = int(rng.integers(1, 7))
        covs_ctrl: list[np.ndarray] = []
        for _ in range(n_d):
            u = float(rng.random())
            if u < 0.30:
                covs_ctrl.append(_base_driver(rng, T))
            elif u < 0.55:
                covs_ctrl.append(_binary_event_driver(rng, T))
            elif u < 0.75:
                covs_ctrl.append(_redundant_calendar_distractor(rng, T))
            else:
                covs_ctrl.append(_nonstationary_shift_distractor(rng, T))
        return _assign_roles_and_masks(rng, y, covs_ctrl, L, H, "real_control")

    # Fast vectorized STL-like decomposition: long moving-avg trend + periodic residual
    win_trend = max(5, min(T // 4, int(rng.choice([7, 12, 24, 48, 96]))))
    trend = _moving_avg(y_clean, win_trend)
    detrended = y_clean - trend

    # Periodic component via fast phase averaging over dominant candidate period
    p_cand = int(rng.choice([7, 12, 24, 48, 96, 168]))
    if p_cand < T // 2:
        seas = np.zeros(T, dtype=np.float64)
        for ph in range(p_cand):
            seas[ph::p_cand] = float(np.mean(detrended[ph::p_cand]))
    else:
        seas = _moving_avg(detrended, max(3, win_trend // 3))
    resid = detrended - seas

    std_r = float(np.std(resid)) or 1.0
    std_t = float(np.std(trend)) or 1.0
    std_s = float(np.std(seas)) or 1.0

    covs: list[np.ndarray] = []
    if rng.random() < 0.70:
        q_thr = float(np.quantile(np.abs(resid), rng.uniform(0.86, 0.95)))
        ev = (np.abs(resid) >= max(q_thr, 1e-6)).astype(np.float64)
        flip = rng.random(T) < float(rng.uniform(0.01, 0.05))
        ev = np.where(flip, 1.0 - ev, ev)
        covs.append(ev)
    if rng.random() < 0.75:
        noise_lvl = float(rng.uniform(0.15, 0.65))
        c_trend = trend + float(rng.uniform(0.2, 0.7)) * resid + rng.normal(0.0, noise_lvl * std_t, T)
        covs.append(c_trend)
    if rng.random() < 0.75:
        noise_lvl = float(rng.uniform(0.15, 0.65))
        c_seas = seas + float(rng.uniform(0.2, 0.7)) * resid + rng.normal(0.0, noise_lvl * std_s, T)
        covs.append(c_seas)
    if not covs:
        covs.append(_base_driver(rng, T) * std_r)
    covs = _append_distractors(rng, covs, T)

    return _assign_roles_and_masks(rng, y, covs, L, H, "real_stl")
