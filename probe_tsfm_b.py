"""Frozen-B inference experiments, independent of the project's GIFT evaluator.

Input x is [batch, C] in original units, C <= 4096, with NaN in missing
or left-padded positions. q is [batch, H, 9], quantiles 0.1,...,0.9 after
symmetric averaging and inverse transformation. Use one frequency per batch.
Never pass future observations. The callback receives only an earlier prefix
and H, and returns the point (median) forecasts of the same frozen B, [batch,H].
It must reprocess the prefix from scratch, including mean/std, asinh and masks.
Use the same full 64-query forward as B, then crop to the requested H.

    from probe_tsfm_b import probe, calendar_lags
    variants, audit = probe(x, q, calendar_lags("5min"), predict_median=fn)
    # Pass each array in variants to the SAME dev evaluator as q.
    # Without fn, only B, clip, round and support are returned.

For a matched comparison across forecast leads, use lead_parts() only on
already scored, additive MASE terms, then compare_leads() on the results.
These two functions are separate from forecast generation and never feed back.

NumPy is the only dependency. Run this file for offline self-tests.
This is an experimental proposal. No target benchmark scores are included.
"""
import re
import numpy as np


def calendar_lags(freq):
    """Generic hour/day/week/year calendar lags. Unknown cadence -> no change.
    Uses GIFT/Pandas aliases. Override with explicit integer periods if needed.
    """
    s = str(freq).strip().upper().split("-")[0]
    match = re.fullmatch(r"(\d*)([A-Z]+)", s)
    if not match:
        return ()
    n = int(match.group(1) or 1)
    unit = match.group(2)
    if n < 1:
        return ()
    secs = {"S": 1, "SEC": 1, "T": 60, "MIN": 60, "H": 3600, "HR": 3600}
    if unit in secs:
        step = n * secs[unit]
        # Use sub-hour cycles only for data sampled faster than once a minute.
        spans = (3600, 86400, 604800) if step < 60 else (86400, 604800)
        return tuple(k // step for k in spans if k % step == 0 and k // step >= 2)
    spans = {"D": (7, 365), "W": (52,), "M": (12,), "ME": (12,),
             "MS": (12,), "Q": (4,), "QE": (4,), "QS": (4,)}.get(unit, ())
    return tuple(k // n for k in spans if k % n == 0 and k // n >= 2)


def _template(x, h, p):
    """Median of up to 3 prior cycles at the same phase. Never wrap into future."""
    m = min(3, x.shape[1] // p)
    if m < 1:
        raise ValueError("At least one complete cycle is required")
    offsets = np.arange(h) % p
    values = x[:, x.shape[1] - p * np.arange(1, m + 1)[:, None] + offsets]
    missing = np.isnan(values).all(axis=1)
    # Avoid invalid all-NaN medians, then restore missing phases.
    values[:, 0, :] = np.where(missing, 0.0, values[:, 0, :])
    return np.where(missing, np.nan, np.nanmedian(values, axis=1))


def _correction(x, h, periods, predict_median):
    """Two earlier holdouts of exactly H each, both inside the current context."""
    b, c = x.shape
    chosen = np.zeros(b, dtype=np.int64)
    score = np.full(b, np.inf)
    eligible = np.zeros(b, dtype=bool)
    # Eligibility is known at the EARLIEST pseudo-origin, before both holdouts.
    stop = c - 2*h
    periods = sorted({int(p) for p in periods if 2 <= p <= stop})
    if stop < 32 or not periods:
        return chosen, eligible
    prefix = x[:, :stop]
    finite = np.isfinite(prefix)
    span = stop - finite.argmax(axis=1)
    eligible = (finite.sum(axis=1) >= 32) & (span >= periods[0])
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return chosen, eligible
    ok = np.stack([span[ids] >= p for p in periods])
    pooled = np.zeros((len(periods), len(ids)), dtype=np.float64)
    for end in (stop, c - h):
        earlier = x[ids, :end]
        # Forecast before looking at the outcome of this historical holdout.
        base = np.asarray(predict_median(earlier.copy(), h), dtype=np.float64)
        if base.shape != (len(ids), h) or not np.isfinite(base).all():
            raise ValueError("predict_median must return finite [batch,H] medians")
        actual = x[ids, end:end+h]
        valid = np.isfinite(actual)
        base_err = np.where(valid, np.abs(actual - base), 0).sum(axis=1)
        for j, p in enumerate(periods):
            if not ok[j].any():
                continue
            template = _template(earlier, h, p)
            use = np.isfinite(template)
            # A missing template leaves B unchanged. Score all observed values.
            amended = np.where(use, base + 0.25 * (template - base), base)
            err = np.where(valid, np.abs(actual - amended), 0).sum(axis=1)
            # Same denominator, series and horizon in each pair, so comparing
            # the sums of absolute errors is equivalent to comparing MAEs.
            ok[j] &= ((valid & use).sum(axis=1) * 5 >= 4*h) & (err < base_err)
            pooled[j] += err
    for j, p in enumerate(periods):
        improve = ok[j] & (pooled[j] < score[ids])
        winners = ids[improve]
        chosen[winners] = p
        score[winners] = pooled[j, improve]
    return chosen, eligible


def probe(x, q, periods=(), predict_median=None):
    """Compute independent variants plus per-row audit flags. All arrays are NumPy."""
    x = np.asarray(x, dtype=np.float64)
    q = np.asarray(q)
    if x.ndim != 2 or not (0 < x.shape[1] <= 4096) or np.isinf(x).any():
        raise ValueError("Use [batch,1..4096] history, missing values as NaN")
    if (q.ndim != 3 or q.shape[0] != x.shape[0] or not q.shape[0]
            or not (1 <= q.shape[1] <= 1024) or q.shape[2] != 9
            or q.dtype.kind != "f" or not np.isfinite(q).all()):
        raise ValueError("q must be finite floating point [batch,1..1024,9]")
    if np.any(q[..., 1:] < q[..., :-1]):
        raise ValueError("Expected quantiles in increasing order")
    periods = tuple(periods)
    if any(not isinstance(p, (int, np.integer)) or p < 2 for p in periods):
        raise ValueError("Pass integer periods in samples, each >= 2")
    obs = np.isfinite(x)
    any_obs = obs.any(axis=1)
    nonnegative = any_obs & np.all(~obs | (x >= 0), axis=1)
    integer = any_obs & np.all(~obs | (x == np.rint(x)), axis=1)

    def floor_zero(a):
        return np.where(nonnegative[:, None, None], np.maximum(a, 0), a)

    def round_counts(a):
        return np.where(integer[:, None, None], np.rint(a), a)

    out = {"B": q, "clip": floor_zero(q), "round": round_counts(q),
           "support": round_counts(floor_zero(q))}
    audit = {"nonnegative": nonnegative, "integer": integer}
    if predict_median is None:
        return out, audit

    h = q.shape[1]
    lag, eligible = _correction(x, h, periods, predict_median)
    amended = q.copy()
    for p in np.unique(lag[lag > 0]):
        ids = np.flatnonzero(lag == p)
        template = _template(x[ids], h, p)
        shift = np.where(np.isfinite(template), 0.25*(template - q[ids, :, 4]), 0)
        # Move every quantile by the same amount. No change to interval width.
        amended[ids] = q[ids].astype(np.float64) + shift[:, :, None]
    if not np.isfinite(amended).all():
        raise FloatingPointError("Non-finite corrected quantile")
    out["seasonal"] = amended
    audit.update(lag=lag, eligible=eligible)
    return out, audit


def lead_parts(per_step):
    """Reduce one configuration to four additive MASE contributions.

    Supply a nonnegative [H] array of already scaled per-lead contributions,
    aggregated over all series/windows using the evaluation weights. Its SUM
    must be the raw MASE of this configuration, not H times that number.
    If the official mask omits observations, use the SAME effective divisors.
    Do not independently average or rescale each bucket.
    """
    a = np.asarray(per_step, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected a nonempty finite nonnegative lead vector")
    return np.array([a[:16].sum(), a[16:96].sum(), a[96:384].sum(), a[384:].sum()])


def compare_leads(b0, b1, reference, naive):
    """Decompose the paired log-MASE ratio along the lead-time axis.

    b0, b1: [configs,4] arrays made by stacking lead_parts() in matching order.
    reference: [configs,4] for a single comparator, or [2,configs,4] when
    comparing against a pair (e.g. T0 and T1). naive: [configs] raw MASE.
    Row alignment and identical evaluation windows must be verified by caller.
    Positive components favor the reference. Negative components favor B.
    A counterfactual describes the arithmetic of closing each component,
    not an achievable forecast and not a measure of causal impact.
    """
    b = np.stack([np.asarray(z, dtype=np.float64) for z in (b0, b1)])
    r = np.asarray(reference, dtype=np.float64)
    d = np.asarray(naive, dtype=np.float64)
    if b.ndim != 3 or b.shape[2] != 4 or b.shape[1] == 0:
        raise ValueError("Expected [config,4] parts per seed")
    if r.shape == b.shape[1:]:
        r = np.broadcast_to(r, b.shape)
    if r.shape != b.shape or d.shape != (b.shape[1],):
        raise ValueError("Check reference and naive array shapes")
    mb, mr = b.sum(axis=-1), r.sum(axis=-1)
    if (not all(np.isfinite(z).all() for z in (b, r, d, mb, mr))
            or (b < 0).any() or (r < 0).any()
            or (d <= 0).any() or (mb <= 0).any() or (mr <= 0).any()):
        raise ValueError("Invalid or zero config score. Inspect without adding epsilon.")
    lb, lr = np.log(mb) - np.log(d), np.log(mr) - np.log(d)
    # The secant slope of log converts additive MASE differences to additive
    # log differences. Its limit for equal totals is 1/mb.
    delta = mb - mr
    close = np.abs(delta) <= 1e-8*np.minimum(mb, mr)
    slope = np.divide(np.log(mb)-np.log(mr), delta, out=2.0/(mb+mr), where=~close)
    pieces = (b-r) * slope[:, :, None]
    np.testing.assert_allclose(pieces.sum(-1), lb-lr, rtol=1e-9, atol=1e-12)
    g_b, g_r = np.exp(lb.mean()), np.exp(lr.mean())
    effect = pieces.mean(axis=(0, 1))
    return dict(B=g_b, reference=g_r, log_gap=np.mean(lb-lr),
                by_config=(lb-lr).mean(axis=0), by_seed_config_lead=pieces,
                by_lead=effect, closing_one_component=g_b*np.exp(-effect))


def _selftest():
    # A model that loses the amplitude of a repeated non-sinusoidal signal.
    a = np.tile(np.array([0., 2., -1., 4., 1., -2., 5.]), 21)
    x = np.stack([a, a*2, a+4])
    h = 11
    def q_of(m):
        return (m[..., None] + np.arange(-4., 5.) * .2).astype(np.float32)
    def flat(z, h):
        return np.zeros((len(z), h))
    q = q_of(flat(x, h))
    original = q.copy()
    calls = []
    def recorder(z, h):
        calls.append(z.copy())
        return flat(z, h)
    results, flags = probe(x, q, [7, 365], recorder)
    assert len(calls) == 2
    for j, start in enumerate((2*h, h)):
        np.testing.assert_array_equal(calls[j], x[:, :-start])
    assert (flags["lag"] == 7).all()
    expected = np.tile(x[:, -7:], (1, 2))[:, :h]
    np.testing.assert_allclose(results["seasonal"][:, :, 4], expected*.25)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_allclose(np.diff(results["seasonal"], axis=2),
                               np.diff(q, axis=2), atol=5e-7)
    for item in results.values():
        assert np.all(np.diff(item, axis=-1) >= 0)
    assert results["clip"][2].min() == 0 and results["clip"][0].min() < 0
    assert np.equal(results["round"], np.rint(q)).all()

    # A candidate that loses at either earlier origin must stay disabled.
    for fail in (1, 2):
        def best_at_one(z, h):
            if z.shape[1] == x.shape[1] - fail*h:
                return np.tile(z[:, -7:], (1, 2))[:, :h]
            return flat(z, h)
        r, audit = probe(x, q, [7], best_at_one)
        assert not audit["lag"].any()
        np.testing.assert_array_equal(r["seasonal"], q)

    # Ineligible history, future block wholly missing, or unknown cadence.
    def never(*_):
        raise AssertionError("No forward pass should be needed")
    for hist, ps in [(x[:, :35], [7]), (x, []), (x, [2016]), (x*np.nan, [7])]:
        r, audit = probe(hist, q, ps, never)
        np.testing.assert_array_equal(r["seasonal"], q)
    holes = x.copy()
    holes[:, -h:] = np.nan
    r, audit = probe(holes, q, [7], flat)
    assert not audit["lag"].any()
    np.testing.assert_array_equal(r["seasonal"], q)
    # Invariance to masked left padding and no mixing between series.
    mix = np.pad(x, ((0, 0), (16, 0)), constant_values=np.nan)
    mix[1, :] = np.nan
    r, audit = probe(mix, q, [7], flat)
    np.testing.assert_array_equal(audit["lag"], [7, 0, 7])
    np.testing.assert_array_equal(r["seasonal"][[0, 2]], results["seasonal"][[0, 2]])
    assert not audit["integer"][1] and not audit["nonnegative"][1]
    assert calendar_lags("5T") == calendar_lags("5min") == (288, 2016)
    assert calendar_lags("10S") == (360, 8640, 60480)
    assert calendar_lags("H") == (24, 168)
    assert calendar_lags("W-SUN") == (52,) and calendar_lags("M") == (12,)
    assert calendar_lags("A") == ()
    # Exact contribution accounting, including equal scores with opposing terms.
    np.testing.assert_array_equal(lead_parts(np.ones(900)), [16,80,288,516])
    np.testing.assert_array_equal(lead_parts(np.ones(6)), [6,0,0,0])
    a0 = np.array([[.4,.1,0,0], [.2,.4,.1,.2]])
    a1 = np.array([[.3,.3,0,0], [.2,.4,.1,.3]])
    comp = np.array([[.2,.3,0,0], [.1,.4,.06,.09]])
    report = compare_leads(a0, a1, comp, [2.,.8])
    np.testing.assert_allclose(report["by_lead"].sum(), np.log(report["B"]/report["reference"]))
    np.testing.assert_allclose(report["by_seed_config_lead"][0,0], [.4,-.4,0,0])
    tied = compare_leads(a0, a1, [a0, a1], [2.,.8])
    np.testing.assert_array_equal(tied["by_lead"], np.zeros(4))
    print("OK: synthetic self-tests passed. No GIFT data or B checkpoint used.")


if __name__ == "__main__":
    _selftest()
