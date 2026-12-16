"""Cycle 18. A single seasonal weight per forecast, using only two earlier blocks.

NumPy only. Keep the repository's corrected C16 period selector. Call
past_weights(b_past, s_past, y_past, active) before exposing any future labels.
Then call forecast(q_b, s_now, w). Use original units after B symmetrization.
The offline diagnostic is for scoring only. Nothing is fitted across windows.

Run 'python3 cycle18.py' for deterministic simulations and unit checks.
"""

import numpy as np

BASE = 0.25


def _triplet(b, s, y):
    """[rows, H] -> observed residuals and available seasonal directions."""
    b, s, y = (np.asarray(v, dtype=np.float64) for v in (b, s, y))
    if b.ndim != 2 or b.shape[1] == 0 or not (b.shape == s.shape == y.shape):
        raise ValueError("Expected three arrays of identical shape [rows, H]")
    if np.isinf(s).any() or np.isinf(y).any() or not np.isfinite(b).all():
        raise ValueError("B must be finite. Use NaN for missing phases/observations.")
    valid = np.isfinite(y)
    r = np.where(valid, y-b, 0.)
    d = np.where(valid & np.isfinite(s), s-b, 0.)
    if not (np.isfinite(r).all() and np.isfinite(d).all()):
        raise FloatingPointError("Non-finite residuals or shifts")
    return r, d


def _closest_l1(r, d):
    """Minimize sum |r-a*d| on [0,1], breaking ties toward 0.25 per row."""
    # Each nonconstant term has center r/d and weight |d|. Projection onto
    # [0,1] before sorting preserves minimizers on that interval.
    with np.errstate(over="ignore"):
        t = np.divide(r, d, out=np.zeros_like(r), where=d != 0).clip(0., 1.)
    order = np.argsort(t, axis=1, kind="stable")
    centers = np.take_along_axis(t, order, axis=1)
    weights = np.take_along_axis(np.abs(d), order, axis=1)
    cumul = np.cumsum(weights, axis=1)
    half = 0.5*cumul[:, -1:]
    rows = np.arange(len(r))
    lo = centers[rows, (cumul >= half).argmax(axis=1)]
    hi = centers[rows, (cumul > half).argmax(axis=1)]
    return np.where(half[:, 0] > 0., np.clip(BASE, lo, hi), BASE)


def past_weights(b_past, s_past, y_past, active):
    """Return [N] weights. No future targets. Inactive rows receive zero.

    Inputs [N,2,H] in time order, restricted to each row's C16-selected lag:
    b_past = B medians produced at each earlier origin from its prefix only.
    s_past = same-phase templates rebuilt from those exact same prefixes.
    y_past = the two realized, non-overlapping blocks INSIDE current history.
    active [N] = bool flag copied from the local C16 selector. Fill missing
    targets and unavailable phases with NaN. Inactive rows may be placeholders.
    """
    b, s, y = (np.asarray(v, dtype=np.float64) for v in (b_past, s_past, y_past))
    valid = np.asarray(active)
    if (b.ndim != 3 or b.shape[1] != 2 or b.shape[2] < 1
            or s.shape != b.shape or y.shape != b.shape
            or valid.shape != (len(b),) or valid.dtype.kind != 'b'):
        raise ValueError("Expected three [N,2,H] arrays and boolean active [N]")
    w = np.zeros(len(b))
    if not valid.any():
        return w
    r, d = _triplet(*(v[valid].reshape(-1, b.shape[2]) for v in (b, s, y)))
    opt = _closest_l1(r, d).reshape(-1, 2)
    # Median(a_old, 0.25, a_recent). A disagreement leaves C16 unchanged.
    choice = np.clip(BASE, opt.min(axis=1), opt.max(axis=1))
    # Convexity: choice is between BASE and a minimizer for BOTH past blocks.
    # This invariant gives no guarantee about the next block.
    old = np.abs(r - BASE*d).sum(axis=1)
    new = np.abs(r - np.repeat(choice, 2)[:, None]*d).sum(axis=1)
    if np.any(new > old + 1e-10*np.maximum(1., old)):
        raise ArithmeticError("Past-block loss increased: inspect masks/precision")
    w[valid] = choice
    return w


def forecast(q_b, s_now, w):
    """Translate all 9 quantiles. Missing phases and inactive rows keep B."""
    q = np.asarray(q_b, dtype=np.float64)
    s = np.asarray(s_now, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if (q.ndim != 3 or q.shape[-1] != 9 or q.shape[:2] != s.shape
            or w.shape != (len(q),)):
        raise ValueError("Expected B [N,H,9], template [N,H], weights [N]")
    if (not np.isfinite(q).all() or np.isinf(s).any()
            or not np.isfinite(w).all() or (w < 0).any() or (w > 1).any()
            or (q[:, :, 1:] < q[:, :, :-1]).any()):
        raise ValueError("Check quantile order, missing values and weight range")
    d = np.where(np.isfinite(s), s-q[:, :, 4], 0.)
    out = q + (w[:, None]*d)[:, :, None]
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite C18 forecasts")
    return out


def offline_sae_bound(b_now, s_now, y_future, active):
    """Evaluation only. Return [N,2] sums of absolute errors, NEVER weights.

    Col 0: C16. Col 1: ideal, hindsight-only single coefficient per window.
    Equal weights on observed leads inside a window are assumed. Preserve the
    repo's masks, MASE denominators, counts, seasonal-naive scores and geometric
    aggregation. Never input this result into prediction or training.
    """
    r, d = _triplet(b_now, s_now, y_future)
    valid = np.asarray(active)
    if valid.shape != (len(d),) or valid.dtype.kind != 'b':
        raise ValueError("Expected boolean active [N]")
    d[~valid] = 0.
    best = _closest_l1(r, d)
    return np.column_stack([np.abs(r-BASE*d).sum(axis=1),
                            np.abs(r-best[:, None]*d).sum(axis=1)])


def _test():
    b = np.zeros((6,2,19))
    s = np.ones_like(b)
    levels = np.array([[.4,.7],[.6,.1],[.15,.2],[.8,.9],[.4,.4],[.8,.5]])
    y = np.broadcast_to(levels[:, :, None], b.shape).copy()
    active = np.array([True,True,True,False,True,True])
    s[4] = np.nan
    y[5,0,:3] = np.nan
    a = past_weights(b,s,y,active)
    np.testing.assert_allclose(a,[.4,.25,.2,0.,.25,.5])
    np.testing.assert_allclose(past_weights(-b,-s,-y,active),a)
    np.testing.assert_allclose(past_weights(b*5+7,s*5+7,y*5+7,active),a)
    np.testing.assert_allclose(past_weights(b[:,::-1],s[:,::-1],y[:,::-1],active),a)
    r = np.array([[.12,.68],[.31,.89],[.04,.1],[1.,3.]])
    np.testing.assert_allclose(_closest_l1(r,np.ones_like(r)),[.25,.31,.1,1.])
    q = np.broadcast_to(np.arange(-4.,5.),(6,19,9)).copy()
    f = forecast(q,s[:,0],a)
    np.testing.assert_allclose(np.diff(f,axis=2),np.diff(q,axis=2))
    np.testing.assert_array_equal(f[3:5],q[3:5])
    c = forecast(q,s[:,0],BASE*active)
    target = y[:,0]
    bound = offline_sae_bound(q[:,:,4],s[:,0],target,active)
    np.testing.assert_allclose(bound[:,0],np.nansum(abs(c[:,:,4]-target),axis=1))
    assert np.all(bound[:,1] <= np.nansum(abs(f[:,:,4]-target),axis=1)+1e-10)
    # Equal counts of two unpredictable outcomes, constant within each patch.
    # A hindsight weight can remove the entire error, even when every fixed
    # forecast between 0 and 1 has identical expected MAE.
    y_demo = np.repeat([[0.],[1.]],16,axis=1)
    demo = offline_sae_bound(np.zeros_like(y_demo), np.ones_like(y_demo),
                             y_demo, np.ones(2,dtype=bool))
    np.testing.assert_allclose(demo.mean(axis=0)/16,[.5,0.])
    print("OK. Synthetic unit tests only. No B checkpoint, GIFT data or GPU.")


if __name__ == "__main__":
    _test()
