"""Frozen feature experiment for TSFM B. Only NumPy is required.

One paired training step per original batch, using the same frozen features,
predictions, masks and synthetic targets. Supply the exact scalar position weights
of B's loss, before averaging equally over the nine pinball losses. A positive
weight requires a finite target. Pass 0 on missing targets, padding and unused
forecast leads. No real labels belong in step().

Inputs are in the model space, before inverse asinh, inverse standardization,
sign averaging, cropping for inference or the unchanged C16 selector.
  z       [N, K, D]        final predictor tokens entering B's forecast head
  q       [N, K, 16, 9]   B's ordered deciles, including its level anchor
  y, w    [N, K, 16]      synthetic targets and nonnegative position weights
  theta   [D + 1, 16]     last row is the bias, shared across all patches
Use predict() separately for the x and -x branches. No targets enter predict().
The CLI runs self-tests only. It never accesses the repository or the network.
"""
import numpy as np

P = 16
TAU = np.arange(1, 10, dtype=np.float64) * 0.1


def _inputs(z, q):
    z = np.asarray(z, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if z.ndim != 3 or not z.size or q.shape != z.shape[:2]+(P, 9):
        raise ValueError("Expected z [N,K,D] and q [N,K,16,9]")
    if not np.isfinite(z).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite features or forecasts")
    if np.any(q[..., 1:] < q[..., :-1]):
        raise ValueError("Expected ordered deciles from B")
    return z, q


def _shift(z, theta):
    return z @ theta[:-1] + theta[-1]


def predict(z, q, theta):
    """Apply exactly one learned arm to frozen B. No label or mask required."""
    z, q = _inputs(z, q)
    a = np.asarray(theta, dtype=np.float64)
    if a.shape != (z.shape[-1]+1, P) or not np.isfinite(a).all():
        raise ValueError("Invalid readout")
    out = q + _shift(z, a)[..., None]
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite forecast")
    return out


def _labels(y, w, shape):
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if y.shape != shape or w.shape != shape:
        raise ValueError("Expected y and w [N,K,16]")
    if (not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0
            or not np.isfinite(y[w > 0]).all()):
        raise ValueError("Invalid position weights or observed labels")
    return np.where(w > 0, y, 0.), w/w.sum()


def _objective(z, q, y, w, theta, median_only):
    """Mean pinball, with the midpoint subgradient at ties in both arms."""
    base = q[..., 4:5] if median_only else q
    tau = TAU[4:5] if median_only else TAU
    err = (y - _shift(z, theta))[..., None] - base
    loss = np.sum(w*np.maximum(tau*err, (tau-1.)*err).mean(axis=-1))
    # d/d forecast of rho_tau(y-forecast); same shift for every quantile.
    score = (0.5 - 0.5*np.sign(err) - tau).mean(axis=-1) * w
    grad = np.empty_like(theta)
    grad[:-1] = z.reshape(-1, z.shape[-1]).T @ score.reshape(-1, P)
    grad[-1] = score.sum(axis=(0, 1))
    return float(loss), grad


class PairedReadout:
    """A = nine-decile control, M = median-only candidate. B stays frozen."""
    def __init__(self, d=192, steps=1024, peak_lr=1e-4):
        if d < 1 or steps < 1 or not np.isfinite(peak_lr) or peak_lr <= 0:
            raise ValueError("Invalid dimensions or optimization schedule")
        self.steps = int(steps)
        self.peak_lr = float(peak_lr)
        self.updates = 0
        self.theta = np.zeros((2, d+1, P), dtype=np.float64)
        self.first = np.zeros_like(self.theta)
        self.second = np.zeros_like(self.theta)

    def step(self, z, q, y, w, *, source):
        """Supply independently generated synthetic episodes only."""
        if source != "synthetic":
            raise ValueError("Synthetic training only; caller verifies provenance")
        if self.updates >= self.steps:
            raise RuntimeError("Planned training complete")
        z, q = _inputs(z, q)
        if z.shape[-1]+1 != self.theta.shape[1]:
            raise ValueError("Feature dimension differs from model")
        y, w = _labels(y, w, q.shape[:-1])
        results = [_objective(z, q, y, w, self.theta[j], bool(j)) for j in (0, 1)]
        g = np.stack([p[1] for p in results])
        if not np.isfinite(g).all() or not np.isfinite([p[0] for p in results]).all():
            raise FloatingPointError("Nonfinite objective or gradient")
        self.updates += 1
        t = self.updates
        # Adam, same schedule and no weight decay for either output.
        lr = self.peak_lr*(.55+.45*np.cos(np.pi*(t-1)/max(1,self.steps-1)))
        self.first = .9*self.first+.1*g
        self.second = .999*self.second+.001*g*g
        self.theta -= lr*(self.first/(1-.9**t))/(np.sqrt(self.second/(1-.999**t))+1e-8)
        if not np.isfinite(self.theta).all():
            raise FloatingPointError("Nonfinite readout")
        return {"A_pinball9": results[0][0], "M_pinball50": results[1][0]}

    def final(self):
        if self.updates != self.steps:
            raise RuntimeError("Only the planned final weights can be exported")
        return {"A": self.theta[0].copy(), "M": self.theta[1].copy()}


def log_attribution(baseline_parts, candidate_parts):
    """Exact signed decomposition by config and lead group, evaluation only.

    Each input [config, group] must SUM across columns to the evaluated MASE
    of that config. Use raw MASE in both, or the same seasonal-naive normalizer
    in both. Never average each group separately. Rows must be aligned.
    Result.sum() = log(GM(candidate)/GM(baseline)); positive means worse.
    """
    x, y = (np.asarray(v, dtype=float) for v in (baseline_parts, candidate_parts))
    if (x.ndim != 2 or not x.size or x.shape != y.shape
            or not all(np.isfinite(a).all() and (a >= 0).all() for a in (x,y))):
        raise ValueError("Use matching nonnegative [configs, lead groups] sums")
    a, b = x.sum(1), y.sum(1)
    if (a <= 0).any() or (b <= 0).any():
        raise ValueError("Inspect zero scores, do not add an epsilon")
    gap = np.log(b)-np.log(a)
    near = abs(b-a) < 1e-8*np.minimum(a,b)
    factor = np.divide(gap,b-a,out=2./(a+b),where=~near)
    parts = (y-x) * factor[:,None] / len(x)
    np.testing.assert_allclose(parts.sum(1)*len(x),gap,rtol=1e-8,atol=1e-12)
    return parts


def _test():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(5, 3, 4))
    q = np.sort(rng.normal(size=(5, 3, P, 9)),axis=-1)
    y = rng.normal(size=q.shape[:-1])
    w = rng.random(size=y.shape)
    w[:, -1, 5:] = 0
    y[w == 0] = np.nan
    pair = PairedReadout(d=4,steps=8)
    np.testing.assert_array_equal(predict(z,q,pair.theta[0]),q)
    # Both losses independently checked with central finite differences.
    yy, ww = _labels(y,w,y.shape)
    th = rng.normal(scale=.02,size=(5, P))
    for med in (False, True):
        def value(m):
            return _objective(z,q,yy,ww,m,med)
        _, g = value(th)
        for index in np.ndindex(th.shape):
            e = np.zeros_like(th)
            e[index] = 1e-7
            numerical = (value(th+e)[0]-value(th-e)[0])/2e-7
            np.testing.assert_allclose(g[index],numerical,rtol=1e-5,atol=2e-8)
    # Missing targets must never change either update. Swapping the numeric
    # placeholders at masked points is a direct leakage test for the loss.
    other = PairedReadout(d=4,steps=8)
    for _ in range(8):
        pair.step(z,q,y,w,source="synthetic")
        other.step(z,q,np.where(w > 0,y,1e6),w,source="synthetic")
    np.testing.assert_array_equal(pair.theta,other.theta)
    for theta in pair.final().values():
        out = predict(z,q,theta)
        np.testing.assert_allclose(np.diff(out,axis=-1),np.diff(q,axis=-1),atol=1e-14)
        assert (np.diff(out,axis=-1)>=0).all()
    x = rng.lognormal(size=(96,4))
    r = rng.lognormal(size=x.shape)
    r[0] = x[0, ::-1]
    parts = log_attribution(x,r)
    np.testing.assert_allclose(parts.sum(),np.log(r.sum(1)/x.sum(1)).mean(),atol=1e-12)
    print("OK: 160 derivatives, initialization, masks, quantile widths, log attribution.")
    print("Synthetic tests only. No project checkpoints, GPU or benchmark used.")


if __name__ == "__main__":
    _test()
