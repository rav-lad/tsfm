"""Cycle 17. Learn a patchwise seasonal weight while keeping B and its selector frozen.

NumPy only. All predictions and templates are in original units after symmetrization.
Call features() once per fixed-H batch. The template must come from the LOCAL,
corrected cycle 16 code. Never infer eligibility from the future or from the
difference between two forecasts (that loses information on exactly equal values).
No data files are opened and no model or checkpoint is downloaded here.

The offline diagnostic returns losses only. Do not use dev labels for training.
Run 'python3 cycle17.py' for small, deterministic synthetic self-tests.
"""
import numpy as np

P = 16
D = 10
WIDTH = 16

def _matrix(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not a.size:
        raise ValueError("Expected a nonempty [batch, horizon] matrix")
    return a

def _patch(x):
    return np.pad(x, ((0, 0), (0, -x.shape[1] % P))).reshape(len(x), -1, P)

def _div(x, y):
    return np.divide(x, y, out=np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y))), where=y > 0)

def _gap(m, template):
    t = _matrix(template)
    if t.shape != m.shape or np.isinf(t).any() or not np.isfinite(m).all():
        raise ValueError("Use finite medians and NaN for unavailable template values")
    ok = np.isfinite(t)
    return np.where(ok, t-m, 0.0), ok

def _quantiles(q):
    q = np.asarray(q, dtype=np.float64)
    if (q.ndim != 3 or not q.size or q.shape[-1] != 9 or q.shape[1] > 1024
            or not np.isfinite(q).all() or np.any(np.diff(q, axis=-1) < 0)):
        raise ValueError("Expected finite, sorted [batch,H,9] quantiles of B")
    return q

def features(q, template, gains, lag, span):
    """Compute sign-invariant features with no access to future observations.

    q: raw frozen B quantiles [N,H,9]. template: selected cycle median [N,H],
    NaN where unavailable and for all rows rejected by the fixed selector.
    gains: [N,2] on the selected period, oldest first. For each past block use
    (sum_abs_B - sum_abs_C16) / (sum_abs_B + sum_abs_C16), zero if rejected.
    lag: [N] selected period in steps, 0 if rejected. span: [N] available
    history length in steps, excluding left padding. Return [N,ceil(H/16),10].
    """
    q = _quantiles(q)
    m = q[:, :, 4]
    n, h = m.shape
    d, ok = _gap(m, template)
    g = np.asarray(gains, dtype=np.float64)
    p, c = [np.asarray(a, dtype=np.float64) for a in (lag, span)]
    if g.shape != (n,2) or p.shape != (n,) or c.shape != (n,):
        raise ValueError("Invalid selector metadata shapes")
    if (not np.isfinite(g).all() or (g < 0).any() or (g > 1).any()
            or not np.isfinite(p).all() or not np.isfinite(c).all()
            or (p < 0).any() or (c < p).any() or ((p == 0) & ok.any(axis=1)).any()):
        raise ValueError("Invalid selector values or template on a rejected row")
    mask = _patch(ok.astype(float))
    count = mask.sum(axis=2)
    def avg(a):
        return _div((a*mask).sum(axis=2), count)
    dm = _patch(d)
    mb = _patch(m)
    st = mb + dm
    mc = (mb - avg(mb)[:,:,None])*mask
    sc = (st - avg(st)[:,:,None])*mask
    sn, mn = np.linalg.norm(sc,axis=2), np.linalg.norm(mc,axis=2)
    abs_d = avg(abs(dm))
    width = avg(_patch(q[:, :, 8]-q[:, :, 0]))
    start = np.arange(0, h, P)[None, :]
    size = np.minimum(h-start, P)
    mid = start+(size+1)/2
    z = np.stack(np.broadcast_arrays(
        g[:,0,None], g[:,1,None], np.minimum(_div(c,p)/4,1)[:,None],
        mid/h, np.log1p(mid)/np.log1p(1024), count/size,
        _div(abs_d, abs_d+width), _div(abs(avg(dm)), abs_d),
        _div(sn-mn,sn+mn), _div((mc*sc).sum(axis=2),sn*mn)),axis=2)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite seasonal features")
    return z

def _forward(z, weights):
    a,b,v,u = weights
    hidden = np.tanh(z@a+b)
    logits = (hidden@v + u)[...,0]
    # sigmoid(logit(0.25) + logits), giving exactly 0.25 for logits=0.
    return hidden, 1/(1+3*np.exp(-np.clip(logits,-60,60)))

def predict(q, template, z, weights=None):
    """No labels. weights=None reproduces the fixed 25 percent control."""
    q = _quantiles(q)
    d, _ = _gap(q[:,:,4], template)
    if np.shape(z) != (len(q),(q.shape[1]+P-1)//P,D):
        raise ValueError("Expected the features of this exact batch")
    a = np.full(z.shape[:2],.25) if weights is None else _forward(z,weights)[1]
    delta = np.repeat(a,P,axis=1)[:,:d.shape[1]]*d
    result = q+delta[:,:,None]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite prediction")
    return result

def _init(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0,D**-.5,(D,WIDTH)), np.zeros(WIDTH),
            np.zeros((WIDTH,1)), np.zeros(1)]

def synthetic_batch(z, median, template, target, scale):
    """Training data only. Use B's positive context std, including its floor.
    Remove patches with no possible gradient. Each episode's loss is averaged
    over all observed target steps, including points with zero displacement.
    Return compact arrays. For many batches, concatenate each slot along axis 0.
    """
    m, y = _matrix(median), _matrix(target)
    d, _ = _gap(m, template)
    s = np.asarray(scale,dtype=float)
    if (s.shape != (len(m),) or (s<=0).any() or not np.isfinite(s).all()
            or y.shape != m.shape or np.isinf(y).any() or z.shape != (*_patch(m).shape[:2],D)):
        raise ValueError("Invalid shapes, targets, or normalization scale")
    ok = np.isfinite(y)
    r = _patch(np.where(ok,y-m,0)/s[:,None])
    d = _patch(np.where(ok,d,0)/s[:,None])
    active = (d!=0).any(axis=2)
    w = np.broadcast_to(1/np.maximum(1,ok.sum(axis=1,keepdims=True)),active.shape)
    return tuple(v[active].astype(np.float32) for v in (z,r,d,w))

def _loss_grad(weights,z,r,d,w):
    hidden, a = _forward(z,weights)
    err = a[:,None]*d-r
    loss = (np.abs(err).sum(axis=1)*w).mean()
    da = (np.sign(err)*d).sum(axis=1)*w/len(w)
    dl = (da*a*(1-a))[:,None]
    dh = (dl@weights[2].T)*(1-hidden**2)
    return loss, [z.T@dh, dh.sum(axis=0), hidden.T@dl, dl.sum(axis=0)]

def fit_synthetic(data,seed,*,source):
    """Offline Adam. The caller must ensure provenance. No early stopping on dev."""
    if source != "synthetic":
        raise ValueError("This experiment is synthetic-only")
    z,r,d,w = data
    n = len(z)
    if (not n or z.shape != (n,D) or r.shape != (n,P) or d.shape != (n,P)
            or w.shape != (n,) or not all(np.isfinite(v).all() for v in data)
            or (w<=0).any()):
        raise ValueError("Invalid or empty synthetic patch data")
    params = _init(seed)
    first,second = [[np.zeros_like(t) for t in params] for _ in range(2)]
    rng = np.random.default_rng(seed)
    step=0
    for _ in range(8):
        order = rng.permutation(n)
        for start in range(0,n,512):
            ix = order[start:start+512]
            _,grads = _loss_grad(params,*(arr[ix].astype(float) for arr in data))
            step += 1
            for t,mt,vt,gt in zip(params,first,second,grads):
                mt *= .9
                mt += .1*gt
                vt *= .999
                vt += .001*gt**2
                t -= .003*(mt/(1-.9**step))/(np.sqrt(vt/(1-.999**step))+1e-8)
    if not all(np.isfinite(v).all() for v in params):
        raise FloatingPointError("Non-finite gate weights")
    return params

def offline_sae_bound(median, template, target):
    """Diagnostic only, NEVER a forecast. Return [N,2] sums of absolute errors
    per window for C16 and an ideal weight per patch in [0,1], respectively.
    Caller MUST apply original per-window scales, observation counts, masks,
    config and Seasonal Naive denominators. NaN = ignored observation.
    Requires equal weight within each window over its observed target steps.
    """
    m,y = _matrix(median),_matrix(target)
    d,_ = _gap(m,template)
    if m.shape != y.shape or np.isinf(y).any():
        raise ValueError("Invalid target shape or missing values")
    ok = np.isfinite(y)
    r = _patch(np.where(ok,y-m,0))
    d = _patch(np.where(ok,d,0))
    # argmin sum |r_i-a*d_i|: weighted median of r_i/d_i, then project.
    # Project the ratios before sorting to limit the range of extreme outliers.
    with np.errstate(over="ignore"):
        t = np.divide(r,d,out=np.zeros_like(r),where=d!=0).clip(0,1)
    order = np.argsort(t,axis=-1)
    cum = np.cumsum(np.take_along_axis(abs(d),order,axis=-1),axis=-1)
    idx = np.argmax(cum>=.5*cum[:,:,-1:],axis=-1,keepdims=True)
    a = np.take_along_axis(np.take_along_axis(t,order,axis=-1),idx,axis=-1)
    control = np.abs(r-.25*d).sum(axis=(1,2))
    bound = np.abs(r-a*d).sum(axis=(1,2))
    if not np.all(bound <= control+1e-10*np.maximum(1.,control)):
        raise ArithmeticError("Invalid lower bound")
    return np.column_stack([control,bound])

if __name__ == "__main__":
    rng = np.random.default_rng(19)
    n,h = 640,31
    m = rng.normal(size=(n,h))
    q = m[:,:,None]+np.arange(-4,5)*.2
    t = m+rng.normal(size=m.shape)
    t[::11] = np.nan
    t[::3,3] = np.nan
    past = rng.uniform(.01,.45,(n,2))
    p = np.full(n,24)
    p[::11]=0
    past[::11]=0
    c = np.full(n,1024)
    z = features(q,t,past,p,c)
    y = m+.6*np.nan_to_num(t-m)
    y[::7,9] = np.nan
    data = synthetic_batch(z,m,t,y,np.ones(n))
    init = _init(3)
    assert sum(v.size for v in init)==193
    ref = predict(q,t,z)
    np.testing.assert_array_equal(ref, predict(q,t,z,init))
    np.testing.assert_allclose(ref[:,:,4], m+.25*np.nan_to_num(t-m))
    model = fit_synthetic(data,3,source="synthetic")
    forecast = predict(q,t,z,model)
    np.testing.assert_array_equal(forecast[::11],q[::11])
    np.testing.assert_allclose(np.diff(forecast,axis=2),np.diff(q,axis=2))
    np.testing.assert_allclose(z,features(-q[:,:,::-1],-t,past,p,c),atol=1e-12)
    assert np.nanmean(abs(y-forecast[:,:,4])) < np.nanmean(abs(y-ref[:,:,4]))
    result = offline_sae_bound(m,t,y)
    np.testing.assert_allclose(result[:,0],np.nansum(abs(y-ref[:,:,4]),axis=1))
    np.testing.assert_allclose(result[:,1],0,atol=1e-12)
    print("OK - simulated checks only. No GIFT data, real checkpoints or GPU.")
