"""Cycle 19 shared code: frozen B parts (head features z and model-space quantiles), inverse
transforms, and a three-system predictor (B, A, M) sharing one B pass.

parts() replicates Forecaster.forecast_series line for line up to the anchored quantiles and stops
before the inverse transform; check_parts() verifies it against B's own forecast_series.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
from tsfm.benchmarks.predictor import context_episode  # noqa: E402
from tsfm.data import Role, collate_episodes  # noqa: E402
from tsfm.models.forecaster import ASINH_CLAMP, last_observed, series_stats  # noqa: E402
from tsfm.models.layers import forecast_origin  # noqa: E402
from tsfm.training import split_batch, to_torch  # noqa: E402

CKPT = {"B0": "runs/c11/c11_B_s0/last.pt", "B1": "runs/c11/c11_B_s1/last.pt"}
MAX_CONTEXT = 4096
FULL = 1024
DEVICE = os.environ.get("C19_DEVICE", "cpu")


def load_b(run: str):
    from tsfm.training.trainer import load_model

    torch.set_grad_enabled(False)
    model = load_model(str(ROOT / CKPT[run]), DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def state_hash(model) -> str:
    import hashlib

    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def series_inputs(inputs):
    """Same extraction as SeriesForecaster.forward (univariate target channel)."""
    origin = forecast_origin(inputs["padding_mask"], inputs["lengths"])
    targets = inputs["channel_roles"] == Role.TARGET
    x = inputs["input_values"][..., :origin][targets]
    observed = inputs["input_mask"][..., :origin][targets]
    real = inputs["padding_mask"][..., :origin][targets]
    return x, observed, real, targets


def parts(model, x, observed, real, horizon=FULL, keep_raw=False):
    """-> z_hat [N,K,D], q model space [N,K*16,9] (anchored), loc, scale (inner stats)."""
    cfg = model.cfg
    p = cfg.patch_size
    loc, scale = series_stats(x, observed & real, model.norm_kind)
    x = model.to_model_space(x, loc, scale)
    tokens, key_mask = model._history_tokens(x, observed, real)
    N, P = key_mask.shape
    K = min(-(-horizon // p), model.max_queries)
    positions = torch.arange(P + K, device=x.device) - (P - 1)
    h = model.encoder(tokens, positions[:P], key_mask)
    queries = (model.query + model.query_pos[:K]).to(h.dtype).expand(N, K, -1)
    z = torch.cat([model.enc_norm(h), queries], 1)
    mask = torch.cat([key_mask, key_mask.new_ones(N, K)], 1)
    for block in model.predictor:
        z = block(z, positions, mask)
    z_hat = model.pred_norm(z[:, P:])
    raw = model.head(z_hat).view(N, K * p, model.n_outputs)
    if cfg.anchor_mix or not cfg.anchor_last:
        raise NotImplementedError("B uses anchor_last only")
    anchor = last_observed(x, observed & real)
    q = build_q(model, raw, anchor)
    out = (z_hat, q, loc, scale)
    return out + (raw, anchor) if keep_raw else out


def build_q(model, raw, anchor):
    """Same as forecast_series: anchored median, then cumulative softplus widths on each side."""
    m = model.median_index
    median = raw[..., m] + anchor[:, None].to(raw.dtype)
    lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)
    upper = median[..., None] + F.softplus(raw[..., m + 1:]).cumsum(-1)
    return torch.cat([lower.flip(-1), median[..., None], upper], -1)


def inverse_inner(model, q, loc, scale):
    u = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP)) if model.norm_asinh else q
    return u * scale[:, None, None].to(u.dtype) + loc[:, None, None].to(u.dtype)


def apply_theta(z, q, theta):
    """Torch fp32 version of cycle19.predict: q + (z W + b) on all 9 quantiles."""
    if theta is None:
        return q
    t = torch.as_tensor(theta, dtype=z.dtype, device=z.device)
    shift = (z @ t[:-1] + t[-1]).reshape(z.shape[0], -1)  # [N, K*16]
    return q + shift[..., None]


def make_inputs(contexts, horizon):
    eps = [context_episode(c, horizon, MAX_CONTEXT) for c in contexts]
    return split_batch(to_torch(collate_episodes(eps, pad_to_multiple=32), DEVICE))[0]


def predict_systems(model, contexts, pl, thetas: dict, batch_size=256, check=False):
    """Symmetrized forecasts in original units for each system (theta None = B), one B pass per
    batch for all systems. Returns {name: (point [n,pl], quantiles [n,pl,9])} float32."""
    n = len(contexts)
    out = {k: (np.zeros((n, pl), np.float32), np.zeros((n, pl, 9), np.float32)) for k in thetas}
    order = np.argsort([min(len(c), MAX_CONTEXT) for c in contexts], kind="stable")
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        ctx = [contexts[i] for i in idx]
        ctx = ctx + [-np.asarray(c, np.float32) for c in ctx]
        inputs = make_inputs(ctx, pl)
        x, observed, real, targets = series_inputs(inputs)
        horizon = max(pl, FULL)
        z, q, loc, scale = parts(model, x, observed, real, horizon)
        stats = inputs["scaling_stats"][targets]  # [2n, 2]
        if check and start == 0:  # first batch only (it costs one more B pass)
            ref = model.forecast_series(x, observed, real, horizon)
            got = inverse_inner(model, q, loc, scale)
            if not torch.equal(ref, got):
                raise AssertionError("parts() does not reproduce forecast_series")
        k = len(idx)
        for name, theta in thetas.items():
            qq = inverse_inner(model, apply_theta(z, q, theta), loc, scale)[:, :pl, :].float()
            qq = qq * stats[:, 1, None, None] + stats[:, 0, None, None]
            qq = qq.cpu().numpy()
            sym = 0.5 * (qq[:k] - qq[k:, :, ::-1])
            out[name][0][idx] = sym[..., 4]
            out[name][1][idx] = sym
    return out
