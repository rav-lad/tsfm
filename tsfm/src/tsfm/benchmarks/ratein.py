"""Parameter-free Multi-Rate + Multi-Context Causal Backtest Predictor (RateIN-style).

Inspired by TimeSSM's RateIN inference layer (0 extra parameters, 0 retraining, 100% strictly
per-series and leak-free — uses ONLY each series' own historical context):

1. Generates origin-anchored candidate views tailored to each series' length L and horizon H:
   - ``base``    : full context up to ``max_context`` at native stride 1
   - ``ctx_mid`` : truncated medium context (1024) for mild non-stationarity
   - ``ctx_short``: truncated recent context (384) for sharp regime / weather shifts
   - ``dec2_blk``: origin-anchored 2x block-averaged downsampling (sees 2 * max_context = 16K!)
   - ``dec4_blk``: origin-anchored 4x block-averaged downsampling (sees 4 * max_context = 32K!)
   - ``up2``     : origin-anchored 2x linear upsampling for short low-frequency series (H <= 48)
2. Evaluates all eligible views on ``n_bt_windows`` (default 2) non-overlapping causal backtest
   windows held out from the tail of each series' OWN history.
3. Blends the 9-quantile forecasts per series with scale-invariant softmax weights (with a
   stability prior ``base_bonus`` favoring the native full-context view). Convex combinations
   strictly preserve quantile monotonicity and non-negativity.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np

from .gift_eval import QUANTILES

ViewSpec = tuple[str, int]


def _call_base(
    base_pred: Callable,
    contexts: list[np.ndarray],
    pl: int,
    seasonality: int,
    item_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if item_ids is not None and getattr(base_pred, "accepts_item_ids", False):
        res = base_pred(contexts, pl, seasonality, item_ids=item_ids)
    else:
        res = base_pred(contexts, pl, seasonality)
    if isinstance(res, tuple):
        return res[0], res[1]
    # Point-only fallback: broadcast point forecast to all 9 quantiles
    q = np.repeat(res[:, :, None], len(QUANTILES), axis=-1)
    return res, q


def _anchored_block_decimate(
    base_pred: Callable,
    contexts: list[np.ndarray],
    pl: int,
    stride: int,
    seasonality: int,
    item_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Origin-anchored block-averaged downsampling (stride s).
    Every series' last history block ends strictly at index L - 1; future block predictions are
    smoothly interpolated per quantile from the exact last observed anchor at t = -1."""
    sub_ctxs: list[np.ndarray] = []
    anchors: list[float] = []
    for c in contexts:
        arr = np.asarray(c, np.float32)
        L = len(arr)
        fin = arr[np.isfinite(arr)]
        anchors.append(float(fin[-1]) if fin.size else 0.0)
        n_blk = max(1, L // stride)
        tail = arr[L - n_blk * stride :].reshape(n_blk, stride)
        f = np.isfinite(tail)
        cnt = f.sum(axis=1)
        tot = np.where(f, tail, 0.0).sum(axis=1)
        sub_ctxs.append(np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32))

    sub_pl = (pl + stride - 1) // stride + 1
    sub_seas = max(1, seasonality // stride) if seasonality > 1 and seasonality % stride == 0 else 1
    _, q_sub = _call_base(base_pred, sub_ctxs, sub_pl, sub_seas, item_ids)

    N = len(contexts)
    Q = len(QUANTILES)
    # Block centers: last history block center at -(stride + 1) / 2,
    # k-th future block (1-indexed) center at (k - 1)*stride + (stride - 1)/2
    x_knots = np.array(
        [-(stride + 1) / 2.0] + [(k - 1) * stride + (stride - 1) / 2.0 for k in range(1, sub_pl + 1)],
        dtype=np.float64,
    )
    t_eval = np.arange(pl, dtype=np.float64)
    q_out = np.empty((N, pl, Q), dtype=np.float32)
    for i in range(N):
        a = anchors[i]
        for qi in range(Q):
            y_knots = np.concatenate([[a], q_sub[i, :, qi].astype(np.float64)])
            q_out[i, :, qi] = np.interp(t_eval, x_knots, y_knots).astype(np.float32)
    return q_out[:, :, 4], q_out


def _anchored_upsample_2x(
    base_pred: Callable,
    contexts: list[np.ndarray],
    pl: int,
    seasonality: int,
    item_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Origin-anchored 2x linear upsampling: inserts NaN-safe midpoints while keeping original
    observations at even indices (ending at x[L - 1]), forecasts 2*pl steps, takes odd steps [1::2]."""
    up_ctxs: list[np.ndarray] = []
    for c in contexts:
        arr = np.asarray(c, np.float32)
        L = len(arr)
        if L < 2:
            up_ctxs.append(arr)
            continue
        left, right = arr[:-1], arr[1:]
        lf, rf = np.isfinite(left), np.isfinite(right)
        mid = np.where(lf & rf, 0.5 * (left + right), np.where(lf, left, np.where(rf, right, np.nan)))
        out = np.empty(2 * L - 1, dtype=np.float32)
        out[0::2] = arr
        out[1::2] = mid
        up_ctxs.append(out)
    med_u, q_u = _call_base(base_pred, up_ctxs, 2 * pl, seasonality * 2, item_ids)
    return med_u[:, 1 : 2 * pl : 2], q_u[:, 1 : 2 * pl : 2, :]


def _eval_view(
    base_pred: Callable,
    contexts: list[np.ndarray],
    pl: int,
    view: ViewSpec,
    seasonality: int,
    item_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    kind, val = view
    if kind == "ctx":
        trimmed = [np.asarray(c, np.float32)[-val:] for c in contexts]
        return _call_base(base_pred, trimmed, pl, seasonality, item_ids)
    if kind == "dec_blk":
        return _anchored_block_decimate(base_pred, contexts, pl, stride=val, seasonality=seasonality, item_ids=item_ids)
    if kind == "up2":
        return _anchored_upsample_2x(base_pred, contexts, pl, seasonality=seasonality, item_ids=item_ids)
    raise ValueError(f"Unknown RateIN view: {view}")


def _pinball_per_series(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean 9-quantile pinball loss per series [N], returning +inf if < 2 finite target points."""
    fin = np.isfinite(y)
    err = y[:, :, None] - q
    taus = QUANTILES[None, None, :]
    pb = np.maximum(taus * err, (taus - 1.0) * err)
    pb = np.where(fin[:, :, None], pb, 0.0)
    cnt = fin.sum(axis=1)
    out = np.where(cnt >= 2, pb.sum(axis=(1, 2)) / (np.maximum(cnt, 1) * len(QUANTILES)), np.inf)
    return out.astype(np.float64)


def _eligible_for_view(L: int, pl: int, view: ViewSpec) -> bool:
    kind, val = view
    if kind == "ctx":
        return L > int(val * 1.25)
    if kind == "dec_blk":
        return L >= max(64 * val, 128) and pl >= max(8, 4 * val)
    if kind == "up2":
        return pl <= 48 and L <= 1500 and L >= 16
    return False


def ratein_predictor(
    base_pred: Callable,
    max_context: int = 8192,
    tau: float = 0.08,
    base_bonus: float = 0.05,
    n_bt_windows: int = 2,
    clip_nonnegative: bool = True,
) -> Callable:
    """Wrap any quantile ``model_predictor`` with strictly per-series causal multi-rate backtesting."""
    candidate_views: list[ViewSpec] = [
        ("ctx", max_context),
        ("ctx", 1024),
        ("ctx", 384),
        ("dec_blk", 2),
        ("dec_blk", 4),
        ("up2", 2),
    ]
    # Remove any ctx view >= max_context (except index 0 = base)
    candidate_views = [candidate_views[0]] + [
        v for v in candidate_views[1:] if not (v[0] == "ctx" and v[1] >= max_context)
    ]

    def predict(
        contexts: list[np.ndarray],
        prediction_length: int,
        seasonality: int,
        item_ids: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        N = len(contexts)
        pl = prediction_length
        V = len(candidate_views)
        Q = len(QUANTILES)
        lens = np.array([len(c) for c in contexts], dtype=np.int64)

        # 1) Always compute base view (index 0) for all series
        _, q_base = _eval_view(base_pred, contexts, pl, candidate_views[0], seasonality, item_ids)
        q_all = np.zeros((V, N, pl, Q), dtype=np.float32)
        q_all[0] = q_base
        view_present = np.zeros((V, N), dtype=bool)
        view_present[0] = True

        # Compute each secondary view ONLY on eligible series (batched cleanly!)
        for vi in range(1, V):
            vspec = candidate_views[vi]
            idxs = [i for i in range(N) if _eligible_for_view(int(lens[i]), pl, vspec)]
            if not idxs:
                continue
            sub_ctxs = [contexts[i] for i in idxs]
            sub_iids = [item_ids[i] for i in idxs] if item_ids is not None else None
            _, qv = _eval_view(base_pred, sub_ctxs, pl, vspec, seasonality, sub_iids)
            q_all[vi, idxs] = qv
            view_present[vi, idxs] = True

        # 2) Causal backtest on each series' OWN tail history (strictly zero future leakage!)
        bt_errs = np.full((V, N), np.inf, dtype=np.float64)
        # Group series that have >= 1 secondary view by (bt_h, actual_n_windows) for fast GPU batching
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in range(N):
            if int(view_present[:, i].sum()) <= 1:
                continue
            L = int(lens[i])
            bt_h = min(pl, max(8, L // 6))
            nw = 0
            for k in range(n_bt_windows, 0, -1):
                if L - k * bt_h >= 48:
                    nw = k
                    break
            if nw > 0:
                groups[(bt_h, nw)].append(i)

        for (bt_h, nw), grp_idxs in groups.items():
            # Initialize accumulator for views evaluated across all nw windows
            err_sum = np.zeros((V, len(grp_idxs)), dtype=np.float64)
            ok_cnt = np.zeros((V, len(grp_idxs)), dtype=np.int32)
            for w_idx in range(1, nw + 1):
                end_cut = w_idx * bt_h
                bt_ctxs = [contexts[i][:-end_cut] for i in grp_idxs]
                bt_labs = np.stack([contexts[i][-end_cut : len(contexts[i]) - end_cut + bt_h] for i in grp_idxs], axis=0)
                bt_iids = [item_ids[i] for i in grp_idxs] if item_ids is not None else None

                # Base view backtest
                _, bq0 = _eval_view(base_pred, bt_ctxs, bt_h, candidate_views[0], seasonality, bt_iids)
                e0 = _pinball_per_series(bq0, bt_labs)
                fin0 = np.isfinite(e0)
                err_sum[0] = np.where(fin0, err_sum[0] + e0, err_sum[0])
                ok_cnt[0] += fin0.astype(np.int32)

                # Secondary views backtest (only on series eligible both for future and bt_ctx length)
                for vi in range(1, V):
                    vspec = candidate_views[vi]
                    sub_pos = []
                    for pos, i in enumerate(grp_idxs):
                        if not view_present[vi, i]:
                            continue
                        bt_L = len(bt_ctxs[pos])
                        if vspec[0] == "dec_blk" and bt_L < 48 * vspec[1]:
                            continue
                        if vspec[0] == "ctx" and bt_L <= int(vspec[1] * 1.1):
                            continue
                        sub_pos.append(pos)
                    if not sub_pos:
                        continue
                    s_ctxs = [bt_ctxs[pos] for pos in sub_pos]
                    s_labs = bt_labs[sub_pos]
                    s_iids = [bt_iids[pos] for pos in sub_pos] if bt_iids is not None else None
                    _, bqv = _eval_view(base_pred, s_ctxs, bt_h, vspec, seasonality, s_iids)
                    ev = _pinball_per_series(bqv, s_labs)
                    for k_pos, pos in enumerate(sub_pos):
                        if np.isfinite(ev[k_pos]):
                            err_sum[vi, pos] += ev[k_pos]
                            ok_cnt[vi, pos] += 1

            for vi in range(V):
                for pos, i in enumerate(grp_idxs):
                    if ok_cnt[vi, pos] == nw:
                        bt_errs[vi, i] = err_sum[vi, pos] / nw

        # 3) Per-series scale-invariant softmax quantile blending (strictly batch-independent!)
        q_mix = q_base.copy()
        for i in range(N):
            e = bt_errs[:, i]
            if not np.isfinite(e[0]):
                continue
            valid_v = np.isfinite(e) & view_present[:, i]
            if int(valid_v.sum()) <= 1:
                continue
            e_base = max(float(e[0]), 1e-8)
            rel = np.where(valid_v, (e - e_base) / e_base, 1e9)
            rel[0] -= base_bonus
            logits = np.where(valid_v, np.clip(-rel / max(tau, 1e-4), -30.0, 30.0), -1e9)
            logits -= logits.max()
            w = np.where(valid_v, np.exp(logits), 0.0)
            w_sum = float(w.sum())
            if w_sum > 0:
                w /= w_sum
                q_mix[i] = (w[:, None, None].astype(np.float32) * q_all[:, i]).sum(axis=0)

        if clip_nonnegative:
            for i, c in enumerate(contexts):
                h = np.asarray(c, np.float32)[-max_context:]
                obs = h[np.isfinite(h)]
                if obs.size > 0 and float(obs.min()) >= 0.0:
                    np.maximum(q_mix[i], 0.0, out=q_mix[i])

        return q_mix[:, :, 4], q_mix

    if getattr(base_pred, "accepts_item_ids", False):
        predict.accepts_item_ids = True  # type: ignore[attr-defined]
    return predict
