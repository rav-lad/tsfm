"""Wrap a trained model as a benchmark predictor (raw contexts -> raw forecasts).

Each context goes through the training pipeline: last ``max_context`` points,
``Episode`` with NaN = not observed, ``collate_episodes`` (median/MAD on the
visible history, left padding to whole patches), model forward with
``horizon = prediction_length`` (rollout beyond ``max_horizon``), denormalize.
The predictor returns ``(median, quantiles)``; the model's levels must be the
GIFT-Eval ones (``tsfm.models.QUANTILES``), so no interpolation is involved.

``symmetric=True`` (Timestral / TempoPFN symmetric averaging) also forecasts the
negated series in the same batch and averages the reflected forecast with the
original one: ``q_tau = (q_tau(x) - q_{1-tau}(-x)) / 2``. Levels are symmetric
around 0.5, so the median stays the middle quantile. On the V1 model it moved
GIFT-Eval rel. MASE from 0.966 to 0.927 (WQL 0.660 -> 0.651).

``context_ensemble=(256, 1024, 2048)`` forecasts with each context length (last
``n`` points) and averages the forecasts, quantile by quantile; it replaces
``max_context``.

``full_horizon=True`` always asks the model for at least ``max_horizon`` steps and
keeps the first ``prediction_length``. The forecaster attends jointly over
history and ceil(horizon / patch) future queries, and in training the batch's
longest horizon (1024 in ~all batches) sets the number of queries: asking for 48
steps puts the model off its training regime (``scripts/probe_horizon.py``).
"""

from __future__ import annotations

import math
import re

import numpy as np
import torch
from torch import nn

from tsfm.data import Episode, Role, collate_episodes
from tsfm.training import split_batch, to_torch
from tsfm.training.losses import denormalize

from .gift_eval import QUANTILES, Predictor, last_value_imputation

_MV_ID_RE = re.compile(r"^(.+)_dim(\d+)@(\d+)$")


def _anchor_scale(obs: np.ndarray) -> float:
    """Robust scale of finite context observations matching Toto 2.0 decode-clamp anchoring."""
    if obs.size == 0:
        return 1.0
    med = float(np.median(obs))
    mad = float(np.median(np.abs(obs - med))) * 1.4826
    std = float(np.std(obs))
    scale = max(mad, std)
    if scale > 1e-6:
        return scale
    return max(abs(med), 1.0)


def apply_decode_safety_clamp(
    contexts: list[np.ndarray],
    out: np.ndarray,
    q_out: np.ndarray | None,
    ctx_cap: int,
    mult: float,
) -> None:
    """Toto 2.0 decode safety clamp: bound real-space forecasts to [min_ctx - mult*s, max_ctx + mult*s].

    No-op on normal forecasts when ``mult=1e4``, while strictly preventing numerical explosions on
    near-constant or extreme heavy-tailed telemetry series. Preserves quantile monotonicity.
    """
    if mult <= 0.0:
        return
    for i, c in enumerate(contexts):
        h = np.asarray(c, np.float32)[-ctx_cap:]
        obs = h[np.isfinite(h)]
        if obs.size == 0:
            continue
        scale = _anchor_scale(obs)
        margin = float(mult) * scale
        lo = float(obs.min()) - margin
        hi = float(obs.max()) + margin
        np.clip(out[i], lo, hi, out=out[i])
        if q_out is not None:
            np.clip(q_out[i], lo, hi, out=q_out[i])


def detect_fft_downsample_stride(
    context: np.ndarray,
    effective_context: int,
    prediction_length: int,
    *,
    alpha: float = 2.0,
    beta: float = 4.0,
    min_periods: int = 8,
    max_stride: int = 16,
) -> int:
    """Reverso Algorithm 5 (arXiv:2602.17634) FFT auto-downsampling stride detection.

    Returns an integer stride ``k >= 1`` (``1`` means keep native resolution).
    Only triggers when:
    - raw history exceeds ``effective_context`` (so native context truncates history),
    - a single dominant periodic peak beats the 2nd peak by ``alpha``, beats DC on the
      median-centered series, and exceeds ``mean + beta * std`` of the amplitude spectrum,
    - the horizon is not tiny relative to the detected period (preserving short-horizon resolution).
    """
    arr = np.asarray(context, np.float64)
    T = len(arr)
    if T <= effective_context or T < 64 or prediction_length < 4:
        return 1
    imp = last_value_imputation(arr)
    centered = imp - float(np.median(imp))
    amp = np.abs(np.fft.rfft(centered))
    if amp.size < 4:
        return 1
    p_dc = float(amp[0])
    mu_a = float(amp.mean())
    sigma_a = float(amp.std())
    pos = amp[1:]
    if pos.size < 2:
        return 1
    best_rel = int(np.argmax(pos))
    i1 = best_rel + 1
    if i1 < 2:
        return 1
    p1 = float(pos[best_rel])
    if p1 <= 0.0:
        return 1
    if pos.size == 1:
        p2 = 0.0
    else:
        p2 = float(max(pos[:best_rel].max(initial=0.0), pos[best_rel + 1 :].max(initial=0.0)))
    if not (p1 >= alpha * p2 and p1 >= p_dc and p1 >= mu_a + beta * sigma_a):
        return 1
    period = T / float(i1)
    if prediction_length < max(4.0, 0.15 * period):
        return 1
    k = int(math.floor(min_periods * period / float(effective_context)))
    k_cap = min(max_stride, max(1, T // 32), max(1, prediction_length // 2))
    k = min(k, k_cap)
    return k if k > 1 else 1


def _downsample_context_end_aligned(context: np.ndarray, stride: int) -> np.ndarray:
    """Take every ``stride``-th point aligned to the end so ``context[-1]`` stays the forecast origin."""
    arr = np.asarray(context, np.float32)
    start = (len(arr) - 1) % stride
    return arr[start::stride]


def _upsample_forecast_linear(
    last_obs: float,
    med_ds: np.ndarray,
    q_ds: np.ndarray | None,
    stride: int,
    prediction_length: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Linearly interpolate a stride-``k`` forecast back to ``prediction_length`` native steps.

    Anchors ``t = 0`` at ``last_obs`` so step ``1..k-1`` connects smoothly from the forecast origin
    and preserves quantile non-crossing by non-negative convex interpolation weights.
    """
    h_ds = len(med_ds)
    x_knots = np.arange(0, h_ds + 1, dtype=np.float64) * float(stride)
    x_out = np.arange(1, prediction_length + 1, dtype=np.float64)
    y_med = np.r_[last_obs, med_ds.astype(np.float64)]
    med_up = np.interp(x_out, x_knots, y_med).astype(np.float32)
    if q_ds is None:
        return med_up, None
    n_q = q_ds.shape[-1]
    q_up = np.empty((prediction_length, n_q), dtype=np.float32)
    for qi in range(n_q):
        y_q = np.r_[last_obs, q_ds[:, qi].astype(np.float64)]
        q_up[:, qi] = np.interp(x_out, x_knots, y_q).astype(np.float32)
    return med_up, q_up


def _slice_calendar(cal: np.ndarray | None, L_raw: int, L: int, H: int) -> np.ndarray | None:
    if cal is None:
        return None
    arr = np.asarray(cal, np.float32)
    # cal covers [0..L_raw + H - 1]; keep last L history steps + first H future steps!
    hist_start = max(0, L_raw - L)
    hist_c = arr[hist_start:L_raw]
    if len(hist_c) < L:
        hist_c = np.vstack([np.zeros((L - len(hist_c), arr.shape[-1]), np.float32), hist_c])
    fut_c = arr[L_raw : L_raw + H]
    if len(fut_c) < H:
        fut_c = np.vstack([fut_c, np.zeros((H - len(fut_c), arr.shape[-1]), np.float32)])
    return np.vstack([hist_c, fut_c])


def context_episode(
    context: np.ndarray,
    prediction_length: int,
    max_context: int,
    calendar: np.ndarray | None = None,
) -> Episode:
    raw = np.asarray(context, np.float32)
    hist = raw[-max_context:]
    L, H = len(hist), prediction_length
    observed = np.zeros((1, L + H), bool)
    observed[0, :L] = np.isfinite(hist)
    values = np.zeros((1, L + H), np.float32)
    values[0, :L] = np.where(observed[0, :L], hist, 0.0)
    return Episode(
        values=values,
        observed_mask=observed,
        loss_mask=np.zeros((1, H), bool),
        roles=np.array([Role.TARGET], np.int8),
        context_length=L,
        prediction_length=H,
        origin=L,
        calendar_features=_slice_calendar(calendar, len(raw), L, H),
    )


def multivariate_episode(
    contexts: list[np.ndarray],
    prediction_length: int,
    max_context: int,
    calendar: np.ndarray | None = None,
) -> Episode:
    """Pack ``D`` aligned variates of identical length into a single all-TARGET Episode."""
    raw0_len = len(contexts[0])
    hists = [np.asarray(c, np.float32)[-max_context:] for c in contexts]
    D = len(hists)
    L = len(hists[0])
    if any(len(h) != L for h in hists):
        raise ValueError("all channels in a multivariate group must share the same context length")
    H = prediction_length
    hist = np.stack(hists, axis=0)  # [D, L]
    observed = np.zeros((D, L + H), bool)
    observed[:, :L] = np.isfinite(hist)
    values = np.zeros((D, L + H), np.float32)
    values[:, :L] = np.where(observed[:, :L], hist, 0.0)
    return Episode(
        values=values,
        observed_mask=observed,
        loss_mask=np.zeros((D, H), bool),
        roles=np.full(D, Role.TARGET, np.int8),
        context_length=L,
        prediction_length=H,
        origin=L,
        calendar_features=_slice_calendar(calendar, raw0_len, L, H),
    )


def covariate_episode(
    targets: list[np.ndarray],
    past_covs: list[np.ndarray],
    known_covs: list[tuple[np.ndarray, np.ndarray]],
    prediction_length: int,
    max_context: int,
    calendar: np.ndarray | None = None,
) -> Episode:
    """Pack aligned TARGET, PAST_ONLY and KNOWN_FUTURE channels into one leak-free Episode.

    - ``targets``: list of 1D history arrays (length L_raw); future is strictly unobserved.
    - ``past_covs``: list of 1D past-only covariate arrays (aligned to last L steps).
    - ``known_covs``: list of ``(past_arr, future_arr)`` pairs where ``future_arr`` has length H.
    """
    H = prediction_length
    raw0_len = len(targets[0])
    t_hists = [np.asarray(c, np.float32)[-max_context:] for c in targets]
    L = len(t_hists[0])
    n_t, n_p, n_k = len(t_hists), len(past_covs), len(known_covs)
    C = n_t + n_p + n_k

    values = np.zeros((C, L + H), np.float32)
    observed = np.zeros((C, L + H), bool)
    roles = np.empty(C, np.int8)

    def _align_past(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, np.float32)[-L:]
        if len(a) < L:
            a = np.r_[np.full(L - len(a), np.nan, np.float32), a]
        return a

    def _align_fut(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, np.float32)[:H]
        if len(a) < H:
            a = np.r_[a, np.full(H - len(a), np.nan, np.float32)]
        return a

    row = 0
    for th in t_hists:
        a = _align_past(th)
        obs = np.isfinite(a)
        observed[row, :L] = obs
        values[row, :L] = np.where(obs, a, 0.0)
        roles[row] = Role.TARGET
        row += 1
    for pc in past_covs:
        a = _align_past(pc)
        obs = np.isfinite(a)
        observed[row, :L] = obs
        values[row, :L] = np.where(obs, a, 0.0)
        roles[row] = Role.PAST_ONLY
        row += 1
    for kp, kf in known_covs:
        ap = _align_past(kp)
        af = _align_fut(kf)
        obsp, obsf = np.isfinite(ap), np.isfinite(af)
        observed[row, :L] = obsp
        observed[row, L:] = obsf
        values[row, :L] = np.where(obsp, ap, 0.0)
        values[row, L:] = np.where(obsf, af, 0.0)
        roles[row] = Role.KNOWN_FUTURE
        row += 1

    return Episode(
        values=values,
        observed_mask=observed,
        loss_mask=np.zeros((C, H), bool),
        roles=roles,
        context_length=L,
        prediction_length=H,
        origin=L,
        calendar_features=_slice_calendar(calendar, raw0_len, L, H),
    )


def _group_item_ids(
    contexts: list[np.ndarray], item_ids: list[str] | None, max_group_size: int
) -> list[list[int]] | None:
    """Group flat GIFT-Eval instances sharing ``(base_item, cut, len)`` into variate groups.

    Returns ``None`` when no multi-variate group exists (all univariate configs), so callers
    can keep the exact univariate fast path.
    """
    if item_ids is None or len(item_ids) != len(contexts):
        return None
    buckets: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
    singletons: list[list[int]] = []
    for flat_idx, iid in enumerate(item_ids):
        m = _MV_ID_RE.match(iid)
        if m is None:
            singletons.append([flat_idx])
        else:
            key = (m.group(1), int(m.group(3)), len(contexts[flat_idx]))
            buckets.setdefault(key, []).append((int(m.group(2)), flat_idx))
    if not any(len(v) > 1 for v in buckets.values()):
        return None
    groups: list[list[int]] = []
    cap = max(1, int(max_group_size))
    for entries in buckets.values():
        entries.sort(key=lambda pair: pair[0])
        idxs = [flat_idx for _, flat_idx in entries]
        for start in range(0, len(idxs), cap):
            groups.append(idxs[start : start + cap])
    groups.extend(singletons)
    return groups


def _gift_quantile_indices(levels: tuple[float, ...], symmetric: bool) -> np.ndarray | None:
    """Indices into ``levels`` matching GIFT-Eval's 9 quantiles (exact subset, no interpolation)."""
    if not levels:
        return None
    arr = np.asarray(levels, dtype=np.float64)
    if symmetric and not np.allclose(arr, 1.0 - arr[::-1], atol=1e-6):
        raise ValueError(f"symmetric averaging requires symmetric quantile levels, got {levels}")
    idx = []
    for target in QUANTILES:
        hits = np.flatnonzero(np.isclose(arr, target, atol=1e-6))
        if len(hits) != 1:
            raise ValueError(f"model quantiles {levels} != GIFT-Eval levels {tuple(QUANTILES)}")
        idx.append(int(hits[0]))
    return np.array(idx, dtype=np.int64)


def parse_multi_patch(specs: list[str] | None) -> tuple[tuple[int, int], ...]:
    """Parse CLI specs like ``['4:2048', '8:8192', '16:32768']`` -> ``((4, 2048), (8, 8192), (16, 32768))``."""
    if not specs:
        return ()
    out: list[tuple[int, int]] = []
    for item in specs:
        if ":" not in item:
            raise ValueError(f"multi-patch spec must be 'PATCH:MAX_CTX', got {item!r}")
        p_s, c_s = item.split(":", 1)
        out.append((int(p_s), int(c_s)))
    return tuple(out)


def _eligible_multi_patch_indices(
    L: int,
    multi_patch: tuple[tuple[int, int], ...],
    smart: bool = True,
) -> list[int]:
    """Select which ``(patch_size, max_ctx)`` passes participate for a series of length ``L``.

    With ``smart=True``:
    - requires ``L >= 4 * p`` (or finest patch ``p_min``) so short series (e.g. yearly L=20)
      are never crushed into 1-2 blurry coarse patches;
    - requires ``min(L, ctx_max) <= 4 * ctx_p`` (or coarsest context ``ctx_max``) so a short-ctx
      fine pass like ``p=4 (2048)`` never dilutes a 16K-32K high-frequency series.
    """
    if not smart:
        elig = [j for j, (p, _) in enumerate(multi_patch) if L >= 2 * p]
        return elig or [0]
    p_min = min(p for p, _ in multi_patch)
    ctx_max = max(c for _, c in multi_patch)
    L_eff = min(L, ctx_max)
    elig = [
        j
        for j, (p, c) in enumerate(multi_patch)
        if (L >= 4 * p or p == p_min) and (L_eff <= 4 * c or c == ctx_max)
    ]
    return elig or [0]


def model_predictor(model: nn.Module, device: str | torch.device = "cpu", batch_size: int = 256,
                    max_context: int = 1024, pad_to_multiple: int = 32, symmetric: bool = True,
                    context_ensemble: tuple[int, ...] = (), full_horizon: bool = False,
                    clip_nonnegative: bool = False, multivariate_group: bool = False,
                    max_group_size: int = 32, patch_size: int | None = None,
                    multi_patch: tuple[tuple[int, int], ...] = (),
                    smart_multi_patch: bool = True,
                    safety_clamp_mult: float = 0.0,
                    fft_downsample: bool = False,
                    fft_alpha: float = 2.0,
                    fft_beta: float = 4.0,
                    fft_min_periods: int = 8,
                    fft_max_stride: int = 16,
                    use_calendar: bool = True,
                    calendar_min_dt_s: float = 60.0) -> Predictor:
    model = model.to(device).eval()
    min_horizon = getattr(getattr(model, "cfg", None), "max_horizon", 0) if full_horizon else 0
    levels = tuple(getattr(model, "quantile_levels", ()) or ())
    gift_idx = _gift_quantile_indices(levels, symmetric)
    is_multipatch_model = bool(getattr(getattr(model, "cfg", None), "multi_patch_sizes", ()))
    has_calendar = bool(use_calendar) and int(getattr(getattr(model, "cfg", None), "calendar_dim", 0)) > 0

    def _model_call(inputs: dict[str, torch.Tensor], horizon: int, p_override: int | None):
        if p_override is not None and is_multipatch_model:
            return model(**inputs, horizon=horizon, patch_size=p_override)
        return model(**inputs, horizon=horizon)

    @torch.no_grad()
    def predict_once(
        contexts: list[np.ndarray],
        prediction_length: int,
        max_context: int,
        item_ids: list[str] | None = None,
        p_override: int | None = None,
        calendars: list[np.ndarray | None] | None = None,
        return_full_q: bool = False,
    ):
        n_q = len(levels) if (return_full_q and levels) else len(QUANTILES)
        out = np.zeros((len(contexts), prediction_length), np.float32)
        quant = np.zeros((len(contexts), prediction_length, n_q), np.float32) if gift_idx is not None else None
        groups = _group_item_ids(contexts, item_ids, max_group_size) if multivariate_group else None
        if groups is not None:
            groups.sort(key=lambda g: (len(g), min(len(contexts[g[0]]), max_context)))
            pos = 0
            while pos < len(groups):
                batch_groups: list[list[int]] = []
                ch_total = 0
                while pos < len(groups):
                    g = groups[pos]
                    if batch_groups and ch_total + len(g) > batch_size:
                        break
                    batch_groups.append(g)
                    ch_total += len(g)
                    pos += 1
                eps = [
                    multivariate_episode(
                        [contexts[i] for i in g],
                        prediction_length,
                        max_context,
                        calendar=(calendars[g[0]] if calendars is not None else None),
                    )
                    for g in batch_groups
                ]
                if symmetric:
                    # Calendar stays un-negated when negating x -> -x!
                    eps += [
                        multivariate_episode(
                            [-np.asarray(contexts[i], np.float32) for i in g],
                            prediction_length,
                            max_context,
                            calendar=(calendars[g[0]] if calendars is not None else None),
                        )
                        for g in batch_groups
                    ]
                inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
                res = _model_call(inputs, max(prediction_length, min_horizon), p_override)
                pl = prediction_length
                point_all = denormalize(res["prediction"][..., :pl].float(), inputs["scaling_stats"]).cpu().numpy()
                if gift_idx is not None:
                    q_full = denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"]).cpu().numpy()
                    q_all = q_full if return_full_q else q_full[..., gift_idx]
                else:
                    q_all = None
                if symmetric:
                    n = len(batch_groups)
                    point_all = 0.5 * (point_all[:n] - point_all[n:])
                    if q_all is not None:
                        q_all = 0.5 * (q_all[:n] - q_all[n:, :, :, ::-1])
                for b_idx, g in enumerate(batch_groups):
                    for ch_idx, flat_idx in enumerate(g):
                        out[flat_idx] = point_all[b_idx, ch_idx]
                        if quant is not None:
                            quant[flat_idx] = q_all[b_idx, ch_idx]
            return out, quant

        order = np.argsort([min(len(c), max_context) for c in contexts], kind="stable")
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            ctx = [contexts[i] for i in idx]
            cals = [calendars[i] for i in idx] if calendars is not None else [None] * len(idx)
            if symmetric:
                ctx += [-np.asarray(c, np.float32) for c in ctx]
                cals = cals + cals
            eps = [context_episode(c, prediction_length, max_context, calendar=cf) for c, cf in zip(ctx, cals)]
            inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
            res = _model_call(inputs, max(prediction_length, min_horizon), p_override)
            pl = prediction_length
            point = denormalize(res["prediction"][..., :pl].float(), inputs["scaling_stats"])[:, 0].cpu().numpy()
            if gift_idx is not None:
                q_full = denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"])[:, 0].cpu().numpy()
                q = q_full if return_full_q else q_full[..., gift_idx]
            else:
                q = None
            if symmetric:
                n = len(idx)
                point = 0.5 * (point[:n] - point[n:])
                if q is not None:
                    q = 0.5 * (q[:n] - q[n:, :, ::-1])
            out[idx] = point
            if quant is not None:
                quant[idx] = q
        return out, quant

    @torch.no_grad()
    def predict_covariates_once(
        items: list[tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
        prediction_length: int,
        max_context: int,
        p_override: int | None = None,
        calendars: list[np.ndarray | None] | None = None,
    ):
        """Predict a list of ``(targets, past_covs, known_covs)`` items with identical ``n_targets`` per item."""
        n_items = len(items)
        n_t = len(items[0][0])
        out = np.zeros((n_items, n_t, prediction_length), np.float32)
        quant = (
            np.zeros((n_items, n_t, prediction_length, len(QUANTILES)), np.float32)
            if gift_idx is not None else None
        )
        # Sort by (total_channels, clipped_len) and budget total channels per batch <= batch_size
        order = sorted(
            range(n_items),
            key=lambda i: (len(items[i][0]) + len(items[i][1]) + len(items[i][2]), min(len(items[i][0][0]), max_context)),
        )
        pos = 0
        while pos < len(order):
            b_idxs: list[int] = []
            ch_tot = 0
            while pos < len(order):
                i = order[pos]
                c_i = len(items[i][0]) + len(items[i][1]) + len(items[i][2])
                if b_idxs and ch_tot + c_i > batch_size:
                    break
                b_idxs.append(i)
                ch_tot += c_i
                pos += 1
            eps = [
                covariate_episode(
                    *items[i],
                    prediction_length,
                    max_context,
                    calendar=(calendars[i] if calendars is not None else None),
                )
                for i in b_idxs
            ]
            if symmetric:
                # Negate TARGET channels only, keeping PAST_ONLY / KNOWN_FUTURE / calendar intact!
                eps += [
                    covariate_episode(
                        [-np.asarray(t, np.float32) for t in items[i][0]],
                        items[i][1],
                        items[i][2],
                        prediction_length,
                        max_context,
                        calendar=(calendars[i] if calendars is not None else None),
                    )
                    for i in b_idxs
                ]
            inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
            res = _model_call(inputs, max(prediction_length, min_horizon), p_override)
            pl = prediction_length
            point_all = denormalize(res["prediction"][..., :pl].float(), inputs["scaling_stats"]).cpu().numpy()
            q_all = (
                denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"]).cpu().numpy()[..., gift_idx]
                if gift_idx is not None else None
            )
            if symmetric:
                n = len(b_idxs)
                point_all = 0.5 * (point_all[:n] - point_all[n:])
                if q_all is not None:
                    q_all = 0.5 * (q_all[:n] - q_all[n:, :, :, ::-1])
            for bi, orig_i in enumerate(b_idxs):
                out[orig_i] = point_all[bi, :n_t]
                if quant is not None:
                    quant[orig_i] = q_all[bi, :n_t]
        return out, quant

    def _apply_clip_1d(contexts: list[np.ndarray], out: np.ndarray, q_out: np.ndarray | None, ctx_cap: int) -> None:
        if not clip_nonnegative:
            return
        for i, c in enumerate(contexts):
            h = np.asarray(c, np.float32)[-ctx_cap:]
            obs = h[np.isfinite(h)]
            if obs.size > 0 and float(obs.min()) >= 0.0:
                np.maximum(out[i], 0.0, out=out[i])
                if q_out is not None:
                    np.maximum(q_out[i], 0.0, out=q_out[i])

    def _predict_raw(
        contexts: list[np.ndarray],
        prediction_length: int,
        item_ids: list[str] | None = None,
        calendars: list[np.ndarray | None] | None = None,
        return_full_q: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        n_q = len(levels) if (return_full_q and levels) else len(QUANTILES)
        if multi_patch:
            n_ctx = len(contexts)
            elig_lists = [_eligible_multi_patch_indices(len(c), multi_patch, smart_multi_patch) for c in contexts]
            out = np.zeros((n_ctx, prediction_length), np.float32)
            q_out = np.zeros((n_ctx, prediction_length, n_q), np.float32) if gift_idx is not None else None
            counts = np.zeros(n_ctx, np.float32)
            for j, (p, ctx_p) in enumerate(multi_patch):
                sub_idxs = [i for i, el in enumerate(elig_lists) if j in el]
                if not sub_idxs:
                    continue
                sub_ctxs = [contexts[i] for i in sub_idxs]
                sub_ids = [item_ids[i] for i in sub_idxs] if item_ids is not None else None
                sub_cals = [calendars[i] for i in sub_idxs] if calendars is not None else None
                p_med, p_q = predict_once(
                    sub_ctxs, prediction_length, ctx_p, item_ids=sub_ids, p_override=p, calendars=sub_cals,
                    return_full_q=return_full_q,
                )
                out[sub_idxs] += p_med
                if q_out is not None and p_q is not None:
                    q_out[sub_idxs] += p_q
                counts[sub_idxs] += 1.0
            out /= np.maximum(counts, 1.0)[:, None]
            if q_out is not None:
                q_out /= np.maximum(counts, 1.0)[:, None, None]
            ctx_cap = max(ctx_p for _, ctx_p in multi_patch)
            return out, q_out, ctx_cap

        runs = [
            predict_once(
                contexts, prediction_length, n, item_ids=item_ids, p_override=patch_size,
                calendars=calendars, return_full_q=return_full_q,
            )
            for n in (context_ensemble or (max_context,))
        ]
        out = np.mean([r[0] for r in runs], axis=0)
        q_out = np.mean([r[1] for r in runs], axis=0) if gift_idx is not None else None
        ctx_cap = max(context_ensemble) if context_ensemble else max_context
        return out, q_out, ctx_cap

    def predict(
        contexts: list[np.ndarray],
        prediction_length: int,
        seasonality: int,
        item_ids: list[str] | None = None,
        calendars: list[np.ndarray | None] | None = None,
    ):
        use_cals = calendars if (has_calendar and calendars is not None) else None
        eff_ctx = (
            max(ctx_p for _, ctx_p in multi_patch)
            if multi_patch
            else (max(context_ensemble) if context_ensemble else max_context)
        )
        if fft_downsample:
            strides = [
                detect_fft_downsample_stride(
                    c,
                    eff_ctx,
                    prediction_length,
                    alpha=fft_alpha,
                    beta=fft_beta,
                    min_periods=fft_min_periods,
                    max_stride=fft_max_stride,
                )
                for c in contexts
            ]
        else:
            strides = [1] * len(contexts)

        if not any(s > 1 for s in strides):
            out, q_out, ctx_cap = _predict_raw(contexts, prediction_length, item_ids=item_ids, calendars=use_cals)
        else:
            n_ctx = len(contexts)
            out = np.zeros((n_ctx, prediction_length), np.float32)
            q_out = np.zeros((n_ctx, prediction_length, len(QUANTILES)), np.float32) if gift_idx is not None else None
            ctx_cap = eff_ctx
            by_stride: dict[int, list[int]] = {}
            for i, s in enumerate(strides):
                by_stride.setdefault(s, []).append(i)
            for s, idxs in by_stride.items():
                if s == 1:
                    sub_ctxs = [contexts[i] for i in idxs]
                    sub_ids = [item_ids[i] for i in idxs] if item_ids is not None else None
                    sub_cals = [use_cals[i] for i in idxs] if use_cals is not None else None
                    p_med, p_q, _ = _predict_raw(sub_ctxs, prediction_length, item_ids=sub_ids, calendars=sub_cals)
                    out[idxs] = p_med
                    if q_out is not None and p_q is not None:
                        q_out[idxs] = p_q
                else:
                    h_ds = int(math.ceil(prediction_length / float(s)))
                    sub_ctxs = [_downsample_context_end_aligned(contexts[i], s) for i in idxs]
                    p_med, p_q, _ = _predict_raw(sub_ctxs, h_ds, item_ids=None, calendars=None)
                    for pos_i, orig_i in enumerate(idxs):
                        imp = last_value_imputation(np.asarray(contexts[orig_i], np.float64))
                        last_val = float(imp[-1]) if imp.size > 0 else 0.0
                        m_up, q_up = _upsample_forecast_linear(
                            last_val,
                            p_med[pos_i],
                            p_q[pos_i] if p_q is not None else None,
                            s,
                            prediction_length,
                        )
                        out[orig_i] = m_up
                        if q_out is not None and q_up is not None:
                            q_out[orig_i] = q_up

        clamp_cap = ctx_cap * max(strides, default=1)
        apply_decode_safety_clamp(contexts, out, q_out, clamp_cap, safety_clamp_mult)
        _apply_clip_1d(contexts, out, q_out, clamp_cap)
        return out if q_out is None else (out, q_out)

    @torch.no_grad()
    def _predict_covariates_decoupled_v8(
        items: list[tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
        prediction_length: int,
        use_cals: list[np.ndarray | None] | None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Fast single-pass V8-Pro covariate inference (3x-6x faster, 4x less VRAM, zero sign-flip distortion):
        1) Run multi-patch + symmetric univariate backbone ONCE to get averaged full-Q base quantiles.
        2) Run decoupled CovariateAdapterV8 ONCE in true physical sign on those averaged base quantiles!
        """
        n_it = len(items)
        n_t = len(items[0][0])
        flat_ctxs: list[np.ndarray] = []
        flat_cals: list[np.ndarray | None] | None = [] if use_cals is not None else None
        for i, (t_list, _, _) in enumerate(items):
            for c in t_list:
                flat_ctxs.append(c)
                if flat_cals is not None:
                    flat_cals.append(use_cals[i])
        base_med_f, base_q_f, ctx_cap = _predict_raw(
            flat_ctxs, prediction_length, item_ids=None, calendars=flat_cals, return_full_q=True
        )
        if base_q_f is None:
            return base_med_f.reshape(n_it, n_t, prediction_length), None, ctx_cap
        base_q = base_q_f.reshape(n_it, n_t, prediction_length, len(levels))

        ad_ctx = int(getattr(getattr(model, "adapter", None), "max_adapter_ctx", 1024))
        out = np.zeros((n_it, n_t, prediction_length), np.float32)
        q_out = np.zeros((n_it, n_t, prediction_length, len(QUANTILES)), np.float32)

        # Sort by (total_channels, clipped_len) and batch cleanly up to 4 * batch_size channels
        # (adapter is only 1.75M params with ctx <= 1024, so larger channel batches saturate GPU!)
        ad_ch_budget = max(batch_size * 4, 256)
        order = sorted(
            range(n_it),
            key=lambda i: (len(items[i][0]) + len(items[i][1]) + len(items[i][2]), min(len(items[i][0][0]), ad_ctx)),
        )
        pos = 0
        while pos < len(order):
            b_idxs: list[int] = []
            ch_tot = 0
            while pos < len(order):
                i = order[pos]
                c_i = len(items[i][0]) + len(items[i][1]) + len(items[i][2])
                if b_idxs and ch_tot + c_i > ad_ch_budget:
                    break
                b_idxs.append(i)
                ch_tot += c_i
                pos += 1
            from tsfm.models.layers import forecast_origin

            eps = [covariate_episode(*items[i], prediction_length, ad_ctx, calendar=None) for i in b_idxs]
            batch_np = collate_episodes(eps, pad_to_multiple=pad_to_multiple)
            inputs, _ = split_batch(to_torch(batch_np, device))
            B_cur, C_cur = inputs["channel_roles"].shape
            origin = forecast_origin(inputs["padding_mask"], inputs["lengths"])

            # Place base_q into the target slots of [B_cur, C_cur, H, Q] in collate's normalized scale
            # (collate_episodes uses raw values without global scaling; scaling_stats is identity!)
            base_q_t = torch.zeros((B_cur, C_cur, prediction_length, len(levels)), device=device, dtype=torch.float32)
            for bi, orig_i in enumerate(b_idxs):
                base_q_t[bi, :n_t] = torch.from_numpy(base_q[orig_i]).to(device)
            # Re-apply collate's normalization to base_q_t so scale matches inputs["input_values"]
            scales = inputs["scaling_stats"]
            if scales is not None:
                s_loc = scales[..., 0:1, None]
                s_sc = scales[..., 1:2, None]
                base_q_t = (base_q_t - s_loc) / s_sc

            res = model.refine_quantiles(  # type: ignore[operator]
                base_quantiles=base_q_t,
                input_values=inputs["input_values"],
                input_mask=inputs["input_mask"],
                padding_mask=inputs["padding_mask"],
                channel_roles=inputs["channel_roles"],
                origin=origin,
                horizon=prediction_length,
            )
            pl = prediction_length
            point_all = denormalize(res["prediction"][..., :pl].float(), scales).cpu().numpy()
            q_all = denormalize(res["quantiles"][..., :pl, :].float(), scales).cpu().numpy()[..., gift_idx]
            for bi, orig_i in enumerate(b_idxs):
                out[orig_i] = point_all[bi, :n_t]
                q_out[orig_i] = q_all[bi, :n_t]
        return out, q_out, ctx_cap

    def predict_covariates(
        items: list[tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
        prediction_length: int,
        seasonality: int,
        calendars: list[np.ndarray | None] | None = None,
    ):
        use_cals = calendars if (has_calendar and calendars is not None) else None
        if hasattr(model, "refine_quantiles") and getattr(model, "adapter", None) is not None and gift_idx is not None:
            out, q_out, ctx_cap = _predict_covariates_decoupled_v8(items, prediction_length, use_cals)
        elif multi_patch:
            n_it = len(items)
            n_t = len(items[0][0])
            elig_lists = [_eligible_multi_patch_indices(len(it[0][0]), multi_patch, smart_multi_patch) for it in items]
            out = np.zeros((n_it, n_t, prediction_length), np.float32)
            q_out = (
                np.zeros((n_it, n_t, prediction_length, len(QUANTILES)), np.float32)
                if gift_idx is not None else None
            )
            counts = np.zeros(n_it, np.float32)
            for j, (p, ctx_p) in enumerate(multi_patch):
                sub_idxs = [i for i, el in enumerate(elig_lists) if j in el]
                if not sub_idxs:
                    continue
                sub_items = [items[i] for i in sub_idxs]
                sub_cals = [use_cals[i] for i in sub_idxs] if use_cals is not None else None
                p_med, p_q = predict_covariates_once(
                    sub_items, prediction_length, ctx_p, p_override=p, calendars=sub_cals
                )
                out[sub_idxs] += p_med
                if q_out is not None and p_q is not None:
                    q_out[sub_idxs] += p_q
                counts[sub_idxs] += 1.0
            out /= np.maximum(counts, 1.0)[:, None, None]
            if q_out is not None:
                q_out /= np.maximum(counts, 1.0)[:, None, None, None]
            ctx_cap = max(ctx_p for _, ctx_p in multi_patch)
        else:
            out, q_out = predict_covariates_once(
                items, prediction_length, max_context, p_override=patch_size, calendars=use_cals
            )
            ctx_cap = max_context
        if safety_clamp_mult > 0.0:
            for i, (t_list, _, _) in enumerate(items):
                for d, c in enumerate(t_list):
                    h = np.asarray(c, np.float32)[-ctx_cap:]
                    obs = h[np.isfinite(h)]
                    if obs.size == 0:
                        continue
                    margin = float(safety_clamp_mult) * _anchor_scale(obs)
                    lo, hi = float(obs.min()) - margin, float(obs.max()) + margin
                    np.clip(out[i, d], lo, hi, out=out[i, d])
                    if q_out is not None:
                        np.clip(q_out[i, d], lo, hi, out=q_out[i, d])
        if clip_nonnegative:
            for i, (t_list, _, _) in enumerate(items):
                for d, c in enumerate(t_list):
                    h = np.asarray(c, np.float32)[-ctx_cap:]
                    obs = h[np.isfinite(h)]
                    if obs.size > 0 and float(obs.min()) >= 0.0:
                        np.maximum(out[i, d], 0.0, out=out[i, d])
                        if q_out is not None:
                            np.maximum(q_out[i, d], 0.0, out=q_out[i, d])
        return out if q_out is None else (out, q_out)

    if multivariate_group:
        predict.accepts_item_ids = True  # type: ignore[attr-defined]
    if has_calendar:
        predict.accepts_calendars = True  # type: ignore[attr-defined]
        predict.calendar_min_dt_s = float(calendar_min_dt_s)  # type: ignore[attr-defined]
    predict.predict_covariates = predict_covariates  # type: ignore[attr-defined]
    return predict
