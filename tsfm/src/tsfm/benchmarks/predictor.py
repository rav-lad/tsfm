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

import re

import numpy as np
import torch
from torch import nn

from tsfm.data import Episode, Role, collate_episodes
from tsfm.training import split_batch, to_torch
from tsfm.training.losses import denormalize

from .gift_eval import QUANTILES, Predictor

_MV_ID_RE = re.compile(r"^(.+)_dim(\d+)@(\d+)$")


def context_episode(context: np.ndarray, prediction_length: int, max_context: int) -> Episode:
    hist = np.asarray(context, np.float32)[-max_context:]
    L, H = len(hist), prediction_length
    observed = np.zeros((1, L + H), bool)
    observed[0, :L] = np.isfinite(hist)
    values = np.zeros((1, L + H), np.float32)
    values[0, :L] = np.where(observed[0, :L], hist, 0.0)
    return Episode(values=values, observed_mask=observed, loss_mask=np.zeros((1, H), bool),
                   roles=np.array([Role.TARGET], np.int8), context_length=L, prediction_length=H, origin=L)


def multivariate_episode(contexts: list[np.ndarray], prediction_length: int, max_context: int) -> Episode:
    """Pack ``D`` aligned variates of identical length into a single all-TARGET Episode."""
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
    return Episode(values=values, observed_mask=observed, loss_mask=np.zeros((D, H), bool),
                   roles=np.full(D, Role.TARGET, np.int8), context_length=L, prediction_length=H, origin=L)


def covariate_episode(
    targets: list[np.ndarray],
    past_covs: list[np.ndarray],
    known_covs: list[tuple[np.ndarray, np.ndarray]],
    prediction_length: int,
    max_context: int,
) -> Episode:
    """Pack aligned TARGET, PAST_ONLY and KNOWN_FUTURE channels into one leak-free Episode.

    - ``targets``: list of 1D history arrays (length L_raw); future is strictly unobserved.
    - ``past_covs``: list of 1D past-only covariate arrays (aligned to last L steps).
    - ``known_covs``: list of ``(past_arr, future_arr)`` pairs where ``future_arr`` has length H.
    """
    H = prediction_length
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
                    smart_multi_patch: bool = True) -> Predictor:
    model = model.to(device).eval()
    min_horizon = getattr(getattr(model, "cfg", None), "max_horizon", 0) if full_horizon else 0
    levels = tuple(getattr(model, "quantile_levels", ()) or ())
    gift_idx = _gift_quantile_indices(levels, symmetric)
    is_multipatch_model = bool(getattr(getattr(model, "cfg", None), "multi_patch_sizes", ()))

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
    ):
        out = np.zeros((len(contexts), prediction_length), np.float32)
        quant = np.zeros((len(contexts), prediction_length, len(QUANTILES)), np.float32) if gift_idx is not None else None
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
                eps = [multivariate_episode([contexts[i] for i in g], prediction_length, max_context)
                       for g in batch_groups]
                if symmetric:
                    eps += [multivariate_episode([-np.asarray(contexts[i], np.float32) for i in g],
                                                 prediction_length, max_context)
                            for g in batch_groups]
                inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
                res = _model_call(inputs, max(prediction_length, min_horizon), p_override)
                pl = prediction_length
                point_all = denormalize(res["prediction"][..., :pl].float(), inputs["scaling_stats"]).cpu().numpy()
                q_all = (denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"]).cpu().numpy()[..., gift_idx]
                         if gift_idx is not None else None)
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
            if symmetric:
                ctx += [-np.asarray(c, np.float32) for c in ctx]
            eps = [context_episode(c, prediction_length, max_context) for c in ctx]
            inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
            res = _model_call(inputs, max(prediction_length, min_horizon), p_override)
            pl = prediction_length
            point = denormalize(res["prediction"][..., :pl].float(), inputs["scaling_stats"])[:, 0].cpu().numpy()
            q = (denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"])[:, 0].cpu().numpy()[..., gift_idx]
                 if gift_idx is not None else None)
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
            eps = [covariate_episode(*items[i], prediction_length, max_context) for i in b_idxs]
            if symmetric:
                # Negate TARGET channels only, keeping PAST_ONLY / KNOWN_FUTURE indicators (e.g. 0/1) intact!
                eps += [
                    covariate_episode([-np.asarray(t, np.float32) for t in items[i][0]], items[i][1], items[i][2],
                                      prediction_length, max_context)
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

    def predict(
        contexts: list[np.ndarray],
        prediction_length: int,
        seasonality: int,
        item_ids: list[str] | None = None,
    ):
        if multi_patch:
            n_ctx = len(contexts)
            elig_lists = [_eligible_multi_patch_indices(len(c), multi_patch, smart_multi_patch) for c in contexts]
            out = np.zeros((n_ctx, prediction_length), np.float32)
            q_out = np.zeros((n_ctx, prediction_length, len(QUANTILES)), np.float32) if gift_idx is not None else None
            counts = np.zeros(n_ctx, np.float32)
            for j, (p, ctx_p) in enumerate(multi_patch):
                sub_idxs = [i for i, el in enumerate(elig_lists) if j in el]
                if not sub_idxs:
                    continue
                sub_ctxs = [contexts[i] for i in sub_idxs]
                sub_ids = [item_ids[i] for i in sub_idxs] if item_ids is not None else None
                p_med, p_q = predict_once(sub_ctxs, prediction_length, ctx_p, item_ids=sub_ids, p_override=p)
                out[sub_idxs] += p_med
                if q_out is not None and p_q is not None:
                    q_out[sub_idxs] += p_q
                counts[sub_idxs] += 1.0
            out /= np.maximum(counts, 1.0)[:, None]
            if q_out is not None:
                q_out /= np.maximum(counts, 1.0)[:, None, None]
            ctx_cap = max(ctx_p for _, ctx_p in multi_patch)
            _apply_clip_1d(contexts, out, q_out, ctx_cap)
            return out if q_out is None else (out, q_out)

        runs = [predict_once(contexts, prediction_length, n, item_ids=item_ids, p_override=patch_size)
                for n in (context_ensemble or (max_context,))]
        out = np.mean([r[0] for r in runs], axis=0)
        q_out = np.mean([r[1] for r in runs], axis=0) if gift_idx is not None else None
        ctx_cap = max(context_ensemble) if context_ensemble else max_context
        _apply_clip_1d(contexts, out, q_out, ctx_cap)
        return out if q_out is None else (out, q_out)

    def predict_covariates(
        items: list[tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
        prediction_length: int,
        seasonality: int,
    ):
        if multi_patch:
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
                p_med, p_q = predict_covariates_once(sub_items, prediction_length, ctx_p, p_override=p)
                out[sub_idxs] += p_med
                if q_out is not None and p_q is not None:
                    q_out[sub_idxs] += p_q
                counts[sub_idxs] += 1.0
            out /= np.maximum(counts, 1.0)[:, None, None]
            if q_out is not None:
                q_out /= np.maximum(counts, 1.0)[:, None, None, None]
            ctx_cap = max(ctx_p for _, ctx_p in multi_patch)
        else:
            out, q_out = predict_covariates_once(items, prediction_length, max_context, p_override=patch_size)
            ctx_cap = max_context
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
    predict.predict_covariates = predict_covariates  # type: ignore[attr-defined]
    return predict
