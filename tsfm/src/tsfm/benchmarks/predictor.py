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


def model_predictor(model: nn.Module, device: str | torch.device = "cpu", batch_size: int = 256,
                    max_context: int = 1024, pad_to_multiple: int = 32, symmetric: bool = True,
                    context_ensemble: tuple[int, ...] = (), full_horizon: bool = False,
                    clip_nonnegative: bool = False, multivariate_group: bool = False,
                    max_group_size: int = 32) -> Predictor:
    model = model.to(device).eval()
    min_horizon = getattr(getattr(model, "cfg", None), "max_horizon", 0) if full_horizon else 0
    levels = tuple(getattr(model, "quantile_levels", ()) or ())
    gift_idx = _gift_quantile_indices(levels, symmetric)

    @torch.no_grad()
    def predict_once(
        contexts: list[np.ndarray],
        prediction_length: int,
        max_context: int,
        item_ids: list[str] | None = None,
    ):
        out = np.zeros((len(contexts), prediction_length), np.float32)
        quant = np.zeros((len(contexts), prediction_length, len(QUANTILES)), np.float32) if gift_idx is not None else None
        groups = _group_item_ids(contexts, item_ids, max_group_size) if multivariate_group else None
        if groups is not None:
            # Sort by (num_variates, context_len) to minimize channel and time padding per batch,
            # and budget total channels per batch <= batch_size to bound peak GPU memory.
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
                res = model(**inputs, horizon=max(prediction_length, min_horizon))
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

        # similar lengths together: less left padding per batch
        order = np.argsort([min(len(c), max_context) for c in contexts], kind="stable")
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            ctx = [contexts[i] for i in idx]
            if symmetric:  # negated copies in the same batch, rows [n, 2n)
                ctx += [-np.asarray(c, np.float32) for c in ctx]
            eps = [context_episode(c, prediction_length, max_context) for c in ctx]
            inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
            res = model(**inputs, horizon=max(prediction_length, min_horizon))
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

    def predict(
        contexts: list[np.ndarray],
        prediction_length: int,
        seasonality: int,
        item_ids: list[str] | None = None,
    ):
        runs = [predict_once(contexts, prediction_length, n, item_ids=item_ids)
                for n in (context_ensemble or (max_context,))]
        out = np.mean([r[0] for r in runs], axis=0)
        q_out = np.mean([r[1] for r in runs], axis=0) if gift_idx is not None else None
        if clip_nonnegative:
            ctx_cap = max(context_ensemble) if context_ensemble else max_context
            for i, c in enumerate(contexts):
                h = np.asarray(c, np.float32)[-ctx_cap:]
                obs = h[np.isfinite(h)]
                if obs.size > 0 and float(obs.min()) >= 0.0:
                    np.maximum(out[i], 0.0, out=out[i])
                    if q_out is not None:
                        np.maximum(q_out[i], 0.0, out=q_out[i])
        return out if q_out is None else (out, q_out)

    if multivariate_group:
        predict.accepts_item_ids = True  # type: ignore[attr-defined]
    return predict
