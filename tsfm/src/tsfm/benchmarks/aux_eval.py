"""Cycle 15: GIFT-Eval with auxiliary histories (other target channels of the same record and
past_feat_dynamic_real), for ``tsfm.models.aux_fusion.AuxForecaster``.

The evaluated task is ``gift_eval.load_task`` unchanged: same univariate targets, instances, windows,
labels and denominators. ``load_aux`` adds, per instance ``<item>[_dim<d>]@<cut>``, the auxiliary
channels of the same arrow record **cut at the same index** ``cut`` (``[A, cut]``): nothing at or
after the forecast origin is read. Univariate records without past covariates get no auxiliary
channel (and are forecast by B's own path).

``aux_predictor`` builds one episode per instance: channel 0 = the target (TARGET), then its
auxiliary channels (PAST_ONLY), all on the target's context window (last ``max_context`` points).
Symmetric averaging negates the whole episode, (x, A) -> (-x, -A), and averages the reflected
forecast as in ``predictor.model_predictor``. ``control="shifted"``: each auxiliary channel is rolled
circularly inside its own history by a deterministic offset in [20 %, 80 %] of the model's auxiliary
window (alignment with the target broken, history-only values kept): the control of the role of the
auxiliary information.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from tsfm.data import Episode, Role, collate_episodes
from tsfm.training import split_batch, to_torch
from tsfm.training.losses import denormalize

from .gift_eval import QUANTILES, GiftConfig, GiftTask, _rows


def load_aux(root: str | Path, cfg: GiftConfig, task: GiftTask) -> list[np.ndarray]:
    """Auxiliary histories of every instance of ``task`` (``[A, cut]`` float32, NaN = missing;
    ``A = 0`` when the record has none), checked against the task's ids and contexts."""
    files = sorted((Path(root) / cfg.name).glob("data-*.arrow"))
    t = pa.concat_tables(pa.ipc.open_stream(f).read_all() for f in files)
    targets = _rows(t.column("target").combine_chunks())
    pf = _rows(t.column("past_feat_dynamic_real").combine_chunks()) if "past_feat_dynamic_real" in t.schema.names else None
    names: dict[str, tuple[int, int | None]] = {}
    for r, (item, x) in enumerate(zip(t.column("item_id").to_pylist(), targets)):
        if x.ndim == 1:
            names[item] = (r, None)
        else:
            for d in range(x.shape[0]):
                names[f"{item}_dim{d}"] = (r, d)
    if len(names) != sum(1 if x.ndim == 1 else x.shape[0] for x in targets):
        raise ValueError(f"{cfg.config_name}: duplicate series names")
    out = []
    for iid, ctx in zip(task.item_ids, task.contexts):
        name, cut = iid.rsplit("@", 1)
        cut = int(cut)
        r, d = names[name]
        x = targets[r]
        own = x if d is None else x[d]
        if cut != len(ctx) or not np.array_equal(own[:cut], ctx, equal_nan=True):
            raise ValueError(f"{cfg.config_name} {iid}: record / context mismatch")
        parts = []
        if d is not None:
            parts.append(np.delete(x, d, axis=0)[:, :cut])
        if pf is not None:
            if pf[r].shape[-1] < cut:
                raise ValueError(f"{cfg.config_name} {iid}: past covariates shorter than the context")
            parts.append(pf[r][:, :cut])
        out.append(np.concatenate(parts, 0).astype(np.float32) if parts else np.zeros((0, cut), np.float32))
    return out


def shift_control(aux: np.ndarray, window: int, key: str) -> np.ndarray:
    """Roll each channel circularly inside its last ``window`` points (history only)."""
    if aux.shape[0] == 0:
        return aux
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    out = aux.copy()
    w = min(window, aux.shape[1])
    for k in range(aux.shape[0]):
        out[k, -w:] = np.roll(aux[k, -w:], int(rng.integers(int(0.2 * w), int(0.8 * w) + 1)))
    return out


def aux_episode(context: np.ndarray, aux: np.ndarray, prediction_length: int, max_context: int) -> Episode:
    hist = np.concatenate([np.asarray(context, np.float32)[None], aux.astype(np.float32)], 0)[:, -max_context:]
    C, L = hist.shape
    H = prediction_length
    observed = np.zeros((C, L + H), bool)
    observed[:, :L] = np.isfinite(hist)
    values = np.zeros((C, L + H), np.float32)
    values[:, :L] = np.where(observed[:, :L], hist, 0.0)
    loss_mask = np.zeros((C, H), bool)
    roles = np.array([Role.TARGET] + [Role.PAST_ONLY] * (C - 1), np.int8)
    return Episode(values=values, observed_mask=observed, loss_mask=loss_mask, roles=roles,
                   context_length=L, prediction_length=H, origin=L)


def aux_predictor(model, device="cpu", batch_size: int = 256, max_context: int = 4096, pad_to_multiple: int = 32,
                  symmetric: bool = True, full_horizon: bool = True):
    """(contexts, auxes, prediction_length) -> (median [n, pl], quantiles [n, pl, 9])."""
    model = model.to(device).eval()
    min_horizon = model.base.cfg.max_horizon if full_horizon else 0
    levels = model.quantile_levels
    if len(levels) != len(QUANTILES) or not np.allclose(levels, QUANTILES):
        raise ValueError("model quantiles != GIFT-Eval levels")

    @torch.no_grad()
    def predict(contexts: list[np.ndarray], auxes: list[np.ndarray], prediction_length: int):
        pl = prediction_length
        out = np.zeros((len(contexts), pl), np.float32)
        quant = np.zeros((len(contexts), pl, len(levels)), np.float32)
        order = np.argsort([min(len(c), max_context) for c in contexts], kind="stable")
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            eps = [aux_episode(contexts[i], auxes[i], pl, max_context) for i in idx]
            if symmetric:  # the whole episode negated, rows [n, 2n)
                eps += [aux_episode(-np.asarray(contexts[i], np.float32), -auxes[i], pl, max_context) for i in idx]
            inputs, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=pad_to_multiple), device))
            res = model(**inputs, horizon=max(pl, min_horizon))
            q = denormalize(res["quantiles"][..., :pl, :].float(), inputs["scaling_stats"])[:, 0].cpu().numpy()
            if symmetric:
                n = len(idx)
                q = 0.5 * (q[:n] - q[n:, :, ::-1])
            out[idx] = q[..., len(levels) // 2]
            quant[idx] = q
        return out, quant

    return predict
