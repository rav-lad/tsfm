"""Losses in the normalized space, restricted to supervised positions."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor


def masked_pinball(quantiles: Tensor, target_future: Tensor, loss_mask: Tensor, levels: Sequence[float],
                   weights: Tensor | None = None, per_series: bool = False) -> Tensor:
    """Pinball loss averaged over quantile levels, then over ``loss_mask``.

    ``quantiles`` [B, C, H', Q] with H' >= H (the model emits whole patches).
    ``weights`` (broadcastable to [B, C, H]) gives a weighted mean
    ``sum(w * l) / sum(w)`` over the supervised positions.
    ``per_series``: mean over each series' positions first, then over series,
    so a 1024-step horizon weighs as much as a 24-step one.
    """
    H = target_future.shape[-1]
    q = torch.as_tensor(levels, dtype=quantiles.dtype, device=quantiles.device)
    diff = target_future.unsqueeze(-1) - quantiles[..., :H, :]
    loss = torch.maximum(q * diff, (q - 1) * diff).mean(-1)
    mask = loss_mask.to(loss.dtype)
    if weights is not None:
        mask = mask * weights
    if per_series:
        total = mask.sum(-1)
        series = (loss * mask).sum(-1) / total.clamp_min(1e-8)
        has = (total > 0).to(loss.dtype)  # no boolean indexing: no host sync
        return (series * has).sum() / has.sum().clamp_min(1.0)
    return (loss * mask).sum() / mask.sum().clamp_min(1e-8)


def denormalize(prediction: Tensor, scaling_stats: Tensor) -> Tensor:
    """Back to the raw scale: ``pred * scale + loc``. ``scaling_stats`` [B, C, 2];
    ``prediction`` [B, C, H] or [B, C, H, Q]."""
    loc, scale = scaling_stats[..., 0], scaling_stats[..., 1]
    extra = prediction.ndim - loc.ndim
    loc, scale = loc[(...,) + (None,) * extra], scale[(...,) + (None,) * extra]
    return prediction * scale + loc


__all__ = ["denormalize", "masked_pinball"]
