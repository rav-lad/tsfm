"""Building blocks of the patch forecaster (``jepa.py``): residual MLP, SwiGLU, RoPE
attention, pre-norm block, and the batch-level forward shared by the forecasters.

The model only reads ``input_values[..., :origin]``: the future part of the batch is
never touched, so target leakage is impossible by construction. Horizons longer
than one pass are produced by rollout (the median is fed back as history).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

if TYPE_CHECKING:
    from .jepa import JepaConfig

FORBIDDEN_INPUTS = ("target_future", "loss_mask")
# the 9 levels of GIFT-Eval's CRPS (mean weighted quantile loss): no interpolation needed
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.silu(self.fc1(x))) + self.skip(x)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rope(x: Tensor, positions: Tensor, base: float) -> Tensor:
    """Rotary embedding on the last dim of ``x`` [N, heads, P, head_dim]."""
    half = x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = positions.to(torch.float32)[:, None] * freqs  # [P, half]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: JepaConfig, causal: bool = False) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.causal = causal
        self.rope_base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # gated attention (roadmap §11.3): elementwise sigmoid gate on the SDPA output, computed
        # from the block input, before the output projection (G1 of Qiu et al. 2025)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model) if cfg.gated_attn else None

    def forward(self, h: Tensor, positions: Tensor, key_mask: Tensor) -> Tensor:
        N, P, D = h.shape
        q, k, v = self.qkv(h).view(N, P, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = rope(q, positions, self.rope_base), rope(k, positions, self.rope_base)
        # key_mask [N, P]: True = real patch. Bidirectional: the whole history is known.
        mask = key_mask[:, None, None, :]
        if self.causal:  # each patch sees itself and earlier patches; always itself, so that
            # left-padded rows never get an all-False row (NaN that 0-weights would still spread)
            idx = torch.arange(P, device=h.device)
            mask = (mask & (idx[None, :] <= idx[:, None])) | (idx[None, :] == idx[:, None])
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(N, P, D)
        if self.gate is not None:
            o = o * torch.sigmoid(self.gate(h))
        return self.out(o)


class Block(nn.Module):
    def __init__(self, cfg: JepaConfig, causal: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, causal)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, h: Tensor, positions: Tensor, key_mask: Tensor) -> Tensor:
        h = h + self.attn(self.norm1(h), positions, key_mask)
        return h + self.ffn(self.norm2(h))


def forecast_origin(padding_mask: Tensor, lengths: Tensor) -> int:
    """Index of the first future step in the collated window (same for all rows)."""
    first_real = padding_mask[0, 0].to(torch.int8).argmax()
    return int(first_real + lengths[0, 0])


def check_quantiles(quantiles: tuple[float, ...]) -> tuple[float, ...]:
    q = tuple(float(x) for x in quantiles)
    if not q or (list(q) != sorted(set(q)) or 0.5 not in q or not all(0 < x < 1 for x in q)):
        raise ValueError(f"quantiles must be sorted, unique, in (0, 1) and contain 0.5: {q}")
    return q


class SeriesForecaster(nn.Module):
    """Batch-level forward of the univariate forecasters: picks the TARGET
    channels, calls ``forecast_series`` on their history and rolls out past one
    pass. Subclasses set ``quantile_levels``, ``n_outputs`` and ``median_index``."""

    quantile_levels: tuple[float, ...]
    n_outputs: int
    median_index: int

    def forecast_series(self, x: Tensor, observed: Tensor, real: Tensor, horizon: int | None = None) -> Tensor:
        raise NotImplementedError

    @staticmethod
    def target_history(input_values: Tensor, input_mask: Tensor, padding_mask: Tensor, channel_roles: Tensor,
                       lengths: Tensor, **_unused: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """History of the TARGET channels, up to the forecast origin: values, observed, real [N, T]."""
        origin = forecast_origin(padding_mask, lengths)
        targets = channel_roles == Role.TARGET
        return (input_values[..., :origin][targets], input_mask[..., :origin][targets],
                padding_mask[..., :origin][targets])

    def forward(
        self,
        input_values: Tensor,
        input_mask: Tensor,
        padding_mask: Tensor,
        channel_roles: Tensor,
        lengths: Tensor,
        horizon: int | None = None,
        **_unused: Tensor,
    ) -> dict[str, Tensor]:
        """Batch from ``split_batch`` -> ``prediction`` [B, C, horizon] (the median,
        normalized space, zero on non-target channels), ``quantiles`` [B, C, horizon, Q]
        and ``target_channels`` [B, C]."""
        leaked = [k for k in FORBIDDEN_INPUTS if k in _unused]
        if leaked:
            raise ValueError(f"labels passed to model.forward: {leaked} (use split_batch)")
        origin = forecast_origin(padding_mask, lengths)
        if horizon is None:
            horizon = input_values.shape[-1] - origin

        targets = channel_roles == Role.TARGET
        x, observed, real = self.target_history(input_values, input_mask, padding_mask, channel_roles, lengths)

        steps: list[Tensor] = []
        done = 0
        while done < horizon:
            y = self.forecast_series(x, observed, real, horizon - done)
            steps.append(y)
            done += y.shape[1]
            if done < horizon:  # rollout: the median becomes observed history
                y_point = y[..., self.median_index]
                ones = torch.ones_like(y_point, dtype=torch.bool)
                x = torch.cat([x, y_point], -1)
                observed, real = torch.cat([observed, ones], -1), torch.cat([real, ones], -1)
        pred = torch.cat(steps, 1)[:, :horizon]  # [N, horizon, Q]

        B, C = channel_roles.shape
        full = pred.new_zeros(B, C, horizon, self.n_outputs)
        full[targets] = pred
        return {"prediction": full[..., self.median_index], "quantiles": full, "target_channels": targets}
