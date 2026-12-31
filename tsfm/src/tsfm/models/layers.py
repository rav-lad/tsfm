"""Building blocks of the patch forecaster (``forecaster.py``): residual MLP, SwiGLU, RoPE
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
    from .forecaster import ModelConfig

FORBIDDEN_INPUTS = ("target_future", "loss_mask")
# the 9 levels of GIFT-Eval's CRPS (mean weighted quantile loss): no interpolation needed
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# 21-level grid (Timestral / Chronos-2 style): exact superset of QUANTILES, adds tail supervision
QUANTILES_21 = (
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
    0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
)
# 41-level uniform-0.025 + tails grid: exact symmetric superset of QUANTILES & QUANTILES_21
QUANTILES_41 = (
    0.01, 0.025, 0.05, 0.075,
    0.1, 0.125, 0.15, 0.175,
    0.2, 0.225, 0.25, 0.275,
    0.3, 0.325, 0.35, 0.375,
    0.4, 0.425, 0.45, 0.475,
    0.5,
    0.525, 0.55, 0.575, 0.6,
    0.625, 0.65, 0.675, 0.7,
    0.725, 0.75, 0.775, 0.8,
    0.825, 0.85, 0.875, 0.9,
    0.925, 0.95, 0.975, 0.99,
)


def rms_norm_fused(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Fused RMSNorm casting weight to ``x.dtype`` under AMP so CUDA never falls back to unfused fp32."""
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


class FusedRMSNorm(nn.Module):
    """Drop-in ``nn.RMSNorm`` replacement with matched bf16/fp16 weight cast for fused CUDA kernels."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (int(normalized_shape),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape[0]))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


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
    """Rotary embedding on the last dim of ``x`` [N, heads, P, head_dim].
    ``positions`` may be [P] (shared across batch) or [N, P] (per-sequence)."""
    half = x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = positions.to(torch.float32)[..., None] * freqs  # [P, half] or [N, P, half]
    if angles.ndim == 3:
        angles = angles[:, None, :, :]  # [N, 1, P, half]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def partial_rope(x: Tensor, positions: Tensor, base: float, rotary_fraction: float = 0.5) -> Tensor:
    """Partial RoPE (Timestral Sec. 3.3): rotate the first ``rotary_fraction`` of each head's dims."""
    hd = x.shape[-1]
    rot_dim = int(hd * rotary_fraction)
    rot_dim = max(2, rot_dim - (rot_dim % 2))
    if rot_dim >= hd:
        return rope(x, positions, base)
    return torch.cat([rope(x[..., :rot_dim], positions, base), x[..., rot_dim:]], dim=-1)


class PerDimScale(nn.Module):
    """Toto 2.0 / TimesFM 2.5 learned per-dimension query scaling (beats QK-Norm on 10M proxy)."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(head_dim))
        self._inv_softplus_zero = 1.0 / float(F.softplus(torch.tensor(0.0)).item())

    def forward(self, q: Tensor) -> Tensor:
        s = (F.softplus(self.scale) * self._inv_softplus_zero).to(q.dtype)
        return q * s


class V8Block(nn.Module):
    """TSFM V8 Transformer block combining proven 2026 compact-TSFM upgrades:

    - ``FusedRMSNorm`` (eliminates bf16/fp32 dtype fallback warnings & hits fused CUDA kernels)
    - ``PerDimScale`` query scaling (Toto 2.0 Round 1 winner over QK-Norm)
    - Partial RoPE (50% head dims, Timestral Sec. 3.3)
    - Sigmoid elementwise attention output gating (Timestral Sec. 3.3, prevents attention sinks)
    - ``Value Residual`` (``v_l = mix * v_l + (1 - mix) * v_0``, Tafsut Table 16)
    - Bias on attention projections only, 0 bias on SwiGLU, 0 dropout (Toto 2.0 + Timestral)
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.layer_idx = int(layer_idx)
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.rope_base = cfg.rope_base
        self.rotary_fraction = float(getattr(cfg, "rotary_fraction", 0.5))

        self.norm1 = FusedRMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.attn_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.per_dim_scale = PerDimScale(self.head_dim)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        # Value residual scalar (Tafsut Table 16): sigmoid(2.2) ~= 0.90 current, 0.10 layer-0 residual
        if layer_idx > 0:
            self.v_res_logit = nn.Parameter(torch.tensor(2.2))
        else:
            self.v_res_logit = None

        self.norm2 = FusedRMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        pos_h: Tensor,
        pos_z: Tensor,
        ctx_mask: Tensor | None,
        z_mask: Tensor,
        v0: Tensor | None = None,
        causal_ctx: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        N, P, D = h.shape
        K = z.shape[1]
        H = self.n_heads
        hd = self.head_dim

        hz = torch.cat([h, z], dim=1)
        x_norm = self.norm1(hz)
        qkv = self.qkv(x_norm).view(N, P + K, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Value Residual (layer 0 produces v0; layers >= 1 blend v_l with v0)
        if v0 is None:
            v0_out = v
        else:
            v0_out = v0
            if self.v_res_logit is not None:
                alpha = torch.sigmoid(self.v_res_logit).to(v.dtype)
                v = alpha * v + (1.0 - alpha) * v0

        q = self.per_dim_scale(q)
        pos = torch.cat([pos_h, pos_z], dim=0)
        q = partial_rope(q, pos, self.rope_base, self.rotary_fraction)
        k = partial_rope(k, pos, self.rope_base, self.rotary_fraction)

        qh, qz = q[:, :, :P], q[:, :, P:]
        kh, vh = k[:, :, :P], v[:, :, :P]

        # Context stream: strictly causal for Tiled DHF (hits FlashAttention-2 with is_causal=True!)
        if causal_ctx:
            if ctx_mask is None:
                oh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
            else:
                oh = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=ctx_mask)
        else:
            if ctx_mask is None:
                oh = F.scaled_dot_product_attention(qh, kh, vh)
            else:
                oh = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=ctx_mask[:, None, None, :])

        # Prediction stream (tiled interior blocks + future horizon block)
        oz = F.scaled_dot_product_attention(qz, k, v, attn_mask=z_mask)

        o = torch.cat([oh, oz], dim=2).transpose(1, 2).reshape(N, P + K, D)
        gate = torch.sigmoid(self.attn_gate(x_norm))
        hz = hz + self.out(o * gate)
        hz = hz + self.ffn(self.norm2(hz))
        return hz[:, :P], hz[:, P:], v0_out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.rope_base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, h: Tensor, positions: Tensor, key_mask: Tensor) -> Tensor:
        N, P, D = h.shape
        q, k, v = self.qkv(h).view(N, P, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = rope(q, positions, self.rope_base), rope(k, positions, self.rope_base)
        # key_mask [N, P]: True = real patch. Bidirectional: the whole history is known.
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        return self.out(o.transpose(1, 2).reshape(N, P, D))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = FusedRMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = FusedRMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, h: Tensor, positions: Tensor, key_mask: Tensor) -> Tensor:
        h = h + self.attn(self.norm1(h), positions, key_mask)
        return h + self.ffn(self.norm2(h))


class GroupAttention(nn.Module):
    """Cross-channel self-attention across variates of the same episode at each patch position.

    Uses a LayerScale-style zero-initialized vector gate ``tanh(gate)`` so at initialization
    the residual contribution is bit-for-bit zero (exact preservation of univariate pretrained
    weights) while every feature dimension immediately receives non-zero gradients on step 1.
    Episodes with a single valid channel receive an exact zero residual regardless of batch
    channel padding, ensuring exact train/eval consistency for univariate series.
    """

    def __init__(self, cfg: ModelConfig, gate_init: float = 0.0) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.norm = FusedRMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate = nn.Parameter(torch.full((cfg.d_model,), float(gate_init)))

    def forward(self, hz_valid: Tensor, valid_ch: Tensor) -> Tensor:
        """``hz_valid`` [N_valid, T, D], ``valid_ch`` [B, C] bool -> [N_valid, T, D]."""
        B, C = valid_ch.shape
        if C <= 1:
            return hz_valid
        has_group = valid_ch.sum(dim=-1) > 1  # [B]
        if not bool(has_group.any()):
            return hz_valid

        _, T, D = hz_valid.shape
        H = self.n_heads
        hd = D // H

        # Scatter valid channels into dense [B, C, T, D], then slice only grouped batch items
        # so single-channel items incur zero cross-channel compute and padded channels never
        # see an all-False SDPA key mask.
        dense = hz_valid.new_zeros(B, C, T, D)
        dense[valid_ch] = hz_valid

        grp_x = dense[has_group]  # [Bg, C, T, D]
        grp_mask = valid_ch[has_group]  # [Bg, C], every row has >= 2 True
        Bg = grp_x.shape[0]

        y = self.norm(grp_x).transpose(1, 2).reshape(Bg * T, C, D)
        qkv = self.qkv(y).view(Bg * T, C, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = grp_mask[:, None, :].expand(Bg, T, C).reshape(Bg * T, 1, 1, C)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = self.out(o.transpose(1, 2).reshape(Bg * T, C, D)).view(Bg, T, C, D).transpose(1, 2)

        delta = torch.tanh(self.gate).to(o.dtype) * o
        delta = delta * grp_mask[:, :, None, None].to(o.dtype)

        out_dense = delta.new_zeros(B, C, T, D)
        out_dense[has_group] = delta
        return hz_valid + out_dense[valid_ch].to(hz_valid.dtype)


class AsymmetricBlock(nn.Module):
    """Unified Transformer block with asymmetric context/future attention.

    Context patches ``h`` [N, P, D] attend bidirectionally ONLY over ``h`` (never
    polluted by the number of future queries ``K``). Future queries ``z`` [N, K, D]
    attend over all real context patches plus causally over future queries ``0..j``.
    Both streams share the exact same norm, QKV, output and SwiGLU weights, so
    every future query benefits from the full depth of the network while remaining
    strictly invariant to ``K`` (horizon=48 matches horizon=1024[:, :48]).

    When ``use_group_attn=True``, an optional zero-init gated ``GroupAttention``
    sub-layer exchanges information across valid variates of the same episode at
    each patch position independently (preserving strict ``K``-invariance).
    """

    def __init__(self, cfg: ModelConfig, use_group_attn: bool = False, gate_init: float = 0.0) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.rope_base = cfg.rope_base
        self.norm1 = FusedRMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.group_attn = GroupAttention(cfg, gate_init=gate_init) if use_group_attn else None
        self.norm2 = FusedRMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        pos_h: Tensor,
        pos_z: Tensor,
        key_mask: Tensor | None,
        z_mask: Tensor,
        valid_ch: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        N, P, D = h.shape
        K = z.shape[1]
        H = self.n_heads
        hd = D // H

        hz = torch.cat([h, z], dim=1)
        qkv = self.qkv(self.norm1(hz)).view(N, P + K, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pos = torch.cat([pos_h, pos_z], dim=0)
        q = rope(q, pos, self.rope_base)
        k = rope(k, pos, self.rope_base)

        qh, qz = q[:, :, :P], q[:, :, P:]
        kh, vh = k[:, :, :P], v[:, :, :P]

        # Context: pure bidirectional self-attention over history only.
        # When key_mask is None (all patches real), attn_mask=None hits FlashAttention-2 directly!
        if key_mask is None:
            oh = F.scaled_dot_product_attention(qh, kh, vh)
        else:
            oh = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=key_mask[:, None, None, :])
        # Queries: cross-attention over context + causal self-attention over future queries
        oz = F.scaled_dot_product_attention(qz, k, v, attn_mask=z_mask)

        o = torch.cat([oh, oz], dim=2).transpose(1, 2).reshape(N, P + K, D)
        hz = hz + self.out(o)
        if self.group_attn is not None and valid_ch is not None:
            hz = self.group_attn(hz, valid_ch)
        hz = hz + self.ffn(self.norm2(hz))
        return hz[:, :P], hz[:, P:]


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
        x = input_values[..., :origin][targets]
        observed = input_mask[..., :origin][targets]
        real = padding_mask[..., :origin][targets]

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
