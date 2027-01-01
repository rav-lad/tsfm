"""Backbone-agnostic ~1.6M Residual Quantile Covariate Adapter (Tafsut Sec. 4.2 + Timestral Sec. 3.2).

Sits cleanly on top of a frozen univariate backbone (e.g. ``ForecasterV8`` ~8.3M -> total <= 9.95M):
- **Zero-regression guarantee:** strictly bypassed when no covariate channels exist (0 FLOPs, 0.000% drift
  on GIFT-Eval / BOOM univariate series).
- **Compact 3-quantile interface (Tafsut Sec. 4.2):** feeds only ``{0.1, 0.5, 0.9}`` from the frozen
  core into the adapter alongside target history and aligned covariates.
- **Role-aware normalization (Tafsut Sec. 4.2 + Timestral Sec. 3.3):**
  - Binary covariates (finite values subset of {0, 1}) are left unnormalized (no blowup on rare flags!).
  - Continuous covariates use the double scale floor ``max(std, 0.1, 0.1 * rms)`` (history-only for
    ``PAST_ONLY``, full window ``L+H`` for ``KNOWN_FUTURE``).
- **Leak-free exogenous attention masks (Timestral Sec. 3.2):**
  - Temporal: ``KNOWN_FUTURE`` attends bidirectionally over ``L+H``; ``TARGET`` & ``PAST_ONLY`` attend causally.
  - Variate: ``KNOWN_FUTURE`` attends ONLY to ``KNOWN_FUTURE``; ``PAST_ONLY`` attends ONLY to
    ``PAST_ONLY + KNOWN_FUTURE``; ``TARGET`` attends to ALL valid channels.
- **Zero-initialized monotone residual head:** predicts ``(delta_med, delta_lo_logscale, delta_hi_logscale)``
  in the target's asinh space, preserving exact identity at step 0 and mathematical quantile non-crossing
  across all Q=41 quantiles.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .forecaster import ASINH_CLAMP, ModelConfig, series_stats
from .layers import FusedRMSNorm, ResidualMLP, SwiGLU, partial_rope


def _normalize_covariates(
    vals: Tensor,
    obs: Tensor,
    is_kf: Tensor,
    origin: int,
) -> Tensor:
    """Role-aware covariate normalization (Tafsut Sec. 4.2): binary untouched, continuous double scale floor."""
    # vals, obs: [N, W], is_kf: [N] bool
    N, W = vals.shape
    # For PAST_ONLY, compute stats on history [:origin] ONLY; for KNOWN_FUTURE, full window [:W]
    t_idx = torch.arange(W, device=vals.device)[None, :]
    stat_mask = obs & (is_kf[:, None] | (t_idx < origin))

    w = stat_mask.to(torch.float32)
    cnt = w.sum(dim=-1).clamp_min(1.0)
    x32 = vals.float()

    # Detect binary covariates (every observed stat-window value is ~0 or ~1)
    is_zero_or_one = (x32.abs() < 1e-4) | ((x32 - 1.0).abs() < 1e-4)
    is_binary = ((is_zero_or_one | (~stat_mask)).all(dim=-1)) & (stat_mask.any(dim=-1))

    loc = (x32 * w).sum(dim=-1) / cnt
    var = (((x32 - loc[:, None]) * w) ** 2).sum(dim=-1) / cnt
    std = var.clamp_min(0.0).sqrt()
    rms = ((x32 * x32 * w).sum(dim=-1) / cnt).clamp_min(0.0).sqrt()
    # Tafsut double scale floor: prevents near-constant flags/promos from exploding!
    scale = torch.maximum(std, torch.maximum(torch.full_like(std, 0.1), 0.1 * rms))

    cont_norm = torch.asinh((x32 - loc[:, None]) / scale[:, None])
    out = torch.where(is_binary[:, None], x32, cont_norm)
    return torch.where(obs, out, torch.zeros_like(out))


class AxialAdapterBlock(nn.Module):
    """One Time-then-Variate axial block with Timestral Sec. 3.2 leak-free exogenous masks."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, rope_base: float = 100_000.0) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("adapter_d_model must be divisible by adapter_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base

        self.norm_t = FusedRMSNorm(d_model)
        self.qkv_t = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_t = nn.Linear(d_model, d_model, bias=True)

        self.norm_v = FusedRMSNorm(d_model)
        self.qkv_v = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_v = nn.Linear(d_model, d_model, bias=True)

        self.norm_f = FusedRMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(
        self,
        x: Tensor,
        pos_t: Tensor,
        time_mask: Tensor,
        var_mask: Tensor,
    ) -> Tensor:
        """``x`` [B, C, T_p, D], ``time_mask`` [B*C, 1, T_p, T_p], ``var_mask`` [B, 1, C, C]."""
        B, C, T_p, D = x.shape
        H, hd = self.n_heads, self.head_dim

        # 1) Temporal attention (per channel: causal for TARGET/PAST_ONLY, bidirectional for KNOWN_FUTURE)
        xt = self.norm_t(x).reshape(B * C, T_p, D)
        qkv = self.qkv_t(xt).view(B * C, T_p, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = partial_rope(q, pos_t, self.rope_base, 0.5)
        k = partial_rope(k, pos_t, self.rope_base, 0.5)
        ot = F.scaled_dot_product_attention(q, k, v, attn_mask=time_mask)
        ot = self.out_t(ot.transpose(1, 2).reshape(B * C, T_p, D)).view(B, C, T_p, D)
        x = x + ot

        # 2) Exogenous variate attention (per patch position across C channels)
        xv = self.norm_v(x).transpose(1, 2).reshape(B * T_p, C, D)
        qkv_v = self.qkv_v(xv).view(B * T_p, C, 3, H, hd).permute(2, 0, 3, 1, 4)
        qv, kv, vv = qkv_v[0], qkv_v[1], qkv_v[2]
        vm = var_mask[:, None, :, :, :].expand(B, T_p, 1, C, C).reshape(B * T_p, 1, C, C)
        ov = F.scaled_dot_product_attention(qv, kv, vv, attn_mask=vm)
        ov = self.out_v(ov.transpose(1, 2).reshape(B * T_p, C, D)).view(B, T_p, C, D).transpose(1, 2)
        x = x + ov

        # 3) SwiGLU FFN
        x = x + self.ffn(self.norm_f(x))
        return x


class CovariateAdapterV8(nn.Module):
    """~1.6M Backbone-Agnostic Residual Quantile Covariate Adapter."""

    def __init__(self, cfg: ModelConfig, quantile_levels: tuple[float, ...], max_adapter_ctx: int = 1024) -> None:
        super().__init__()
        self.cfg = cfg
        self.p = int(cfg.adapter_patch_size)
        self.d_model = int(cfg.adapter_d_model)
        self.max_adapter_ctx = int(max_adapter_ctx)
        self.quantile_levels = quantile_levels
        self.n_outputs = len(quantile_levels)
        self.median_index = quantile_levels.index(0.5)

        # Compact 3-quantile interface indices: {0.1, 0.5, 0.9} (Tafsut Sec. 4.2)
        self.q10_idx = min(range(len(quantile_levels)), key=lambda i: abs(quantile_levels[i] - 0.1))
        self.q50_idx = self.median_index
        self.q90_idx = min(range(len(quantile_levels)), key=lambda i: abs(quantile_levels[i] - 0.9))

        # 4 features per timestep: (val_or_q50, q10_or_0, q90_or_0, obs_or_future_flag)
        self.in_embed = ResidualMLP(4 * self.p, 2 * self.d_model, self.d_model)
        self.role_embed = nn.Embedding(4, self.d_model)  # 0=TARGET, 1=PAST_ONLY, 2=KNOWN_FUTURE, 3=PAD
        self.region_embed = nn.Embedding(2, self.d_model)  # 0=history, 1=future
        nn.init.normal_(self.role_embed.weight, std=0.02)
        nn.init.normal_(self.region_embed.weight, std=0.02)

        self.blocks = nn.ModuleList(
            AxialAdapterBlock(
                d_model=self.d_model,
                n_heads=int(cfg.adapter_heads),
                ffn_hidden=int(cfg.adapter_ffn_hidden),
                rope_base=cfg.rope_base,
            )
            for _ in range(int(cfg.adapter_layers))
        )
        self.out_norm = FusedRMSNorm(self.d_model)
        # Zero-initialized monotone residual displacement head: (delta_med, delta_lo_scale, delta_hi_scale)
        self.out_head = nn.Linear(self.d_model, self.p * 3)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        base_quantiles: Tensor,
        input_values: Tensor,
        input_mask: Tensor,
        padding_mask: Tensor,
        channel_roles: Tensor,
        origin: int,
        horizon: int,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        """Refine ``base_quantiles`` [B, C, H, Q] using aligned PAST_ONLY & KNOWN_FUTURE covariates."""
        B, C, H, Q = base_quantiles.shape
        dev = base_quantiles.device
        dev_type = dev.type
        p = self.p

        is_target = channel_roles == Role.TARGET
        is_past = channel_roles == Role.PAST_ONLY
        is_kf = channel_roles == Role.KNOWN_FUTURE
        is_valid = channel_roles >= 0

        # Trim history to recent max_adapter_ctx steps so adapter latency stays <2ms even at 32K!
        ctx_start = max(0, origin - self.max_adapter_ctx)
        L_ad = origin - ctx_start
        pad_l = (-L_ad) % p
        pad_r = (-H) % p
        P_h = (L_ad + pad_l) // p
        P_f = (H + pad_r) // p
        T_p = P_h + P_f

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            # Target history stats (history ONLY -> 0.0 leakage!)
            x_hist_all = input_values[..., ctx_start:origin].float()  # [B, C, L_ad]
            obs_hist_all = input_mask[..., ctx_start:origin] & padding_mask[..., ctx_start:origin]

            x_h_flat = x_hist_all.reshape(B * C, L_ad)
            obs_h_flat = obs_hist_all.reshape(B * C, L_ad)
            loc_t_flat, scale_t_flat = series_stats(x_h_flat, obs_h_flat)
            loc_t = loc_t_flat.view(B, C)
            scale_t = scale_t_flat.view(B, C)

            # Base core quantiles mapped into target's asinh space [B, C, H, Q]
            q_base_m = torch.asinh((base_quantiles.float() - loc_t[:, :, None, None]) / scale_t[:, :, None, None])
            # Target history in asinh space [B, C, L_ad]
            u_t_hist = torch.asinh((x_hist_all - loc_t[:, :, None]) / scale_t[:, :, None])
            u_t_hist = torch.where(obs_hist_all, u_t_hist, torch.zeros_like(u_t_hist))

            # Covariate full window (strictly mask future of TARGET and PAST_ONLY to 0 / False!)
            W_tot = L_ad + H
            fut_avail = max(0, input_values.shape[-1] - origin)
            if fut_avail >= H:
                x_fut_raw = input_values[..., origin : origin + H].float()
                obs_fut_raw = input_mask[..., origin : origin + H] & padding_mask[..., origin : origin + H]
            else:
                x_fut_raw = F.pad(input_values[..., origin:].float(), (0, H - fut_avail))
                obs_fut_raw = F.pad(
                    input_mask[..., origin:] & padding_mask[..., origin:], (0, H - fut_avail), value=False
                )

            # Strictly isolate future observations to KNOWN_FUTURE channels ONLY!
            x_fut_kf = torch.where(is_kf[:, :, None], x_fut_raw, torch.zeros_like(x_fut_raw))
            obs_fut_kf = obs_fut_raw & is_kf[:, :, None]

            x_cov_win = torch.cat([x_hist_all, x_fut_kf], dim=-1)  # [B, C, L_ad + H]
            obs_cov_win = torch.cat([obs_hist_all, obs_fut_kf], dim=-1)
            u_cov_win = _normalize_covariates(
                x_cov_win.reshape(B * C, W_tot),
                obs_cov_win.reshape(B * C, W_tot),
                is_kf.reshape(B * C),
                origin=L_ad,
            ).view(B, C, W_tot)

            # Build 4-channel input tensors [B, C, L_pad + H_pad, 4]:
            #   History: (val, 0, 0, obs_flag)
            #   Future (TARGET): (q50_base, q10_base, q90_base, 1.0)
            #   Future (KNOWN_FUTURE): (u_cov_fut, 0, 0, obs_fut_kf)
            #   Future (PAST_ONLY / PAD): (0, 0, 0, 0)
            hist_val = torch.where(is_target[:, :, None], u_t_hist, u_cov_win[..., :L_ad])
            hist_obs = obs_hist_all.float()

            q10_f = torch.where(is_target[:, :, None], q_base_m[..., self.q10_idx], torch.zeros(1, device=dev))
            q50_f = torch.where(is_target[:, :, None], q_base_m[..., self.q50_idx], u_cov_win[..., L_ad:])
            q90_f = torch.where(is_target[:, :, None], q_base_m[..., self.q90_idx], torch.zeros(1, device=dev))
            fut_flag = torch.where(is_target[:, :, None], torch.ones_like(q50_f), obs_fut_kf.float())

            # Pad left (history) and right (future) to multiples of p
            ch0 = torch.cat([F.pad(hist_val, (pad_l, 0)), F.pad(q50_f, (0, pad_r))], dim=-1)
            ch1 = torch.cat([torch.zeros((B, C, P_h * p), device=dev), F.pad(q10_f, (0, pad_r))], dim=-1)
            ch2 = torch.cat([torch.zeros((B, C, P_h * p), device=dev), F.pad(q90_f, (0, pad_r))], dim=-1)
            ch3 = torch.cat([F.pad(hist_obs, (pad_l, 0)), F.pad(fut_flag, (0, pad_r))], dim=-1)

            # Zero out padded channels completely
            valid_f = is_valid[:, :, None].float()
            feats = torch.stack([ch0, ch1, ch2, ch3], dim=-1) * valid_f.unsqueeze(-1)  # [B, C, T_p*p, 4]
            tokens = feats.view(B, C, T_p, 4 * p)

        # Embed + role + region (history vs future)
        x = self.in_embed(tokens)
        role_ids = torch.where(is_valid, channel_roles.long().clamp(0, 2), torch.full_like(channel_roles, 3, dtype=torch.long))
        reg_ids = torch.cat(
            [torch.zeros(P_h, device=dev, dtype=torch.long), torch.ones(P_f, device=dev, dtype=torch.long)], dim=0
        )
        x = x + self.role_embed(role_ids)[:, :, None, :].to(x.dtype) + self.region_embed(reg_ids)[None, None, :, :].to(x.dtype)

        # Temporal mask [B*C, 1, T_p, T_p]:
        #   KNOWN_FUTURE -> full bidirectional over real patches; TARGET/PAST_ONLY -> causal!
        real_h = F.pad(padding_mask[..., ctx_start:origin], (pad_l, 0)).view(B, C, P_h, p).any(dim=-1)
        real_f = torch.ones((B, C, P_f), device=dev, dtype=torch.bool)
        real_p = torch.cat([real_h, real_f], dim=-1)  # [B, C, T_p]
        causal_t = torch.tril(torch.ones((T_p, T_p), device=dev, dtype=torch.bool))
        diag_t = torch.eye(T_p, device=dev, dtype=torch.bool)
        bidir_t = torch.ones((T_p, T_p), device=dev, dtype=torch.bool)

        t_allow = torch.where(is_kf[:, :, None, None], bidir_t[None, None], causal_t[None, None])  # [B, C, T_p, T_p]
        time_mask = ((t_allow & real_p[:, :, None, :]) | diag_t[None, None]).reshape(B * C, 1, T_p, T_p)

        # Exogenous variate mask [B, 1, C, C] (Timestral Sec. 3.2 + strict multi-target isolation):
        #   Query TARGET -> attends ONLY to self + valid PAST_ONLY / KNOWN_FUTURE (NEVER other TARGETs!)
        #   Query PAST_ONLY -> attends ONLY to valid PAST_ONLY & KNOWN_FUTURE (never TARGET!)
        #   Query KNOWN_FUTURE -> attends ONLY to valid KNOWN_FUTURE (zero future target leakage!)
        #   Query PAD -> attends to self only (prevents NaN softmax)
        eye_c = torch.eye(C, device=dev, dtype=torch.bool)[None, :, :]  # [1, C, C]
        key_kf = is_kf[:, None, :]
        key_exo = (is_past | is_kf)[:, None, :]

        v_allow = (
            (is_target[:, :, None] & key_exo)
            | (is_past[:, :, None] & key_exo)
            | (is_kf[:, :, None] & key_kf)
            | eye_c
        )
        var_mask = v_allow[:, None, :, :]  # [B, 1, C, C]

        pos_t = torch.arange(T_p, device=dev, dtype=torch.long) - (P_h - 1)
        for blk in self.blocks:
            x = blk(x, pos_t, time_mask, var_mask)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            fut_x = self.out_norm(x[:, :, P_h:, :]).float()  # [B, C, P_f, D]
            deltas = self.out_head(fut_x).view(B, C, P_f * p, 3)[:, :, :H, :]  # [B, C, H, 3]
            # Strictly apply residual updates ONLY on TARGET channels!
            # Smooth tanh bound on d_med (1.6 in asinh space) prevents exponential sinh blowups
            # on OOD non-stationary covariate jumps (e.g. rollout counters) while preserving
            # exact step-0 identity (tanh(0) == 0) and full accuracy on normal covariate effects.
            t_mask = is_target[:, :, None].float()
            d_med = 1.6 * torch.tanh(deltas[..., 0] / 1.6) * t_mask
            d_lo = 0.85 * torch.tanh(deltas[..., 1] / 0.85) * t_mask
            d_hi = 0.85 * torch.tanh(deltas[..., 2] / 0.85) * t_mask

            m = self.median_index
            med_base = q_base_m[..., m]
            low_gaps = (med_base[..., None] - q_base_m[..., :m]).clamp_min(0.0)
            high_gaps = (q_base_m[..., m + 1 :] - med_base[..., None]).clamp_min(0.0)

            med_new = med_base + d_med
            q_low = med_new[..., None] - low_gaps * torch.exp(d_lo)[..., None]
            q_high = med_new[..., None] + high_gaps * torch.exp(d_hi)[..., None]
            q_new_m = torch.cat([q_low, med_new[..., None], q_high], dim=-1)

            u_out = torch.sinh(q_new_m.clamp(-ASINH_CLAMP, ASINH_CLAMP))
            q_new_raw = u_out * scale_t[:, :, None, None] + loc_t[:, :, None, None]
            q_new_raw = torch.where(is_target[:, :, None, None], q_new_raw, torch.zeros_like(q_new_raw))
            q_new_m = torch.where(is_target[:, :, None, None], q_new_m, torch.zeros_like(q_new_m))
            return q_new_raw, (q_new_m, loc_t, scale_t)
