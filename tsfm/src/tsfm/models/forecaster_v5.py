"""TSFM v5 — Causal Decoupled Horizon Forecasting (DHF) + Context GroupAttention.

Key design (inspired by Timestral DHF + Chronos-2 GroupAttention, compact ~10M params):
1. **Strict causal prefix normalization (`fp64` cumsum shifted by first observed value):**
   Every context patch ``p`` is normalized using ONLY observations in ``0 .. (p+1)*patch_size - 1``,
   alongside causal sliding local-window normalization, causal first-difference velocity ``du``,
   and 2 causal drift scalars ``(d_loc, d_log_scale)``.
2. **Causal context encoder + alternating Context GroupAttention:**
   Context patches ``h`` attend strictly causally over history (``j <= i``) and exchange cross-variate
   information at position ``p`` independently (never leaking future steps across variates).
   Theorem: ``h[:, p]`` on a full sequence is mathematically identical to ``h[:, -1]`` on the prefix
   truncated at ``(p+1)*patch_size``!
3. **True Decoupled Horizon Forecasting (DHF) multi-origin training:**
   - Main future queries ``z_main`` (up to ``max_horizon``) attend over all real context patches at
     origin ``P - 1`` and causally over earlier queries (strict ``K``-invariance).
   - During training, ``M = dhf_n_origins`` extra interior origins ``p_0 .. p_{M-1}`` (covering short
     and medium contexts inside every episode) simultaneously run through the **exact same**
     Transformer blocks, ``query``, ``query_pos[:K_s]``, ``pred_norm``, ``head`` and ``out_conv``
     with strictly causal masks ``j <= p_m``.
   - A lightweight auxiliary dense head predicts the next ``dhf_aux_patches * patch_size`` steps at
     **every** valid context patch ``p``, delivering ~100x denser short-horizon gradients per step.
4. **Zero inference overhead:** At eval time, only ``z_main`` runs (single pass, exact ``K``-invariance).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .forecaster import ASINH_CLAMP, ModelConfig
from .layers import (
    FORBIDDEN_INPUTS,
    GroupAttention,
    ResidualMLP,
    SeriesForecaster,
    SwiGLU,
    check_quantiles,
    forecast_origin,
    rope,
)


def causal_prefix_features(
    x: Tensor,
    observed: Tensor,
    real: Tensor,
    patch_size: int,
    local_window: int,
    dual_scale: bool = True,
    diff_channel: bool = True,
) -> dict[str, Tensor]:
    """Build strictly causal patch tokens and per-patch normalization stats in fp32/fp64.

    Inputs: ``x``, ``observed``, ``real`` of shape ``[N, T]`` (already left-padded to a multiple
    of ``patch_size`` so patch ``P - 1`` ends at the forecast origin).

    Every output at patch index ``p`` depends ONLY on time steps ``0 .. (p+1)*patch_size - 1``
    and is strictly invariant to any affine rescaling applied to ``x`` (such as RobustScaler).
    """
    N, T = x.shape
    p = patch_size
    P = T // p
    obs = observed & real
    x32 = x.float()

    # Anchor shift for fp64 cumsum variance: earliest observed value per row (strictly causal:
    # for any patch p with cnt > 0, first_idx <= (p+1)*p - 1).
    any_obs = obs.any(dim=-1)
    first_idx = obs.to(torch.int8).argmax(dim=-1)
    x0 = torch.where(any_obs, x32.gather(1, first_idx[:, None])[:, 0], torch.zeros(N, device=x.device))

    x64 = x32.to(torch.float64)
    x0_64 = x0.to(torch.float64)
    w64 = obs.to(torch.float64)
    dx64 = torch.where(obs, x64 - x0_64[:, None], torch.zeros_like(x64))

    cnt_p = w64.cumsum(dim=-1)[:, p - 1 :: p]  # [N, P]
    s1_p = dx64.cumsum(dim=-1)[:, p - 1 :: p]  # [N, P]
    s2_p = (dx64 * dx64).cumsum(dim=-1)[:, p - 1 :: p]  # [N, P]

    has_p = cnt_p > 0.5
    n_safe = cnt_p.clamp_min(1.0)
    mean_dx = s1_p / n_safe
    var_p = (s2_p / n_safe - mean_dx * mean_dx).clamp_min(0.0)
    loc_p = torch.where(has_p, x0_64[:, None] + mean_dx, torch.zeros_like(s1_p)).float()
    std_p = var_p.sqrt().float()
    scale_p = torch.where(has_p & (std_p >= 1e-6), std_p, torch.ones_like(std_p))

    x_patch = x32.view(N, P, p)
    obs_patch = obs.view(N, P, p)
    u_patch = torch.asinh((x_patch - loc_p[:, :, None]) / scale_p[:, :, None])
    u_patch_clean = torch.where(obs_patch, u_patch, torch.zeros_like(u_patch))

    parts = [u_patch_clean]

    if dual_scale:
        w_patches = max(1, local_window // p)
        if w_patches < P:
            cnt_w = cnt_p - F.pad(cnt_p[:, :-w_patches], (w_patches, 0))
            s1_w = s1_p - F.pad(s1_p[:, :-w_patches], (w_patches, 0))
            s2_w = s2_p - F.pad(s2_p[:, :-w_patches], (w_patches, 0))
        else:
            cnt_w, s1_w, s2_w = cnt_p, s1_p, s2_p
        has_w = cnt_w > 0.5
        nw_safe = cnt_w.clamp_min(1.0)
        mw_dx = s1_w / nw_safe
        var_w = (s2_w / nw_safe - mw_dx * mw_dx).clamp_min(0.0)
        loc_w = torch.where(has_w, (x0_64[:, None] + mw_dx).float(), loc_p)
        std_w = var_w.sqrt().float()
        scale_w = torch.where(has_w & (std_w >= 1e-6), std_w, scale_p)
        u_loc = torch.asinh((x_patch - loc_w[:, :, None]) / scale_w[:, :, None])
        parts.append(torch.where(obs_patch, u_loc, torch.zeros_like(u_loc)))

    if diff_channel:
        x_prev = F.pad(x32[:, :-1], (1, 0)).view(N, P, p)
        obs_prev = F.pad(obs[:, :-1], (1, 0)).view(N, P, p)
        u_prev = torch.asinh((x_prev - loc_p[:, :, None]) / scale_p[:, :, None])
        du = torch.where(obs_patch & obs_prev, u_patch - u_prev, torch.zeros_like(u_patch))
        parts.append(du)

    parts.append(obs_patch.float())

    # Causal drift features: how the prefix mean/scale evolved from patch p-1 to patch p
    loc_prev = F.pad(loc_p[:, :-1], (1, 0))
    scale_prev = F.pad(scale_p[:, :-1], (1, 0), value=1.0)
    has_prev = F.pad(has_p[:, :-1], (1, 0), value=False)
    both_prev = has_p & has_prev
    d_loc = torch.where(both_prev, torch.asinh((loc_p - loc_prev) / scale_prev), torch.zeros_like(loc_p))
    d_scale = torch.where(both_prev, torch.log(scale_p / scale_prev).clamp(-5.0, 5.0), torch.zeros_like(scale_p))
    parts.append(d_loc[:, :, None])
    parts.append(d_scale[:, :, None])

    tokens = torch.cat(parts, dim=-1)  # [N, P, in_dim]
    key_mask = real.view(N, P, p).any(dim=-1)  # [N, P]

    # Exact causal last observed value at every patch boundary p (for level anchoring at every origin)
    step_idx = torch.arange(T, device=x.device)[None, :]
    obs_idx = torch.where(obs, step_idx, torch.full_like(step_idx, -1))
    last_idx_p = obs_idx.cummax(dim=-1).values[:, p - 1 :: p]  # [N, P]
    has_last = last_idx_p >= 0
    last_x_p = torch.where(has_last, x32.gather(1, last_idx_p.clamp_min(0)), torch.zeros_like(loc_p))
    last_u_p = torch.where(has_last, torch.asinh((last_x_p - loc_p) / scale_p), torch.zeros_like(loc_p))

    return {
        "tokens": tokens,
        "key_mask": key_mask,
        "loc_p": loc_p,
        "scale_p": scale_p,
        "last_u_p": last_u_p,
        "has_p": has_p,
    }


class CausalDHFBlock(nn.Module):
    """Causal context attention + optional Context GroupAttention + Decoupled Horizon query attention.

    - Context ``h`` [N, P, D] attends strictly causally over ``h`` (never sees ``z`` or future patches).
    - Optional ``GroupAttention`` operates on ``h`` across variates at each patch position ``p``
      independently (strictly preserving patch-level causality).
    - Future queries ``z`` [N, K_tot, D] (main origin + optional interior DHF origins during training)
      cross-attend to their respective causal context prefixes and causally within each query group.
    """

    def __init__(self, cfg: ModelConfig, use_group_attn: bool = False) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.rope_base = cfg.rope_base
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.group_attn = GroupAttention(cfg, gate_init=0.1) if use_group_attn else None
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        pos_h: Tensor,
        pos_z: Tensor,
        h_mask: Tensor | None,
        z_mask: Tensor,
        valid_ch: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        N, P, D = h.shape
        K_tot = z.shape[1]
        H = self.n_heads
        hd = D // H

        hz = torch.cat([h, z], dim=1)
        qkv = self.qkv(self.norm1(hz)).view(N, P + K_tot, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        qh, qz = q[:, :, :P], q[:, :, P:]
        kh, kz = k[:, :, :P], k[:, :, P:]
        vh = v[:, :, :P]

        qh = rope(qh, pos_h, self.rope_base)
        kh = rope(kh, pos_h, self.rope_base)
        qz = rope(qz, pos_z, self.rope_base)
        kz = rope(kz, pos_z, self.rope_base)

        # Causal context attention (h never attends to z or future patches).
        # When h_mask is None (all patches real), is_causal=True hits FlashAttention-2 directly!
        if h_mask is None:
            oh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        else:
            oh = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=h_mask)
        # Decoupled horizon queries attend to causal context prefixes + causal within each query group
        k_all = torch.cat([kh, kz], dim=2)
        oz = F.scaled_dot_product_attention(qz, k_all, v, attn_mask=z_mask)

        o = torch.cat([oh, oz], dim=2).transpose(1, 2).reshape(N, P + K_tot, D)
        hz = hz + self.out(o)
        h_new, z_new = hz[:, :P], hz[:, P:]
        if self.group_attn is not None and valid_ch is not None:
            h_new = self.group_attn(h_new, valid_ch)
        hz = torch.cat([h_new, z_new], dim=1)
        hz = hz + self.ffn(self.norm2(hz))
        return hz[:, :P], hz[:, P:]


class ForecasterV5(SeriesForecaster):
    """TSFM v5 (~10M params): Causal prefix norm + Decoupled Horizon Forecasting + Context GroupAttention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.max_horizon % cfg.patch_size:
            raise ValueError("max_horizon must be a multiple of patch_size")
        q = check_quantiles(cfg.quantiles)
        self.quantile_levels = q
        self.n_outputs = len(q)
        self.median_index = q.index(0.5)
        self.max_queries = cfg.max_horizon // cfg.patch_size
        self._train_aux: dict[str, Tensor] | None = None

        n_ch = 2 + int(cfg.dual_scale) + int(cfg.diff_channel)
        in_dim = n_ch * cfg.patch_size + 2  # +2 for causal (d_loc, d_log_scale) drift scalars
        self.embed = ResidualMLP(in_dim, cfg.embed_hidden, cfg.d_model)
        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.Parameter(0.02 * torch.randn(self.max_queries, cfg.d_model))
        self.blocks = nn.ModuleList(
            CausalDHFBlock(
                cfg,
                use_group_attn=cfg.group_attention and ((i + 1) % cfg.group_every == 0),
            )
            for i in range(cfg.n_layers)
        )
        self.pred_norm = nn.RMSNorm(cfg.d_model)
        self.head = ResidualMLP(cfg.d_model, cfg.head_hidden, cfg.patch_size * self.n_outputs)
        if cfg.out_conv_kernel > 0:
            self.out_conv = nn.Conv1d(
                self.n_outputs, self.n_outputs, kernel_size=cfg.out_conv_kernel, groups=self.n_outputs
            )
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)
        else:
            self.out_conv = None

        if cfg.dhf_aux_patches > 0:
            self.dhf_aux_head = ResidualMLP(
                cfg.d_model,
                cfg.head_hidden,
                cfg.dhf_aux_patches * cfg.patch_size * self.n_outputs,
            )
        else:
            self.dhf_aux_head = None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Normalized values [N, T] -> model asinh space with per-row ``loc`` / ``scale`` [N]."""
        return torch.asinh((z - loc[:, None]) / scale[:, None])

    def _decode_quantiles(self, z_feat: Tensor, last_u: Tensor) -> Tensor:
        """[N, K, D] -> [N, K*p, Q] non-crossing anchored quantiles in model space (fp32)."""
        N, K, _ = z_feat.shape
        p = self.cfg.patch_size
        raw = self.head(z_feat.float()).view(N, K * p, self.n_outputs)
        if self.out_conv is not None:
            k_sz = self.cfg.out_conv_kernel
            r_t = raw.transpose(1, 2)
            raw = raw + self.out_conv(F.pad(r_t, (k_sz - 1, 0))).transpose(1, 2)
        m = self.median_index
        median = raw[..., m] + last_u[:, None]
        lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)
        upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)
        return torch.cat([lower.flip(-1), median[..., None], upper], dim=-1)

    def _sample_dhf_origins(self, key_mask: Tensor, has_p: Tensor, M: int) -> tuple[Tensor, Tensor]:
        """Sample ``M`` interior patch origins ``p_m`` per sequence [N, M] (and valid mask [N, M]).
        Guarantees every selected origin has at least 2 real context patches and leaves >= 1 future
        patch before the end of context, spanning short (2..16 patches) and mid/long contexts."""
        N, P = key_mask.shape
        dev = key_mask.device
        # Valid interior origin indices: real, has observed data, at least 1 prior real patch, and < P - 1
        real_cum = key_mask.to(torch.int32).cumsum(dim=-1)
        eligible = key_mask & has_p & (real_cum >= 2)
        eligible[:, -1] = False

        origins = torch.zeros((N, M), device=dev, dtype=torch.long)
        valid = torch.zeros((N, M), device=dev, dtype=torch.bool)
        if M <= 0 or P < 3 or not bool(eligible.any()):
            return origins, valid

        # Vectorized stratified sampling per row: draw M log-spaced/uniform fractions over eligible count
        elig_cnt = eligible.sum(dim=-1)  # [N]
        first_elig = eligible.to(torch.int8).argmax(dim=-1)  # [N]
        # Half log-skewed toward short contexts (L'=16..128), half uniform across full history
        u = torch.rand((N, M), device=dev)
        if M >= 2:
            half = M // 2
            u[:, :half] = u[:, :half] ** 2.2  # emphasize short contexts!
        ranks = (u * elig_cnt[:, None].float()).long().clamp(min=0)
        # Map rank to patch index cleanly (since real patches are contiguous right-aligned!)
        cand = (first_elig[:, None] + ranks).clamp(max=P - 2)
        is_ok = (elig_cnt[:, None] > 0) & eligible.gather(1, cand)
        origins = torch.where(is_ok, cand, torch.zeros_like(cand))
        valid = is_ok
        return origins, valid

    def forecast_series(
        self,
        x: Tensor,
        observed: Tensor,
        real: Tensor,
        horizon: int | None = None,
        valid_ch: Tensor | None = None,
        enable_dhf: bool = False,
        dhf_origins_override: Tensor | None = None,
    ) -> Tensor:
        """One forward pass: [N, T] history -> [N, K * patch_size, Q].
        When ``enable_dhf=True`` (first training pass), also computes ``M`` interior DHF query
        origins through the exact same backbone + head and dense auxiliary short-horizon outputs."""
        p = self.cfg.patch_size
        dev = x.device
        dev_type = dev.type

        pad = (-x.shape[1]) % p
        if pad:
            x, observed, real = (F.pad(t, (pad, 0)) for t in (x, observed, real))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            feats = causal_prefix_features(
                x,
                observed,
                real,
                patch_size=p,
                local_window=self.cfg.local_window,
                dual_scale=self.cfg.dual_scale,
                diff_channel=self.cfg.diff_channel,
            )
            tokens = feats["tokens"]
            key_mask = feats["key_mask"]
            loc_p = feats["loc_p"]
            scale_p = feats["scale_p"]
            last_u_p = feats["last_u_p"]
            has_p = feats["has_p"]

        N, P = key_mask.shape
        K = min(-(-(horizon or self.cfg.max_horizon) // p), self.max_queries)

        # Strictly causal context mask: when all patches are real, use FlashAttention-2 is_causal=True;
        # otherwise build explicit mask with padded query self-attention to prevent SDPA NaN.
        if bool(key_mask.all()):
            h_mask: Tensor | None = None
        else:
            causal_PP = torch.tril(torch.ones((P, P), device=dev, dtype=torch.bool))
            eye_PP = torch.eye(P, device=dev, dtype=torch.bool)
            h_mask = (causal_PP[None, None, :, :] & key_mask[:, None, None, :]) | (
                (~key_mask)[:, None, :, None] & eye_PP[None, None, :, :]
            )

        # Build future queries: main origin (P-1) + optional M interior DHF origins during training
        M = self.cfg.dhf_n_origins if enable_dhf else 0
        K_s = min(self.cfg.dhf_short_patches, self.max_queries)
        use_dhf_queries = M > 0 and K_s > 0 and P >= 3
        dhf_origins: Tensor | None = None
        dhf_valid: Tensor | None = None
        if use_dhf_queries:
            if dhf_origins_override is not None:
                dhf_origins = dhf_origins_override.to(dev, dtype=torch.long)
                M = dhf_origins.shape[1]
                dhf_valid = key_mask.gather(1, dhf_origins) & has_p.gather(1, dhf_origins)
            else:
                dhf_origins, dhf_valid = self._sample_dhf_origins(key_mask, has_p, M)
            if not bool(dhf_valid.any()):
                use_dhf_queries = False

        h = self.embed(tokens)
        pos_h = torch.arange(P, device=dev)  # 0 .. P-1

        z_main = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
        if not use_dhf_queries:
            z = z_main
            pos_z = torch.arange(P, P + K, device=dev)  # P .. P+K-1 (relative +1..+K from P-1)
            causal_KK = torch.tril(torch.ones((K, K), device=dev, dtype=torch.bool))
            z_mask = torch.cat(
                [
                    key_mask[:, None, None, :].expand(N, 1, K, P),
                    causal_KK[None, None, :, :].expand(N, 1, K, K),
                ],
                dim=-1,
            )
        else:
            assert dhf_origins is not None and dhf_valid is not None
            z_short_one = (self.query + self.query_pos[:K_s]).to(h.dtype).expand(N, K_s, -1)
            z_dhf = z_short_one.repeat(1, M, 1)  # [N, M*K_s, D]
            z = torch.cat([z_main, z_dhf], dim=1)  # [N, K + M*K_s, D]
            K_tot = K + M * K_s

            # Per-sequence RoPE positions [N, K_tot]: main at P..P+K-1, origin m at p_m+1..p_m+K_s
            pos_main = torch.arange(P, P + K, device=dev)[None, :].expand(N, K)
            rel_s = torch.arange(1, K_s + 1, device=dev)[None, None, :]  # [1, 1, K_s]
            pos_dhf = (dhf_origins[:, :, None] + rel_s).reshape(N, M * K_s)
            pos_z = torch.cat([pos_main, pos_dhf], dim=1)  # [N, K_tot]

            # Build block-isolated attention mask [N, 1, K_tot, P + K_tot]
            z_ctx_mask = torch.zeros((N, K_tot, P), device=dev, dtype=torch.bool)
            z_ctx_mask[:, :K, :] = key_mask[:, None, :]
            p_grid = torch.arange(P, device=dev)[None, None, :]  # [1, 1, P]
            # Origin m attends strictly to real patches j <= p_m (self-safe via causal_z diagonal)
            dhf_ctx = (p_grid <= dhf_origins[:, :, None]) & key_mask[:, None, :]  # [N, M, P]
            z_ctx_mask[:, K:, :] = dhf_ctx.unsqueeze(2).expand(N, M, K_s, P).reshape(N, M * K_s, P)

            z_self_mask = torch.zeros((K_tot, K_tot), device=dev, dtype=torch.bool)
            z_self_mask[:K, :K] = torch.tril(torch.ones((K, K), device=dev, dtype=torch.bool))
            causal_ss = torch.tril(torch.ones((K_s, K_s), device=dev, dtype=torch.bool))
            for m_idx in range(M):
                s0 = K + m_idx * K_s
                z_self_mask[s0 : s0 + K_s, s0 : s0 + K_s] = causal_ss
            z_mask = torch.cat(
                [z_ctx_mask[:, None, :, :], z_self_mask[None, None, :, :].expand(N, 1, K_tot, K_tot)],
                dim=-1,
            )

        for block in self.blocks:
            h, z = block(h, z, pos_h, pos_z, h_mask, z_mask, valid_ch=valid_ch)

        z_norm = self.pred_norm(z)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            loc_end = loc_p[:, -1]
            scale_end = scale_p[:, -1]
            last_u_end = last_u_p[:, -1]
            q_main = self._decode_quantiles(z_norm[:, :K], last_u_end)

            if enable_dhf and self._train_aux is None:
                aux: dict[str, Tensor] = {
                    "q_main": q_main,
                    "loc_main": loc_end,
                    "scale_main": scale_end,
                    "pad": torch.tensor(pad, device=dev, dtype=torch.long),
                }
                if use_dhf_queries and dhf_origins is not None and dhf_valid is not None:
                    z_dhf_feat = z_norm[:, K:].reshape(N * M, K_s, -1)
                    last_u_dhf = last_u_p.gather(1, dhf_origins).reshape(N * M)
                    q_dhf = self._decode_quantiles(z_dhf_feat, last_u_dhf).reshape(N, M, K_s * p, self.n_outputs)
                    aux["q_dhf"] = q_dhf
                    aux["dhf_origins"] = dhf_origins  # patch index in padded [0..P-1]
                    aux["dhf_valid"] = dhf_valid
                    aux["dhf_loc"] = loc_p.gather(1, dhf_origins)
                    aux["dhf_scale"] = scale_p.gather(1, dhf_origins)
                if self.dhf_aux_head is not None:
                    H_aux = self.cfg.dhf_aux_patches * p
                    # Cap dense aux head at <= 256 evenly spaced patches (always ending at P - 1)
                    # to keep L=4096..8192 VRAM and pinball compute 4x leaner with full coverage.
                    if P <= 256:
                        aux_idx = torch.arange(P, device=dev, dtype=torch.long)
                    else:
                        stride = (P + 255) // 256
                        aux_idx = torch.arange((P - 1) % stride, P, stride, device=dev, dtype=torch.long)
                    h_norm = self.pred_norm(h[:, aux_idx]).float()
                    raw_aux = self.dhf_aux_head(h_norm).view(N, aux_idx.numel(), H_aux, self.n_outputs)
                    m_idx = self.median_index
                    last_u_sub = last_u_p[:, aux_idx]
                    med_a = raw_aux[..., m_idx] + last_u_sub[:, :, None]
                    low_a = med_a[..., None] - F.softplus(raw_aux[..., :m_idx]).flip(-1).cumsum(-1)
                    up_a = med_a[..., None] + F.softplus(raw_aux[..., m_idx + 1 :]).cumsum(-1)
                    aux["q_aux"] = torch.cat([low_a.flip(-1), med_a[..., None], up_a], dim=-1)  # [N, P_a, H_aux, Q]
                    aux["aux_idx"] = aux_idx
                    aux["aux_valid"] = (key_mask & has_p)[:, aux_idx] & (aux_idx[None, :] > 0)
                    aux["aux_loc"] = loc_p[:, aux_idx]
                    aux["aux_scale"] = scale_p[:, aux_idx]
                self._train_aux = aux

            u_out = torch.sinh(q_main.clamp(-ASINH_CLAMP, ASINH_CLAMP))
            return u_out * scale_end[:, None, None] + loc_end[:, None, None]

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
        leaked = [k for k in FORBIDDEN_INPUTS if k in _unused]
        if leaked:
            raise ValueError(f"labels passed to model.forward: {leaked} (use split_batch)")
        self._train_aux = None
        origin = forecast_origin(padding_mask, lengths)
        if horizon is None:
            horizon = input_values.shape[-1] - origin

        valid_ch = channel_roles >= 0
        targets = channel_roles == Role.TARGET
        x = input_values[..., :origin][valid_ch]
        observed = input_mask[..., :origin][valid_ch]
        real = padding_mask[..., :origin][valid_ch]

        steps: list[Tensor] = []
        done = 0
        while done < horizon:
            y = self.forecast_series(
                x,
                observed,
                real,
                horizon - done,
                valid_ch=valid_ch if self.cfg.group_attention else None,
                enable_dhf=self.training and done == 0,
            )
            steps.append(y)
            done += y.shape[1]
            if done < horizon:
                y_point = y[..., self.median_index]
                ones = torch.ones_like(y_point, dtype=torch.bool)
                x = torch.cat([x, y_point], -1)
                observed, real = torch.cat([observed, ones], -1), torch.cat([real, ones], -1)
        pred_valid = torch.cat(steps, 1)[:, :horizon]

        B, C = channel_roles.shape
        full_valid = pred_valid.new_zeros(B, C, horizon, self.n_outputs)
        full_valid[valid_ch] = pred_valid
        full = torch.where(targets[:, :, None, None], full_valid, pred_valid.new_zeros(1))
        out: dict[str, Tensor] = {
            "prediction": full[..., self.median_index],
            "quantiles": full,
            "target_channels": targets,
        }
        if self._train_aux is not None and self._train_aux["q_main"].shape[1] >= horizon:
            aux = self._train_aux
            q_m, loc, scale = aux["q_main"], aux["loc_main"], aux["scale_main"]
            full_q = q_m.new_zeros(B, C, horizon, self.n_outputs)
            full_q[valid_ch] = q_m[:, :horizon]
            out["quantiles_model"] = torch.where(targets[:, :, None, None], full_q, q_m.new_zeros(1))
            full_loc = loc.new_zeros(B, C)
            full_loc[valid_ch] = loc
            out["space_loc"] = torch.where(targets, full_loc, loc.new_zeros(1))
            full_scale = scale.new_ones(B, C)
            full_scale[valid_ch] = scale
            out["space_scale"] = torch.where(targets, full_scale, scale.new_ones(1))
            # Expose per-valid-channel DHF & dense auxiliary predictions for trainer.loss
            out["dhf_pack"] = {
                **{k: v for k, v in aux.items() if k not in ("q_main", "loc_main", "scale_main")},
                "valid_ch": valid_ch,
                "target_in_valid": targets[valid_ch],
                "origin": torch.tensor(origin, device=x.device, dtype=torch.long),
            }
        return out
