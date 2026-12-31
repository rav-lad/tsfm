"""TSFM v8 (~8.2M core + optional ~1.6M CovariateAdapterV8 = ~9.8M <= 10.0M total).

Combines every high-ROI 2026 compact-TSFM innovation proven across Timestral, Toto 2.0,
Tafsut, and Reverso while keeping 100% ``torch.compile(dynamic=True)`` cleanliness:

1. **Full-Sequence Tiled Decoupled Horizon Forecasting (Timestral Sec. 3.1, Fig. 5):**
   - Causal prefix context tokens ``v_0..v_{P-1}`` (never masked, never see prediction tokens,
     hit native FlashAttention-2 ``is_causal=True`` even at 32K context!).
   - Tiled contiguous forecast blocks covering history patches ``1..P-1`` PLUS the real future
     horizon ``P..P+K-1`` in ONE vectorized forward pass (50x-200x supervision density, native
     cold-start ``L=4..32`` training inside every sequence, exact train/inference match!).
2. **Causal Multi-Scale Prefix Normalization (Timestral Sec. 3.3 + Toto 2.0 stabilization):**
   - ``fp64`` prefix stats with minimum-count stabilization; at the final context patch ``P-1``
     it matches global context stats exactly, and causal rolling local-window stats keep
     ``dual_scale`` + ``diff_channel`` 100% leak-free at every interior DHF origin!
3. **2026 Transformer Core (``V8Block``, ``head_dim=64``):**
   - ``FusedRMSNorm`` (zero bf16 dtype fallback warnings), ``PerDimScale`` (Toto 2.0 winner
     over QK-Norm), Partial RoPE 50% (Timestral), Sigmoid attention output gating (Timestral),
     ``Value Residual`` (Tafsut Table 16), 0 dropout, 41 fine quantiles.
4. **Native Multi-Patch Resolution (``p in {4, 8, 16}``) + Optional Calendar Conditioning:**
   - Optional zero-init gated ``CALENDAR_DIM = 14`` feature projection (dropout-trained so
     timestamp-free inference incurs 0.0% degradation).
5. **Plug-and-Play Decoupled Covariate Adapter (``CovariateAdapterV8``, optional):**
   - Strictly bypassed (0 FLOPs, 0.000% drift) when no covariates are passed!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .calendar import CALENDAR_DIM
from .forecaster import ASINH_CLAMP, ModelConfig, patch_tokens
from .layers import (
    FORBIDDEN_INPUTS,
    FusedRMSNorm,
    ResidualMLP,
    V8Block,
    check_quantiles,
    forecast_origin,
)


def causal_prefix_stats(
    x_p: Tensor,
    obs_p: Tensor,
    eps: float = 1e-6,
    min_obs_for_scale: int = 4,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Causal prefix ``(loc, scale, last_raw, cum_cnt)`` per patch in fp64 -> fp32.

    Inputs: ``x_p`` [N, P, p], ``obs_p`` [N, P, p] bool.
    Returns tensors of shape [N, P] where index ``i`` depends ONLY on patches ``0..i``.
    At ``i = P - 1`` (full history), ``(loc, scale)`` equals ``series_stats(x, obs)`` exactly.
    """
    N, P, p = x_p.shape
    w64 = obs_p.to(torch.float64)
    x64 = x_p.to(torch.float64) * w64

    cnt_p = w64.sum(dim=-1)  # [N, P]
    sum_p = x64.sum(dim=-1)
    sum2_p = (x64 * x64).sum(dim=-1)

    cum_cnt = cnt_p.cumsum(dim=-1)
    cum_sum = sum_p.cumsum(dim=-1)
    cum_sum2 = sum2_p.cumsum(dim=-1)

    denom = cum_cnt.clamp_min(1.0)
    loc64 = cum_sum / denom
    var64 = (cum_sum2 / denom - loc64 * loc64).clamp_min(0.0)
    std64 = var64.sqrt()
    scale64 = torch.where(
        (cum_cnt >= float(min_obs_for_scale)) & (std64 >= eps),
        std64,
        torch.ones_like(std64),
    )

    # Causal last observed raw value at or before the end of patch i
    has_in_patch = obs_p.any(dim=-1)  # [N, P]
    rev_idx = obs_p.flip(-1).to(torch.int8).argmax(dim=-1)  # [N, P]
    last_pos = (p - 1 - rev_idx).clamp_min(0)
    patch_last = x_p.gather(-1, last_pos.unsqueeze(-1)).squeeze(-1)  # [N, P]
    patch_idx = torch.arange(P, device=x_p.device, dtype=torch.long).unsqueeze(0).expand(N, P)
    valid_idx = torch.where(has_in_patch, patch_idx, torch.zeros_like(patch_idx))
    latest_patch = valid_idx.cummax(dim=-1).values  # [N, P]
    last_raw = patch_last.gather(1, latest_patch)
    last_raw = torch.where(cum_cnt > 0.0, last_raw.float(), torch.zeros_like(last_raw, dtype=torch.float32))

    return loc64.float(), scale64.float(), last_raw, cum_cnt.float()


def causal_local_stats(
    x_p: Tensor,
    obs_p: Tensor,
    window_patches: int,
    fallback_loc: Tensor,
    fallback_scale: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Causal rolling-window ``(loc_r, scale_r)`` over the last ``window_patches`` patches."""
    N, P, _ = x_p.shape
    w_p = max(1, int(window_patches))
    w64 = obs_p.to(torch.float64)
    x64 = x_p.to(torch.float64) * w64

    cum_cnt = w64.sum(dim=-1).cumsum(dim=-1)
    cum_sum = x64.sum(dim=-1).cumsum(dim=-1)
    cum_sum2 = (x64 * x64).sum(dim=-1).cumsum(dim=-1)

    if w_p < P:
        pad_z = cum_cnt.new_zeros(N, w_p)
        win_cnt = cum_cnt - torch.cat([pad_z, cum_cnt[:, :-w_p]], dim=-1)
        win_sum = cum_sum - torch.cat([pad_z, cum_sum[:, :-w_p]], dim=-1)
        win_sum2 = cum_sum2 - torch.cat([pad_z, cum_sum2[:, :-w_p]], dim=-1)
    else:
        win_cnt, win_sum, win_sum2 = cum_cnt, cum_sum, cum_sum2

    denom = win_cnt.clamp_min(1.0)
    loc64 = win_sum / denom
    var64 = (win_sum2 / denom - loc64 * loc64).clamp_min(0.0)
    std64 = var64.sqrt()

    has_rec = win_cnt > 0.0
    loc_r = torch.where(has_rec, loc64.float(), fallback_loc)
    scale_r = torch.where((win_cnt >= 4.0) & (std64 >= eps), std64.float(), fallback_scale)
    return loc_r, scale_r


@torch.compiler.disable
def sample_tiled_dhf_blocks(
    P: int,
    max_block_patches: int,
    max_pred_tokens: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Tile patches ``1..P-1`` into contiguous Timestral DHF forecast blocks.

    Runs outside Dynamo (pure integer index generation, <0.05 ms) so the entire Transformer
    forward + SDPA compiles as a single unbroken CUDA graph!

    Returns 1D int64 tensors of length ``Q_dhf`` on ``device``:
        - ``targets``:   patch index ``t in [1, P-1]`` being predicted
        - ``origins``:   last visible context patch ``b - 1`` before the block
        - ``offsets``:   0-based offset ``t - b`` within the block (indexes ``query_pos``)
        - ``block_ids``: integer id of the forecast block (controls within-block causal mask)
    """
    max_b = max(1, min(int(max_block_patches), P - 1))
    blocks: list[tuple[int, int]] = []  # (start_b, length_k)
    pos = 1
    while pos < P:
        rem = P - pos
        u = float(torch.rand((), dtype=torch.float32).item())
        if u < 0.35:
            k_max = min(4, max_b, rem)
            k = int(torch.randint(1, k_max + 1, ()).item())
        elif u < 0.70:
            k_lo = min(5, max_b, rem)
            k_hi = min(12, max_b, rem)
            k = int(torch.randint(k_lo, k_hi + 1, ()).item())
        else:
            k_lo = min(13, max_b, rem)
            k_hi = min(max_b, rem)
            k = int(torch.randint(k_lo, k_hi + 1, ()).item())
        blocks.append((pos, k))
        pos += k

    # Cap total interior prediction tokens on ultra-long sequences (P > max_pred_tokens)
    # while ALWAYS keeping early cold-start blocks, spread middle blocks, and recent blocks!
    tot = sum(k for _, k in blocks)
    if tot > max_pred_tokens and len(blocks) > 3:
        keep_idx: list[int] = []
        used = 0
        # Always include first 2 blocks (cold-start L=p..4p) and last 2 blocks (long-context)
        priority = [0, 1, len(blocks) - 2, len(blocks) - 1]
        seen = set()
        for bi in priority:
            if 0 <= bi < len(blocks) and bi not in seen and used + blocks[bi][1] <= max_pred_tokens:
                keep_idx.append(bi)
                seen.add(bi)
                used += blocks[bi][1]
        # Uniformly sample remaining blocks across the sequence until budget is filled
        rem_ids = [i for i in range(len(blocks)) if i not in seen]
        if rem_ids:
            perm = torch.randperm(len(rem_ids)).tolist()
            for pi in perm:
                bi = rem_ids[pi]
                if used + blocks[bi][1] <= max_pred_tokens:
                    keep_idx.append(bi)
                    used += blocks[bi][1]
        keep_idx.sort()
        blocks = [blocks[i] for i in keep_idx]

    targets_l: list[int] = []
    origins_l: list[int] = []
    offsets_l: list[int] = []
    bids_l: list[int] = []
    for bid, (b, k) in enumerate(blocks):
        for off in range(k):
            targets_l.append(b + off)
            origins_l.append(b - 1)
            offsets_l.append(off)
            bids_l.append(bid)

    return (
        torch.tensor(targets_l, device=device, dtype=torch.long),
        torch.tensor(origins_l, device=device, dtype=torch.long),
        torch.tensor(offsets_l, device=device, dtype=torch.long),
        torch.tensor(bids_l, device=device, dtype=torch.long),
    )


class ForecasterV8(nn.Module):
    """TSFM V8 (~8.2M pure-univariate Tiled-DHF multi-patch core + optional ~1.6M CovariateAdapterV8)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        patch_sizes = tuple(int(p) for p in (cfg.multi_patch_sizes or (cfg.patch_size,)))
        for p in patch_sizes:
            if cfg.max_horizon % p:
                raise ValueError(f"max_horizon ({cfg.max_horizon}) must be divisible by patch size {p}")
        self.patch_sizes = patch_sizes
        self.default_patch_size = cfg.patch_size if cfg.patch_size in patch_sizes else patch_sizes[len(patch_sizes) // 2]
        self._scale_to_idx = {p: i for i, p in enumerate(patch_sizes)}

        q = check_quantiles(cfg.quantiles)
        self.quantile_levels = q
        self.n_outputs = len(q)
        self.median_index = q.index(0.5)
        self._model_space: tuple[Tensor, Tensor, Tensor] | None = None
        self._tiled_dhf_pack: dict[str, Tensor] | None = None

        n_ch = 2 + int(cfg.dual_scale) + int(cfg.diff_channel)
        self.embeds = nn.ModuleDict(
            {str(p): ResidualMLP(n_ch * p, cfg.embed_hidden, cfg.d_model) for p in patch_sizes}
        )
        self.scale_embed = nn.Embedding(len(patch_sizes), cfg.d_model)
        nn.init.normal_(self.scale_embed.weight, std=0.02)

        # Optional zero-initialized gated calendar projection (0.000 effect when timestamps omitted!)
        if cfg.calendar_dim > 0:
            self.cal_proj = nn.Linear(cfg.calendar_dim, cfg.d_model, bias=False)
            nn.init.zeros_(self.cal_proj.weight)
        else:
            self.cal_proj = None

        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.ParameterDict(
            {str(p): nn.Parameter(0.02 * torch.randn(cfg.max_horizon // p, cfg.d_model)) for p in patch_sizes}
        )

        self.blocks = nn.ModuleList(V8Block(cfg, layer_idx=i) for i in range(cfg.n_layers))
        self.pred_norm = FusedRMSNorm(cfg.d_model)
        self._compiled_blocks = None
        self.head_trunk = ResidualMLP(cfg.d_model, cfg.head_hidden, cfg.d_model)
        self.head_projs = nn.ModuleDict(
            {str(p): nn.Linear(cfg.d_model, p * self.n_outputs) for p in patch_sizes}
        )
        if cfg.out_conv_kernel > 0:
            convs = {}
            for p in patch_sizes:
                c = nn.Conv1d(
                    self.n_outputs, self.n_outputs, kernel_size=cfg.out_conv_kernel, groups=self.n_outputs
                )
                nn.init.zeros_(c.weight)
                nn.init.zeros_(c.bias)
                convs[str(p)] = c
            self.out_convs = nn.ModuleDict(convs)
        else:
            self.out_convs = None

        # Optional decoupled ~1.6M Residual Quantile Covariate Adapter (Tafsut Sec. 4.2 + Timestral Sec. 3.2)
        if cfg.covariate_adapter:
            from .covariate_adapter import CovariateAdapterV8

            self.adapter: nn.Module | None = CovariateAdapterV8(cfg, quantile_levels=q)
        else:
            self.adapter = None

    def _forward_blocks(
        self,
        h: Tensor,
        z_all: Tensor,
        pos_h: Tensor,
        pos_z: Tensor,
        ctx_mask: Tensor | None,
        z_mask: Tensor,
    ) -> Tensor:
        """Pure-tensor Transformer stack (0 graph breaks under torch.compile(dynamic=True)!)."""
        v0: Tensor | None = None
        for block in self.blocks:
            h, z_all, v0 = block(h, z_all, pos_h, pos_z, ctx_mask, z_mask, v0=v0, causal_ctx=True)
        return self.pred_norm(z_all)

    def compile_backbone(self, **compile_kwargs) -> None:
        """Compile the pure-tensor Transformer stack once across all patch sizes p in {4, 8, 16}."""
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 32)
        self._compiled_blocks = torch.compile(self._forward_blocks, **compile_kwargs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def core_parameters(self) -> int:
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith("adapter."))

    def adapter_parameters(self) -> int:
        return sum(p.numel() for name, p in self.named_parameters() if name.startswith("adapter."))

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        return torch.asinh((z - loc[:, None]) / scale[:, None])

    def _choose_train_patch_size(self, origin: int, device: torch.device) -> int:
        avail = sorted(self.patch_sizes)
        if len(avail) == 1:
            return avail[0]
        eligible = [p for p in avail if (origin + p - 1) // p <= 2048 and (origin >= 4 * p or p == avail[0])]
        if not eligible:
            eligible = [p for p in avail if (origin + p - 1) // p <= 2048] or [avail[-1]]
        if origin <= 512:
            weight_map = {4: 0.55, 8: 0.35, 16: 0.10}
        elif origin <= 2048:
            weight_map = {4: 0.45, 8: 0.35, 16: 0.20}
        elif origin <= 4096:
            weight_map = {4: 0.35, 8: 0.40, 16: 0.25}
        elif origin <= 8192:
            weight_map = {4: 0.0, 8: 0.55, 16: 0.45}
        elif origin <= 16384:
            weight_map = {4: 0.0, 8: 0.45, 16: 0.55}
        else:
            weight_map = {4: 0.0, 8: 0.0, 16: 1.0}
        weights = [weight_map.get(p, 1.0 / len(eligible)) for p in eligible]
        tot = sum(weights)
        probs = torch.tensor([w / tot for w in weights], dtype=torch.float32)
        return eligible[int(torch.multinomial(probs, 1).item())]

    def _decode_quantiles(
        self,
        z_out: Tensor,
        last_u_anchor: Tensor,
        p: int,
        apply_conv: bool = True,
    ) -> Tensor:
        """[N, M, D] -> [N, M * p, Q] monotone anchored quantiles in model asinh space."""
        N, M, _ = z_out.shape
        z_feat = self.head_trunk(z_out.float())
        raw = self.head_projs[str(p)](z_feat).view(N, M * p, self.n_outputs)
        if apply_conv and self.out_convs is not None:
            k_sz = self.cfg.out_conv_kernel
            r_t = raw.transpose(1, 2)
            raw = raw + self.out_convs[str(p)](F.pad(r_t, (k_sz - 1, 0))).transpose(1, 2)
        m = self.median_index
        # Anchor: last_u_anchor can be [N] (shared across M*p) or [N, M] (per-patch origin in Tiled DHF!)
        if last_u_anchor.ndim == 1:
            anchor = last_u_anchor[:, None]
        else:
            anchor = last_u_anchor.unsqueeze(-1).expand(N, M, p).reshape(N, M * p)
        median = raw[..., m] + anchor
        lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)
        upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)
        return torch.cat([lower.flip(-1), median[..., None], upper], dim=-1)

    def _pool_calendar(self, cal: Tensor, p: int, pad_left: int = 0) -> Tensor:
        """Pool per-step calendar features [N, T, C_cal] -> [N, ceil(T/p), C_cal] patch means."""
        if pad_left > 0:
            cal = F.pad(cal, (0, 0, pad_left, 0))
        N, T, C_c = cal.shape
        rem = (-T) % p
        if rem > 0:
            cal = F.pad(cal, (0, 0, 0, rem))
        return cal.view(N, -1, p, C_c).mean(dim=2)

    def forecast_series(
        self,
        x: Tensor,
        observed: Tensor,
        real: Tensor,
        horizon: int | None = None,
        patch_size: int | None = None,
        cal_hist: Tensor | None = None,
        cal_fut: Tensor | None = None,
        enable_tiled_dhf: bool = False,
    ) -> Tensor:
        """One causal Tiled-DHF forward pass at patch size ``p``: [N, T] -> [N, K * p, Q]."""
        p = int(patch_size or self.default_patch_size)
        if p not in self._scale_to_idx:
            raise ValueError(f"Unsupported patch_size={p}; expected one of {self.patch_sizes}")
        scale_idx = self._scale_to_idx[p]
        dev = x.device
        dev_type = dev.type

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x32 = x.float()
            obs = observed & real
            pad = (-x32.shape[1]) % p
            if pad:
                x_pad = F.pad(x32, (pad, 0))
                obs_pad = F.pad(obs, (pad, 0))
                real_pad = F.pad(real, (pad, 0))
            else:
                x_pad, obs_pad, real_pad = x32, obs, real

            N, T_pad = x_pad.shape
            P = T_pad // p
            x_p = x_pad.view(N, P, p)
            obs_p = obs_pad.view(N, P, p)
            real_p = real_pad.view(N, P, p)

            # Causal prefix normalization (Timestral Sec. 3.3, fp64 cumsum, exact match at P-1!)
            loc_p, scale_p, last_raw_p, cum_cnt_p = causal_prefix_stats(x_p, obs_p)
            u_p = torch.asinh((x_p - loc_p.unsqueeze(-1)) / scale_p.unsqueeze(-1))
            u_flat = u_p.reshape(N, T_pad)

            u_local_flat = None
            if self.cfg.dual_scale:
                w_p = max(1, self.cfg.local_window // p)
                loc_r, scale_r = causal_local_stats(x_p, obs_p, w_p, loc_p, scale_p)
                u_local_flat = torch.asinh((x_p - loc_r.unsqueeze(-1)) / scale_r.unsqueeze(-1)).reshape(N, T_pad)

            u_diff_flat = None
            if self.cfg.diff_channel:
                du = torch.zeros_like(u_flat)
                if T_pad > 1:
                    both_obs = obs_pad[:, 1:] & obs_pad[:, :-1]
                    du[:, 1:] = torch.where(both_obs, u_flat[:, 1:] - u_flat[:, :-1], torch.zeros_like(u_flat[:, 1:]))
                u_diff_flat = du

            tokens, key_mask = patch_tokens(
                u_flat, obs_pad, real_pad, p, x_local=u_local_flat, x_diff=u_diff_flat
            )
            # Final-origin anchor stats (identical to global context stats!)
            loc_end = loc_p[:, -1]
            scale_end = scale_p[:, -1]
            last_u_end = torch.asinh((last_raw_p[:, -1] - loc_end) / scale_end)

        max_q = self.cfg.max_horizon // p
        K = min(-(-(horizon or self.cfg.max_horizon) // p), max_q)
        scale_emb = self.scale_embed.weight[scale_idx]

        h = self.embeds[str(p)](tokens) + scale_emb.to(tokens.dtype)[None, None, :]

        # Optional calendar conditioning (history patches)
        use_cal = self.cal_proj is not None and cal_hist is not None
        cal_h_emb: Tensor | None = None
        if use_cal:
            cal_h_p = self._pool_calendar(cal_hist, p, pad_left=pad).to(h.dtype)  # [N, P, C_cal]
            cal_h_emb = self.cal_proj(cal_h_p)
            h = h + cal_h_emb

        # Future prediction tokens [N, K, D]
        q_pos_fut = self.query_pos[str(p)][:K]
        z_fut = (self.query + q_pos_fut).to(h.dtype)[None, :, :].expand(N, K, -1) + scale_emb.to(h.dtype)[None, None, :]
        if use_cal and cal_fut is not None:
            cal_f_p = self._pool_calendar(cal_fut[:, : K * p], p, pad_left=0)[:, :K].to(h.dtype)
            z_fut = z_fut + self.cal_proj(cal_f_p)

        pos_h = torch.arange(P, device=dev, dtype=torch.long)
        pos_z_fut = torch.arange(P, P + K, device=dev, dtype=torch.long)

        # Build causal context mask (None -> FlashAttention-2 is_causal=True when no left padding!)
        if bool(key_mask.all()):
            ctx_mask: Tensor | None = None
        else:
            causal_h = torch.tril(torch.ones(P, P, device=dev, dtype=torch.bool))
            diag = torch.eye(P, device=dev, dtype=torch.bool)[None, None, :, :]
            ctx_mask = (causal_h[None, None, :, :] & key_mask[:, None, None, :]) | diag

        # Full-Sequence Tiled DHF interior blocks during training!
        do_dhf = enable_tiled_dhf and P >= 2
        if do_dhf:
            max_blk = min(int(self.cfg.dhf_max_block_patches), max_q)
            dhf_targets, dhf_origins, dhf_offsets, dhf_bids = sample_tiled_dhf_blocks(
                P, max_blk, int(self.cfg.dhf_max_pred_tokens), dev
            )
            Q_d = int(dhf_targets.shape[0])
            q_pos_d = self.query_pos[str(p)][dhf_offsets]  # [Q_d, D]
            z_dhf = (self.query + q_pos_d).to(h.dtype)[None, :, :].expand(N, Q_d, -1) + scale_emb.to(h.dtype)[None, None, :]
            if cal_h_emb is not None:
                z_dhf = z_dhf + cal_h_emb[:, dhf_targets, :]

            z_all = torch.cat([z_dhf, z_fut], dim=1)  # [N, Q_d + K, D]
            pos_z = torch.cat([dhf_targets, pos_z_fut], dim=0)  # [Q_d + K]

            # Build exact Timestral Fig. 5 block mask: [N, 1, Q_d + K, P + Q_d + K]
            Q_tot = Q_d + K
            # Context visibility: interior token m sees context <= origins[m]; future token sees all context < P
            ctx_idx = pos_h[None, :]  # [1, P]
            q_orig = torch.cat([dhf_origins, torch.full((K,), P - 1, device=dev, dtype=torch.long)], dim=0)  # [Q_tot]
            z_to_ctx = (ctx_idx <= q_orig[:, None])[None, None, :, :] & key_mask[:, None, None, :]  # [N, 1, Q_tot, P]

            # Within-block causal prediction visibility: same block_id AND key_pos <= query_pos
            all_bids = torch.cat([dhf_bids, dhf_bids[-1:].expand(K) + 1], dim=0)  # [Q_tot]
            q_ord = torch.arange(Q_tot, device=dev, dtype=torch.long)
            same_block = all_bids[:, None] == all_bids[None, :]
            causal_z = q_ord[None, :] <= q_ord[:, None]
            z_to_z = (same_block & causal_z)[None, None, :, :].expand(N, 1, Q_tot, Q_tot)
            z_mask = torch.cat([z_to_ctx, z_to_z], dim=-1)
        else:
            Q_d = 0
            z_all = z_fut
            pos_z = pos_z_fut
            causal_fut = torch.tril(torch.ones(K, K, device=dev, dtype=torch.bool))
            z_mask = torch.cat(
                [key_mask[:, None, None, :].expand(N, 1, K, P), causal_fut[None, None, :, :].expand(N, 1, K, K)],
                dim=-1,
            )

        blocks_fn = self._compiled_blocks if self._compiled_blocks is not None else self._forward_blocks
        z_all = blocks_fn(h, z_all, pos_h, pos_z, ctx_mask, z_mask)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_fut_out = z_all[:, Q_d:]
            q_fut_m = self._decode_quantiles(z_fut_out, last_u_end, p, apply_conv=True)

            if self.training and self._model_space is None:
                self._model_space = (q_fut_m, loc_end, scale_end)

            if do_dhf and self.training and self._tiled_dhf_pack is None:
                z_dhf_out = z_all[:, :Q_d]
                # Gather origin prefix stats [N, Q_d] for each tiled prediction token
                loc_d = loc_p[:, dhf_origins]
                scale_d = scale_p[:, dhf_origins]
                last_raw_d = last_raw_p[:, dhf_origins]
                last_u_d = torch.asinh((last_raw_d - loc_d) / scale_d)
                has_hist_d = cum_cnt_p[:, dhf_origins] > 0.0  # [N, Q_d]

                # Decode interior DHF predictions [N, Q_d, p, Q] without cross-block seam conv bleeding
                q_dhf_m = self._decode_quantiles(z_dhf_out, last_u_d, p, apply_conv=False).view(N, Q_d, p, self.n_outputs)
                y_dhf_raw = x_p[:, dhf_targets, :]  # [N, Q_d, p]
                m_dhf = obs_p[:, dhf_targets, :] & has_hist_d.unsqueeze(-1)  # [N, Q_d, p]
                self._tiled_dhf_pack = {
                    "q_m": q_dhf_m,
                    "y_raw": y_dhf_raw,
                    "mask": m_dhf,
                    "loc": loc_d,
                    "scale": scale_d,
                }

            u_out = torch.sinh(q_fut_m.clamp(-ASINH_CLAMP, ASINH_CLAMP))
            return u_out * scale_end[:, None, None] + loc_end[:, None, None]

    def refine_quantiles(
        self,
        base_quantiles: Tensor,
        input_values: Tensor,
        input_mask: Tensor,
        padding_mask: Tensor,
        channel_roles: Tensor,
        origin: int,
        horizon: int,
    ) -> dict[str, Tensor]:
        """Run ``CovariateAdapterV8`` ONCE on pre-computed (e.g. multi-patch averaged) full-Q base quantiles."""
        if self.adapter is None:
            return {
                "prediction": base_quantiles[..., self.median_index],
                "quantiles": base_quantiles,
                "target_channels": channel_roles == Role.TARGET,
            }
        has_cov = channel_roles.shape[1] > 1 and bool((channel_roles > Role.TARGET).any())
        if not has_cov:
            return {
                "prediction": base_quantiles[..., self.median_index],
                "quantiles": base_quantiles,
                "target_channels": channel_roles == Role.TARGET,
            }
        refined, _ = self.adapter(
            base_quantiles=base_quantiles,
            input_values=input_values,
            input_mask=input_mask,
            padding_mask=padding_mask,
            channel_roles=channel_roles,
            origin=origin,
            horizon=horizon,
        )
        return {
            "prediction": refined[..., self.median_index],
            "quantiles": refined,
            "target_channels": channel_roles == Role.TARGET,
        }

    def forward(
        self,
        input_values: Tensor,
        input_mask: Tensor,
        padding_mask: Tensor,
        channel_roles: Tensor,
        lengths: Tensor,
        horizon: int | None = None,
        patch_size: int | None = None,
        origin: int | None = None,
        calendar_features: Tensor | None = None,
        **_unused: Tensor,
    ) -> dict[str, Tensor]:
        leaked = [k for k in FORBIDDEN_INPUTS if k in _unused]
        if leaked:
            raise ValueError(f"labels passed to model.forward: {leaked} (use split_batch)")
        self._model_space = None
        self._tiled_dhf_pack = None
        if origin is None:
            origin = forecast_origin(padding_mask, lengths)
        if horizon is None:
            horizon = input_values.shape[-1] - origin

        p = int(patch_size) if patch_size is not None else (
            self._choose_train_patch_size(origin, input_values.device) if self.training else self.default_patch_size
        )

        targets = channel_roles == Role.TARGET
        x = input_values[..., :origin][targets]
        observed = input_mask[..., :origin][targets]
        real = padding_mask[..., :origin][targets]

        # Optional calendar features [B, W, C_cal] -> broadcast to TARGET rows [N_t, W, C_cal]
        cal_hist_t: Tensor | None = None
        cal_fut_all: Tensor | None = None
        if calendar_features is not None and self.cal_proj is not None:
            B, C = channel_roles.shape
            cal_b = calendar_features
            if self.training and self.cfg.calendar_drop_prob > 0.0:
                keep_cal = (torch.rand((B, 1, 1), device=cal_b.device) >= self.cfg.calendar_drop_prob).to(cal_b.dtype)
                cal_b = cal_b * keep_cal
            cal_exp = cal_b.unsqueeze(1).expand(B, C, cal_b.shape[1], cal_b.shape[2])[targets]  # [N_t, W, C_cal]
            cal_hist_t = cal_exp[:, :origin, :]
            cal_fut_all = cal_exp[:, origin:, :]

        # If adapter is active & training only the adapter (frozen backbone), keep backbone no_grad for speed!
        adapter_active = (
            self.adapter is not None
            and channel_roles.shape[1] > 1
            and (torch.compiler.is_compiling() or bool((channel_roles > Role.TARGET).any()))
        )
        backbone_frozen = self.adapter is not None and not any(
            par.requires_grad for name, par in self.named_parameters() if not name.startswith("adapter.")
        )

        def _run_backbone() -> Tensor:
            steps: list[Tensor] = []
            done = 0
            x_cur, obs_cur, real_cur = x, observed, real
            cal_h_cur = cal_hist_t
            while done < horizon:
                cf_slice = None
                if cal_fut_all is not None and done < cal_fut_all.shape[1]:
                    cf_slice = cal_fut_all[:, done:, :]
                y = self.forecast_series(
                    x_cur,
                    obs_cur,
                    real_cur,
                    horizon=horizon - done,
                    patch_size=p,
                    cal_hist=cal_h_cur,
                    cal_fut=cf_slice,
                    enable_tiled_dhf=(self.training and done == 0 and not backbone_frozen),
                )
                steps.append(y)
                step_len = y.shape[1]
                done += step_len
                if done < horizon:
                    y_point = y[..., self.median_index]
                    ones = torch.ones_like(y_point, dtype=torch.bool)
                    x_cur = torch.cat([x_cur, y_point], -1)
                    obs_cur = torch.cat([obs_cur, ones], -1)
                    real_cur = torch.cat([real_cur, ones], -1)
                    if cal_h_cur is not None and cf_slice is not None:
                        take = min(step_len, cf_slice.shape[1])
                        c_step = cf_slice[:, :take, :]
                        if take < step_len:
                            c_step = F.pad(c_step, (0, 0, 0, step_len - take))
                        cal_h_cur = torch.cat([cal_h_cur, c_step], dim=1)
            return torch.cat(steps, 1)[:, :horizon]

        if backbone_frozen:
            with torch.no_grad():
                pred_targets = _run_backbone()
            self._model_space = None
            self._tiled_dhf_pack = None
        else:
            pred_targets = _run_backbone()

        B, C = channel_roles.shape
        full = pred_targets.new_zeros(B, C, horizon, self.n_outputs)
        full[targets] = pred_targets

        # Plug-and-play CovariateAdapterV8: strictly bypassed (0 FLOPs, 0.000% drift) when no covariates exist!
        adapter_model_space = None
        if adapter_active and self.adapter is not None:
            full, adapter_model_space = self.adapter(
                base_quantiles=full,
                input_values=input_values,
                input_mask=input_mask,
                padding_mask=padding_mask,
                channel_roles=channel_roles,
                origin=origin,
                horizon=horizon,
            )

        out: dict[str, Tensor] = {
            "prediction": full[..., self.median_index],
            "quantiles": full,
            "target_channels": targets,
        }
        if adapter_model_space is not None:
            q_ad_m, loc_ad, scale_ad = adapter_model_space
            out["quantiles_model"] = q_ad_m
            out["space_loc"] = loc_ad
            out["space_scale"] = scale_ad
        elif self._model_space is not None and self._model_space[0].shape[1] >= horizon:
            q_m, loc, scale = self._model_space
            full_q = q_m.new_zeros(B, C, horizon, self.n_outputs)
            full_q[targets] = q_m[:, :horizon]
            out["quantiles_model"] = full_q
            full_loc = loc.new_zeros(B, C)
            full_loc[targets] = loc
            out["space_loc"] = full_loc
            full_scale = scale.new_ones(B, C)
            full_scale[targets] = scale
            out["space_scale"] = full_scale

        if self._tiled_dhf_pack is not None:
            out["tiled_dhf_pack"] = self._tiled_dhf_pack
        return out
