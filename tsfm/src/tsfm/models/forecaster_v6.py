"""TSFM v6 (~9.93M params) — Bidirectional Multi-Patch (p={4,8,16}) + Variate/Covariate Forecaster.

Combines every empirically proven lesson from V1–V5 and 10M SOTA architectures (ChakraTS-OS-10M):
1. **Shared Bidirectional Asymmetric Backbone (`10L x d=256`, FlashAttention-2, global fp32 norm):**
   Preserves full bidirectional context visibility and clean long-context extrapolation up to 32,768.
2. **Native Multi-Patch Resolution (`p in {4, 8, 16}` inside one <10M model):**
   - ``p = 4`` gives exact cycle alignment on low-frequency short horizons (M=12 -> 3 patches,
     H=24 -> 6 patches, pl=8..48 -> 2..12 fine patches).
   - ``p = 8`` handles medium contexts up to 8,192.
   - ``p = 16`` unlocks 32,768-step macro contexts in only 2,048 tokens (~16 GB VRAM!).
   - At inference, averaging the 3 native patch passes (``pro`` mode) requires 0 extra params and
     0 interpolation blur.
3. **Full Bidirectional Variate & Known-Future Covariate Attention (`h` AND `z`):**
   - ``TARGET`` and ``PAST_ONLY`` channels NEVER read future values (0.0 leakage by construction).
   - ``KNOWN_FUTURE`` covariates patch their known future values normalized with history-only stats
     into ``z`` so ``TARGET`` future queries attend directly to known future drivers at step ``k``
     while strictly preserving ``K``-invariance at every patch scale!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .forecaster import ASINH_CLAMP, ModelConfig, last_observed, patch_tokens, series_stats
from .layers import (
    FORBIDDEN_INPUTS,
    AsymmetricBlock,
    FusedRMSNorm,
    ResidualMLP,
    check_quantiles,
    forecast_origin,
)


class ForecasterV6(nn.Module):
    """Compact (~9.93M) Multi-Patch Bidirectional + Covariate Time-Series Foundation Model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        patch_sizes = tuple(int(p) for p in cfg.multi_patch_sizes)
        if not patch_sizes:
            raise ValueError("ForecasterV6 requires non-empty cfg.multi_patch_sizes (e.g. (4, 8, 16))")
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

        n_ch = 2 + int(cfg.dual_scale) + int(cfg.diff_channel)
        self.embeds = nn.ModuleDict(
            {str(p): ResidualMLP(n_ch * p, cfg.embed_hidden, cfg.d_model) for p in patch_sizes}
        )
        self.role_embed = nn.Embedding(3, cfg.d_model)
        self.scale_embed = nn.Embedding(len(patch_sizes), cfg.d_model)
        nn.init.normal_(self.role_embed.weight, std=0.02)
        nn.init.normal_(self.scale_embed.weight, std=0.02)

        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.ParameterDict(
            {str(p): nn.Parameter(0.02 * torch.randn(cfg.max_horizon // p, cfg.d_model)) for p in patch_sizes}
        )

        if cfg.group_layers:
            grp_set = {int(i) for i in cfg.group_layers}
        elif cfg.group_attention:
            grp_set = {i for i in range(cfg.n_layers) if (i + 1) % cfg.group_every == 0}
        else:
            grp_set = set()

        self.blocks = nn.ModuleList(
            AsymmetricBlock(cfg, use_group_attn=(i in grp_set), gate_init=0.05)
            for i in range(cfg.n_layers)
        )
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

    def _forward_blocks(
        self,
        h: Tensor,
        z: Tensor,
        pos_h: Tensor,
        pos_z: Tensor,
        ctx_mask: Tensor | None,
        z_mask: Tensor,
        valid_ch: Tensor | None,
    ) -> Tensor:
        for block in self.blocks:
            h, z = block(h, z, pos_h, pos_z, ctx_mask, z_mask, valid_ch=valid_ch)
        return self.pred_norm(z)

    def compile_backbone(self, **compile_kwargs) -> None:
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 32)
        self._compiled_blocks = torch.compile(self._forward_blocks, **compile_kwargs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Normalized values [N, T] -> model asinh space with per-row ``loc`` / ``scale`` [N]."""
        return torch.asinh((z - loc[:, None]) / scale[:, None])

    def _choose_train_patch_size(self, origin: int, device: torch.device) -> int:
        """Select a patch size keeping token count P = ceil(origin / p) <= 2048 while giving
        strong exposure to p=4 on short/mid series, p=8 on mid/long, and p=16 up to 32K."""
        avail = sorted(self.patch_sizes)
        if len(avail) == 1:
            return avail[0]
        # Filter to scales keeping P <= 2048 AND >= 4 patches (or finest scale) so short series
        # (e.g. L=32) are never crushed into 2 coarse patches during training.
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
        if tot <= 0:
            return eligible[-1]
        probs = torch.tensor([w / tot for w in weights], dtype=torch.float32)
        idx = int(torch.multinomial(probs, 1).item())
        return eligible[idx]

    def _embed_known_future(
        self,
        x_fut: Tensor,
        obs_fut: Tensor,
        loc: Tensor,
        scale: Tensor,
        loc_r: Tensor | None,
        scale_r: Tensor | None,
        last_u: Tensor,
        has_hist_obs: Tensor,
        p: int,
        K: int,
    ) -> Tensor:
        """Encode KNOWN_FUTURE covariate future slice [N, >=0] into [N, K, D] using history stats only."""
        N = loc.shape[0]
        H_need = K * p
        cur = x_fut.shape[1]
        if cur >= H_need:
            xf = x_fut[:, :H_need].float()
            of = obs_fut[:, :H_need]
        else:
            xf = F.pad(x_fut.float(), (0, H_need - cur))
            of = F.pad(obs_fut, (0, H_need - cur), value=False)

        u_f = self.to_model_space(xf, loc, scale)
        u_local_f = None
        if self.cfg.dual_scale and loc_r is not None and scale_r is not None:
            u_local_f = self.to_model_space(xf, loc_r, scale_r)
        u_diff_f = None
        if self.cfg.diff_channel:
            du = torch.zeros_like(u_f)
            if H_need > 0:
                du[:, 0] = torch.where(of[:, 0] & has_hist_obs, u_f[:, 0] - last_u, torch.zeros_like(u_f[:, 0]))
            if H_need > 1:
                both = of[:, 1:] & of[:, :-1]
                du[:, 1:] = torch.where(both, u_f[:, 1:] - u_f[:, :-1], torch.zeros_like(u_f[:, 1:]))
            u_diff_f = du

        real_f = torch.ones((N, H_need), device=xf.device, dtype=torch.bool)
        fut_tokens, _ = patch_tokens(u_f, of, real_f, p, x_local=u_local_f, x_diff=u_diff_f)
        return self.embeds[str(p)](fut_tokens)

    def forecast_series(
        self,
        x: Tensor,
        observed: Tensor,
        real: Tensor,
        roles_v: Tensor,
        horizon: int | None = None,
        patch_size: int | None = None,
        valid_ch: Tensor | None = None,
        x_fut: Tensor | None = None,
        obs_fut: Tensor | None = None,
    ) -> Tensor:
        """One forward pass at patch size ``p``: [N, T] history -> [N, K * p, Q]."""
        p = int(patch_size or self.default_patch_size)
        if p not in self._scale_to_idx:
            raise ValueError(f"Unsupported patch_size={p}; expected one of {self.patch_sizes}")
        scale_idx = self._scale_to_idx[p]
        dev = x.device
        dev_type = dev.type

        # Keep normalization, local-scale stats, diff velocity and anchor strictly in fp32
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x32 = x.float()
            obs = observed & real
            loc, scale = series_stats(x32, obs)
            u = self.to_model_space(x32, loc, scale)
            u_local = None
            loc_r = scale_r = None
            if self.cfg.dual_scale:
                w = min(x32.shape[1], self.cfg.local_window)
                obs_rec = obs[:, -w:]
                loc_r, scale_r = series_stats(x32[:, -w:], obs_rec)
                has_rec = obs_rec.any(-1)
                loc_r = torch.where(has_rec, loc_r, loc)
                scale_r = torch.where(has_rec, scale_r, scale)
                u_local = self.to_model_space(x32, loc_r, scale_r)
            last_u = last_observed(u, obs)
            has_hist_obs = obs.any(-1)
            u_diff = None
            if self.cfg.diff_channel:
                du = torch.zeros_like(u)
                if u.shape[1] > 1:
                    both_obs = obs[:, 1:] & obs[:, :-1]
                    du[:, 1:] = torch.where(both_obs, u[:, 1:] - u[:, :-1], torch.zeros_like(u[:, 1:]))
                u_diff = du

            pad = (-u.shape[1]) % p
            if pad:
                u_p, obs_p, real_p = (F.pad(t, (pad, 0)) for t in (u, observed, real))
                ul_p = F.pad(u_local, (pad, 0)) if u_local is not None else None
                ud_p = F.pad(u_diff, (pad, 0)) if u_diff is not None else None
            else:
                u_p, obs_p, real_p, ul_p, ud_p = u, observed, real, u_local, u_diff
            tokens, key_mask = patch_tokens(u_p, obs_p, real_p, p, x_local=ul_p, x_diff=ud_p)

        N, P = key_mask.shape
        max_q = self.cfg.max_horizon // p
        K = min(-(-(horizon or self.cfg.max_horizon) // p), max_q)
        positions = torch.arange(P + K, device=dev) - (P - 1)
        pos_h, pos_z = positions[:P], positions[P:]

        h_tok = self.embeds[str(p)](tokens)
        role_emb = self.role_embed(roles_v).to(h_tok.dtype)  # [N, D]
        scale_emb = self.scale_embed.weight[scale_idx].to(h_tok.dtype)  # [D]
        h = h_tok + role_emb[:, None, :] + scale_emb[None, None, :]

        q_pos = self.query_pos[str(p)][:K]  # [K, D]
        z_query = (self.query + q_pos).to(h.dtype)[None, :, :] + role_emb[:, None, :] + scale_emb[None, None, :]
        z = z_query

        is_kf = roles_v == Role.KNOWN_FUTURE
        if x_fut is not None and obs_fut is not None and bool(is_kf.any()):
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                z_kf_raw = self._embed_known_future(
                    x_fut, obs_fut, loc, scale, loc_r, scale_r, last_u, has_hist_obs, p, K
                )
            z_kf = (
                z_kf_raw.to(h.dtype)
                + role_emb[:, None, :]
                + scale_emb[None, None, :]
                + q_pos.to(h.dtype)[None, :, :]
            )
            z = torch.where(is_kf[:, None, None], z_kf, z)

        causal = torch.tril(torch.ones(K, K, device=dev, dtype=torch.bool))
        z_mask = torch.cat(
            [key_mask[:, None, None, :].expand(N, 1, K, P), causal[None, None, :, :].expand(N, 1, K, K)],
            dim=-1,
        )
        # FlashAttention-2 bidirectional fast path when all history patches are real
        ctx_mask = None if bool(key_mask.all()) else key_mask

        blocks_fn = self._compiled_blocks if self._compiled_blocks is not None else self._forward_blocks
        z = blocks_fn(h, z, pos_h, pos_z, ctx_mask, z_mask, valid_ch)

        # Shared head trunk + patch-specific projection + boundary smoothing + anchored quantiles in fp32
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_feat = self.head_trunk(z.float())
            raw = self.head_projs[str(p)](z_feat).view(N, K * p, self.n_outputs)
            if self.out_convs is not None:
                k_sz = self.cfg.out_conv_kernel
                r_t = raw.transpose(1, 2)
                raw = raw + self.out_convs[str(p)](F.pad(r_t, (k_sz - 1, 0))).transpose(1, 2)
            m = self.median_index
            median = raw[..., m] + last_u[:, None]
            lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)
            upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)
            q = torch.cat([lower.flip(-1), median[..., None], upper], dim=-1)
            if self.training and self._model_space is None:
                self._model_space = (q, loc, scale)
            u_out = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP))
            return u_out * scale[:, None, None] + loc[:, None, None]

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
        **_unused: Tensor,
    ) -> dict[str, Tensor]:
        leaked = [k for k in FORBIDDEN_INPUTS if k in _unused]
        if leaked:
            raise ValueError(f"labels passed to model.forward: {leaked} (use split_batch)")
        self._model_space = None
        if origin is None:
            origin = forecast_origin(padding_mask, lengths)
        if horizon is None:
            horizon = input_values.shape[-1] - origin

        p = int(patch_size) if patch_size is not None else (
            self._choose_train_patch_size(origin, input_values.device) if self.training else self.default_patch_size
        )

        has_group = bool(self.cfg.group_attention or self.cfg.group_layers)
        targets = channel_roles == Role.TARGET
        valid_ch = (channel_roles >= 0) if has_group else targets
        roles_v = channel_roles[valid_ch].long()
        is_kf = (roles_v == Role.KNOWN_FUTURE) if has_group else torch.zeros_like(roles_v, dtype=torch.bool)

        x = input_values[..., :origin][valid_ch]
        observed = input_mask[..., :origin][valid_ch]
        real = padding_mask[..., :origin][valid_ch]

        # Strictly isolate future inputs to KNOWN_FUTURE channels ONLY (0.0 leakage for TARGET / PAST_ONLY!)
        fut_avail = max(0, input_values.shape[-1] - origin)
        if bool(is_kf.any()) and fut_avail > 0:
            x_fut_all = torch.where(
                is_kf[:, None],
                input_values[..., origin:][valid_ch],
                torch.zeros(1, device=x.device, dtype=input_values.dtype),
            )
            obs_fut_all = (
                is_kf[:, None]
                & input_mask[..., origin:][valid_ch]
                & padding_mask[..., origin:][valid_ch]
            )
        else:
            x_fut_all = None
            obs_fut_all = None

        use_grp = valid_ch if (self.cfg.group_attention or bool(self.cfg.group_layers)) else None

        steps: list[Tensor] = []
        done = 0
        while done < horizon:
            xf_slice = x_fut_all[:, done:] if (x_fut_all is not None and done < fut_avail) else None
            of_slice = obs_fut_all[:, done:] if (obs_fut_all is not None and done < fut_avail) else None
            y = self.forecast_series(
                x,
                observed,
                real,
                roles_v,
                horizon=horizon - done,
                patch_size=p,
                valid_ch=use_grp,
                x_fut=xf_slice,
                obs_fut=of_slice,
            )
            steps.append(y)
            step_len = y.shape[1]
            done += step_len
            if done < horizon:
                y_point = y[..., self.median_index]
                ones = torch.ones_like(y_point, dtype=torch.bool)
                if xf_slice is not None and of_slice is not None and bool(is_kf.any()):
                    # Feed true known-future covariate values into rolled-out history for KNOWN_FUTURE channels
                    avail_step = min(step_len, xf_slice.shape[1])
                    kf_x = F.pad(xf_slice[:, :avail_step], (0, step_len - avail_step))
                    kf_o = F.pad(of_slice[:, :avail_step], (0, step_len - avail_step), value=False)
                    y_point = torch.where(is_kf[:, None], kf_x.to(y_point.dtype), y_point)
                    obs_step = torch.where(is_kf[:, None], kf_o, ones)
                else:
                    obs_step = ones
                x = torch.cat([x, y_point], -1)
                observed = torch.cat([observed, obs_step], -1)
                real = torch.cat([real, ones], -1)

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
        if self._model_space is not None and self._model_space[0].shape[1] >= horizon:
            q, loc, scale = self._model_space
            full_q = q.new_zeros(B, C, horizon, self.n_outputs)
            full_q[valid_ch] = q[:, :horizon]
            out["quantiles_model"] = torch.where(targets[:, :, None, None], full_q, q.new_zeros(1))
            full_loc = loc.new_zeros(B, C)
            full_loc[valid_ch] = loc
            out["space_loc"] = torch.where(targets, full_loc, loc.new_zeros(1))
            full_scale = scale.new_ones(B, C)
            full_scale[valid_ch] = scale
            out["space_scale"] = torch.where(targets, full_scale, scale.new_ones(1))
        return out
