"""The tsfm forecaster: context encoder + predictor + anchored quantile head.

    TARGET channels, history only            [N, L]
    -> per-series u = asinh((x - mean) / std)
    -> patches of 16 (values ++ mask)        [N, P, 32]
    -> residual MLP embedding + encoder      n_layers x Block, bidirectional   -> h [N, P, d]
    -> predictor over [RMSNorm(h) ; K future queries]   n_pred_layers x Block  -> z [N, K, d]
    -> per-patch head: 16 steps x Q quantiles, direct up to max_horizon (no rollout)

Normalization: the statistics come from the observed history only; asinh keeps spikes and heavy
tails in a bounded range. The batch arrives median/MAD normalized (``collate_episodes``); an affine
re-normalization of an affine one is exactly the same normalization of the raw series.

Quantile head: the median is the last observed history value plus a learned offset (explicit
level anchoring: a random walk only needs offset 0), the other levels are the median -/+
cumulative softplus widths, so quantiles never cross. asinh is monotone, so quantiles map back
exactly with sinh.

In training mode ``forward`` also returns the quantiles in the model space (``quantiles_model``)
with ``space_loc`` / ``space_scale``: the trainer computes the pinball loss there.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .layers import (
    FORBIDDEN_INPUTS,
    QUANTILES,
    AsymmetricBlock,
    Block,
    FusedRMSNorm,
    ResidualMLP,
    SeriesForecaster,
    check_quantiles,
    forecast_origin,
)


@dataclass
class ModelConfig:
    patch_size: int = 16
    d_model: int = 192
    n_layers: int = 6  # context encoder (or unified depth when unified_asymmetric=True)
    n_pred_layers: int = 3  # predictor (unused when unified_asymmetric=True)
    n_heads: int = 3
    ffn_hidden: int = 512
    embed_hidden: int = 384
    head_hidden: int = 384
    max_horizon: int = 1024
    rope_base: float = 10_000.0
    quantiles: tuple[float, ...] = QUANTILES
    unified_asymmetric: bool = False  # single deep stack; queries never modify context and are K-invariant
    dual_scale: bool = False  # add recent-window normalized channel alongside global asinh channel
    local_window: int = 256  # recent history window for dual_scale
    out_conv_kernel: int = 0  # optional zero-init causal depthwise 1D conv smoothing patch boundaries
    group_attention: bool = False  # zero-init gated cross-channel GroupAttention across variates
    group_every: int = 2  # insert GroupAttention every Nth block (e.g. 2 -> blocks 1, 3, 5, 7, 9)
    diff_channel: bool = False  # add first-difference velocity channel du_t = u_t - u_{t-1} alongside u
    causal_dhf: bool = False  # V5: causal prefix norm + Decoupled Horizon Forecasting (multi-origin)
    dhf_n_origins: int = 4  # extra sampled interior DHF query origins per sequence during training
    dhf_short_patches: int = 6  # horizon patches per sampled DHF origin (6 x 8 = 48 steps)
    dhf_aux_patches: int = 3  # dense auxiliary short-horizon patches predicted at every context patch (3 x 8 = 24)
    multi_patch_sizes: tuple[int, ...] = ()  # V6: e.g. (4, 8, 16) activates ForecasterV6 multi-patch backbone
    group_layers: tuple[int, ...] = ()  # V6: explicit 0-based block indices using bidirectional GroupAttention
    # V8 additions (default False/0 so all V1-V7 checkpoints deserialize cleanly!)
    v8_tiled_dhf: bool = False  # V8: causal encoder + Timestral Full-Sequence Tiled DHF + Value Residual + PerDimScale
    rotary_fraction: float = 0.5  # Partial RoPE fraction (Timestral Sec. 3.3)
    calendar_dim: int = 0  # Optional universal calendar/frequency embedding dim (e.g. 14; 0 = disabled)
    calendar_drop_prob: float = 0.25  # Drop calendar features during training for timestamp-free invariance
    dhf_max_pred_tokens: int = 256  # Cap tiled interior prediction tokens on ultra-long sequences (O(P) VRAM)
    dhf_max_block_patches: int = 32  # Maximum forecast block length in patches for tiled DHF blocks
    # V8-Pro Plug-and-Play Decoupled Covariate Adapter (Tafsut Sec. 4.2 + Timestral Sec. 3.2)
    covariate_adapter: bool = False
    adapter_d_model: int = 160
    adapter_layers: int = 4
    adapter_heads: int = 4
    adapter_ffn_hidden: int = 384
    adapter_patch_size: int = 8


ASINH_CLAMP = 20.0  # sinh(20) ~ 2.4e8 normalized units: no overflow in fp32


def patch_tokens(
    x: Tensor,
    observed: Tensor,
    real: Tensor,
    p: int,
    x_local: Tensor | None = None,
    x_diff: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """[N, T] (T multiple of p) -> tokens [N, T/p, (2|3|4)*p], key mask [N, T/p]."""
    N, T = x.shape
    obs = observed & real
    x = torch.where(obs, x, torch.zeros_like(x))
    parts = [x.view(N, T // p, p)]
    if x_local is not None:
        xl = torch.where(obs, x_local, torch.zeros_like(x_local))
        parts.append(xl.view(N, T // p, p))
    if x_diff is not None:
        xd = torch.where(obs, x_diff, torch.zeros_like(x_diff))
        parts.append(xd.view(N, T // p, p))
    parts.append(obs.view(N, T // p, p).to(x.dtype))
    return torch.cat(parts, dim=-1), real.view(N, T // p, p).any(-1)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, in_dim: int | None = None) -> None:
        super().__init__()
        d_in = in_dim if in_dim is not None else 2 * cfg.patch_size
        self.embed = ResidualMLP(d_in, cfg.embed_hidden, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))

    def forward(self, tokens: Tensor, positions: Tensor, key_mask: Tensor) -> Tensor:
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h, positions, key_mask)
        return h


def last_observed(x: Tensor, observed: Tensor) -> Tensor:
    """Last observed value of each row of ``x`` [N, T] (0 if none)."""
    T = x.shape[1]
    idx = (T - 1 - observed.flip(-1).to(torch.int8).argmax(-1)).clamp_min(0)
    last = x.gather(1, idx[:, None])[:, 0]
    return torch.where(observed.any(-1), last, torch.zeros_like(last))


def series_stats(x: Tensor, observed: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Per-row (mean, std) [N] of the observed values; std 1 for constant series."""
    w = observed.to(x.dtype)
    n = w.sum(-1).clamp_min(1.0)
    loc = (x * w).sum(-1) / n
    scale = (((x - loc[:, None]) * w) ** 2).sum(-1).div(n).sqrt()
    return loc, torch.where(scale < eps, torch.ones_like(scale), scale)


class Forecaster(SeriesForecaster):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        if cfg.max_horizon % cfg.patch_size:
            raise ValueError("max_horizon must be a multiple of patch_size")
        q = check_quantiles(cfg.quantiles)
        self.quantile_levels = q
        self.n_outputs = len(q)
        self.median_index = q.index(0.5)
        self.max_queries = cfg.max_horizon // cfg.patch_size
        self._model_space: tuple[Tensor, Tensor, Tensor] | None = None

        if cfg.group_attention and not cfg.unified_asymmetric:
            raise ValueError("group_attention requires unified_asymmetric=True")
        if cfg.group_attention and cfg.group_every < 1:
            raise ValueError("group_every must be >= 1")
        n_ch = 2 + int(cfg.dual_scale) + int(cfg.diff_channel)
        in_dim = n_ch * cfg.patch_size
        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.Parameter(0.02 * torch.randn(self.max_queries, cfg.d_model))
        if cfg.unified_asymmetric:
            self.embed = ResidualMLP(in_dim, cfg.embed_hidden, cfg.d_model)
            self.blocks = nn.ModuleList(
                AsymmetricBlock(
                    cfg,
                    use_group_attn=cfg.group_attention and ((i + 1) % cfg.group_every == 0),
                )
                for i in range(cfg.n_layers)
            )
        else:
            self.encoder = PatchEncoder(cfg, in_dim=in_dim)
            self.enc_norm = FusedRMSNorm(cfg.d_model)
            self.predictor = nn.ModuleList(Block(cfg) for _ in range(cfg.n_pred_layers))
        self.pred_norm = FusedRMSNorm(cfg.d_model)
        self.head = ResidualMLP(cfg.d_model, cfg.head_hidden, cfg.patch_size * self.n_outputs)
        if cfg.out_conv_kernel > 0:
            self.out_conv = nn.Conv1d(
                self.n_outputs, self.n_outputs, kernel_size=cfg.out_conv_kernel, groups=self.n_outputs
            )
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)
        else:
            self.out_conv = None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _history_tokens(
        self,
        x: Tensor,
        observed: Tensor,
        real: Tensor,
        x_local: Tensor | None = None,
        x_diff: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        pad = (-x.shape[1]) % self.cfg.patch_size
        if pad:  # left-pad so the last patch ends exactly at the origin
            x, observed, real = (F.pad(t, (pad, 0)) for t in (x, observed, real))
            if x_local is not None:
                x_local = F.pad(x_local, (pad, 0))
            if x_diff is not None:
                x_diff = F.pad(x_diff, (pad, 0))
        return patch_tokens(x, observed, real, self.cfg.patch_size, x_local=x_local, x_diff=x_diff)

    def forecast_series(
        self,
        x: Tensor,
        observed: Tensor,
        real: Tensor,
        horizon: int | None = None,
        valid_ch: Tensor | None = None,
    ) -> Tensor:
        """One pass: [N, T] history -> [N, K * patch_size, Q], K = ceil(horizon / patch_size)
        (at most max_horizon / patch_size). When ``valid_ch`` [B, C] is given and
        ``cfg.group_attention`` is enabled, rows correspond to ``valid_ch``'s True entries
        and GroupAttention exchanges information across variates of each episode."""
        p = self.cfg.patch_size
        dev_type = x.device.type

        # Keep statistics, asinh normalization and last-value anchor strictly in fp32
        # so bf16 mixed precision on the Transformer stack never degrades anchoring.
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x32 = x.float()
            obs = observed & real
            loc, scale = series_stats(x32, obs)
            u = self.to_model_space(x32, loc, scale)
            u_local = None
            if self.cfg.dual_scale:
                w = min(x32.shape[1], self.cfg.local_window)
                obs_rec = obs[:, -w:]
                loc_r, scale_r = series_stats(x32[:, -w:], obs_rec)
                has_rec = obs_rec.any(-1)
                loc_r = torch.where(has_rec, loc_r, loc)
                scale_r = torch.where(has_rec, scale_r, scale)
                u_local = self.to_model_space(x32, loc_r, scale_r)
            last_u = last_observed(u, obs)
            u_diff = None
            if self.cfg.diff_channel:
                du = torch.zeros_like(u)
                if u.shape[1] > 1:
                    both_obs = obs[:, 1:] & obs[:, :-1]
                    du[:, 1:] = torch.where(both_obs, u[:, 1:] - u[:, :-1], torch.zeros_like(u[:, 1:]))
                u_diff = du
            tokens, key_mask = self._history_tokens(u, observed, real, x_local=u_local, x_diff=u_diff)

        N, P = key_mask.shape
        K = min(-(-(horizon or self.cfg.max_horizon) // p), self.max_queries)
        # positions counted from the origin: history -(P-1)..0, future patches 1..K
        positions = torch.arange(P + K, device=x.device) - (P - 1)

        if self.cfg.unified_asymmetric:
            h = self.embed(tokens)
            z = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
            causal = torch.tril(torch.ones(K, K, device=x.device, dtype=torch.bool))
            z_mask = torch.cat(
                [key_mask[:, None, None, :].expand(N, 1, K, P), causal[None, None, :, :].expand(N, 1, K, K)],
                dim=-1,
            )
            ctx_mask = None if bool(key_mask.all()) else key_mask
            pos_h, pos_z = positions[:P], positions[P:]
            for block in self.blocks:
                h, z = block(h, z, pos_h, pos_z, ctx_mask, z_mask, valid_ch=valid_ch)
            z = self.pred_norm(z)
        else:
            h = self.encoder(tokens, positions[:P], key_mask)
            queries = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
            z = torch.cat([self.enc_norm(h), queries], 1)
            mask = torch.cat([key_mask, key_mask.new_ones(N, K)], 1)
            for block in self.predictor:
                z = block(z, positions, mask)
            z = self.pred_norm(z[:, P:])

        # Output head, causal boundary smoothing, anchoring and sinh back-projection in fp32
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            raw = self.head(z.float()).view(N, K * p, self.n_outputs)
            if self.out_conv is not None:
                k_sz = self.cfg.out_conv_kernel
                r_t = raw.transpose(1, 2)  # [N, Q, H]
                raw = raw + self.out_conv(F.pad(r_t, (k_sz - 1, 0))).transpose(1, 2)
            m = self.median_index
            median = raw[..., m] + last_u[:, None]
            lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)  # levels m-1 .. 0
            upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)  # levels m+1 .. Q-1
            q = torch.cat([lower.flip(-1), median[..., None], upper], -1)
            if self.training and self._model_space is None:  # first pass: the loss is computed in this space
                self._model_space = (q, loc, scale)
            u_out = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP))
            return u_out * scale[:, None, None] + loc[:, None, None]

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Median/MAD-normalized values [N, T] -> model space, with per-row ``loc`` / ``scale`` [N]."""
        return torch.asinh((z - loc[:, None]) / scale[:, None])

    def _forward_grouped(
        self,
        input_values: Tensor,
        input_mask: Tensor,
        padding_mask: Tensor,
        channel_roles: Tensor,
        lengths: Tensor,
        horizon: int | None = None,
        **_unused: Tensor,
    ) -> dict[str, Tensor]:
        """Group-aware batch forward: runs on all valid channels (``channel_roles >= 0``)
        so TARGET channels attend to co-variates and fellow targets via GroupAttention,
        while strictly reading only ``input_values[..., :origin]`` and returning predictions
        and model-space stats on TARGET channels only."""
        leaked = [k for k in FORBIDDEN_INPUTS if k in _unused]
        if leaked:
            raise ValueError(f"labels passed to model.forward: {leaked} (use split_batch)")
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
            y = self.forecast_series(x, observed, real, horizon - done, valid_ch=valid_ch)
            steps.append(y)
            done += y.shape[1]
            if done < horizon:  # rollout all valid channels coherently
                y_point = y[..., self.median_index]
                ones = torch.ones_like(y_point, dtype=torch.bool)
                x = torch.cat([x, y_point], -1)
                observed, real = torch.cat([observed, ones], -1), torch.cat([real, ones], -1)
        pred_valid = torch.cat(steps, 1)[:, :horizon]  # [N_valid, horizon, Q]

        B, C = channel_roles.shape
        full_valid = pred_valid.new_zeros(B, C, horizon, self.n_outputs)
        full_valid[valid_ch] = pred_valid
        full = torch.where(targets[:, :, None, None], full_valid, pred_valid.new_zeros(1))
        out: dict[str, Tensor] = {
            "prediction": full[..., self.median_index],
            "quantiles": full,
            "target_channels": targets,
        }
        if self._model_space is not None:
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

    def forward(self, *args, **kwargs) -> dict[str, Tensor]:
        self._model_space = None
        if self.cfg.group_attention:
            return self._forward_grouped(*args, **kwargs)
        out = super().forward(*args, **kwargs)
        if self._model_space is not None:
            q, loc, scale = self._model_space
            targets = out["target_channels"]
            B, C, H, Q = out["quantiles"].shape
            full = q.new_zeros(B, C, H, Q)
            full[targets] = q[:, :H]
            out["quantiles_model"] = full
            out["space_loc"] = loc.new_zeros(B, C).index_put((targets.nonzero(as_tuple=True)), loc)
            out["space_scale"] = scale.new_ones(B, C).index_put((targets.nonzero(as_tuple=True)), scale)
        return out
