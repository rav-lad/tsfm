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

from .layers import QUANTILES, Block, ResidualMLP, SeriesForecaster, check_quantiles


@dataclass
class ModelConfig:
    patch_size: int = 16
    d_model: int = 192
    n_layers: int = 6  # context encoder
    n_pred_layers: int = 3  # predictor
    n_heads: int = 3
    ffn_hidden: int = 512
    embed_hidden: int = 384
    head_hidden: int = 384
    max_horizon: int = 1024
    rope_base: float = 10_000.0
    quantiles: tuple[float, ...] = QUANTILES


ASINH_CLAMP = 20.0  # sinh(20) ~ 2.4e8 normalized units: no overflow in fp32


def patch_tokens(x: Tensor, observed: Tensor, real: Tensor, p: int) -> tuple[Tensor, Tensor]:
    """[N, T] (T multiple of p) -> tokens [N, T/p, 2p] (values ++ mask), key mask [N, T/p]."""
    N, T = x.shape
    obs = observed & real
    x = torch.where(obs, x, torch.zeros_like(x))
    tokens = torch.cat([x.view(N, T // p, p), obs.view(N, T // p, p).to(x.dtype)], dim=-1)
    return tokens, real.view(N, T // p, p).any(-1)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.embed = ResidualMLP(2 * cfg.patch_size, cfg.embed_hidden, cfg.d_model)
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

        self.encoder = PatchEncoder(cfg)
        self.enc_norm = nn.RMSNorm(cfg.d_model)
        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.Parameter(0.02 * torch.randn(self.max_queries, cfg.d_model))
        self.predictor = nn.ModuleList(Block(cfg) for _ in range(cfg.n_pred_layers))
        self.pred_norm = nn.RMSNorm(cfg.d_model)
        self.head = ResidualMLP(cfg.d_model, cfg.head_hidden, cfg.patch_size * self.n_outputs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _history_tokens(self, x: Tensor, observed: Tensor, real: Tensor) -> tuple[Tensor, Tensor]:
        pad = (-x.shape[1]) % self.cfg.patch_size
        if pad:  # left-pad so the last patch ends exactly at the origin
            x, observed, real = (F.pad(t, (pad, 0)) for t in (x, observed, real))
        return patch_tokens(x, observed, real, self.cfg.patch_size)

    def forecast_series(self, x: Tensor, observed: Tensor, real: Tensor, horizon: int | None = None) -> Tensor:
        """One pass: [N, T] history -> [N, K * patch_size, Q], K = ceil(horizon / patch_size)
        (at most max_horizon / patch_size)."""
        p = self.cfg.patch_size
        loc, scale = series_stats(x, observed & real)
        x = self.to_model_space(x, loc, scale)
        tokens, key_mask = self._history_tokens(x, observed, real)
        N, P = key_mask.shape
        K = min(-(-(horizon or self.cfg.max_horizon) // p), self.max_queries)
        # positions counted from the origin: history -(P-1)..0, future patches 1..K
        positions = torch.arange(P + K, device=x.device) - (P - 1)
        h = self.encoder(tokens, positions[:P], key_mask)

        queries = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
        z = torch.cat([self.enc_norm(h), queries], 1)
        mask = torch.cat([key_mask, key_mask.new_ones(N, K)], 1)
        for block in self.predictor:
            z = block(z, positions, mask)
        z = self.pred_norm(z[:, P:])

        raw = self.head(z).view(N, K * p, self.n_outputs)
        m = self.median_index
        median = raw[..., m] + last_observed(x, observed & real)[:, None].to(raw.dtype)
        lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)  # levels m-1 .. 0
        upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)  # levels m+1 .. Q-1
        q = torch.cat([lower.flip(-1), median[..., None], upper], -1)
        if self.training and self._model_space is None:  # first pass: the loss is computed in this space
            self._model_space = (q, loc, scale)
        u = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP))
        return u * scale[:, None, None].to(u.dtype) + loc[:, None, None].to(u.dtype)

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Median/MAD-normalized values [N, T] -> model space, with per-row ``loc`` / ``scale`` [N]."""
        return torch.asinh((z - loc[:, None]) / scale[:, None])

    def forward(self, *args, **kwargs) -> dict[str, Tensor]:
        self._model_space = None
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
