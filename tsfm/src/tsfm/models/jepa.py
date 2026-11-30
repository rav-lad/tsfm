"""Patch forecaster E0: context encoder + latent predictor + anchored quantile head.

    TARGET channels, history only            [N, L]
    -> patches of 16 (values ++ mask)        [N, P, 32]
    -> residual MLP embedding + encoder      n_layers x Block, bidirectional   -> h [N, P, d]
    -> predictor over [RMSNorm(h) ; K future queries]   n_pred_layers x Block  -> z_hat [N, K, d]
    -> per-patch head: 16 steps x Q quantiles, direct up to max_horizon (no rollout)

Quantile head: the median is the last observed history value plus a learned
offset (explicit level anchoring: a random walk only needs offset 0), the other
levels are the median -/+ cumulative softplus widths, so quantiles never cross.

The names (``JepaConfig``, presets ``jepa_e0*``) come from the JEPA experiment: E1
added an EMA target encoder and a latent-prediction loss on top of this forecaster,
and was worse than E0, the same model trained with the forecast loss only
(reports/EXPERIMENTS.md). Only E0 is kept; E1 is in the git tag ``pre-cleanup``.

Normalization (``normalization``, roadmap phase 1): the batch arrives median/MAD
normalized (``collate_episodes``); the model may re-normalize each series from its
visible history before the encoder, ``u = T((z - m) / s)``, and maps its quantiles
back with the inverse. An affine re-normalization of an affine one is exactly that
normalization of the raw series, so no data-side change is needed.

- ``median_mad``: identity (m = 0, s = 1), the original model;
- ``mean_std``: m, s = mean / std of the observed history (N2);
- ``last_diff``: m = last observed value, s = mean |first difference| (N4);
- ``*_asinh``: T = asinh after the affine step (N1 = ``median_mad_asinh``, N3 = ``mean_std_asinh``,
  the best one).

Multi-origin supervision (``multi_origin_weight``): in training, ``forward`` also returns
``multi_origin_loss``, the pinball loss of forecasts made from two past origins of each target
history. Each prefix is truly truncated (no step after its origin is gathered) and re-normalized
from its own values, so neither its future nor the batch scaler reaches it (see ``MO_*``).

Two resolutions (``two_resolution`` = R > 0): native patches cover the last R steps only; the
older history is averaged over blocks of COARSE_FACTOR observed steps and cut into tokens of
patch_size blocks (values ++ observed fraction, COARSE_FACTOR * patch_size native steps each).
Both grids end at the same boundary, R steps before the origin, so every step is in exactly one
token; the same embedding and encoder see both scales, coarse tokens get a learned scale vector
and their positions are the centers of the native patches they cover. A history of at most R
steps gives exactly the single-resolution forecast.

When it is not the identity, ``forward`` also returns the first-pass quantiles in
the model space (``quantiles_model``) with ``space_loc`` / ``space_scale``, and the
trainer computes the pinball loss there (``to_model_space`` maps the labels). T is
monotone, so a quantile in u is the image of the same quantile in z.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import QUANTILES, Block, ResidualMLP, SeriesForecaster, check_quantiles


@dataclass
class JepaConfig:
    patch_size: int = 16
    d_model: int = 192
    n_layers: int = 6  # context encoder
    n_pred_layers: int = 3  # latent predictor
    n_heads: int = 3
    ffn_hidden: int = 512
    embed_hidden: int = 384
    head_hidden: int = 384
    max_horizon: int = 1024
    rope_base: float = 10_000.0
    quantiles: tuple[float, ...] = QUANTILES
    anchor_last: bool = True  # median = last observed value + offset
    normalization: str = "median_mad"  # see module docstring
    gated_attn: bool = False  # sigmoid gate on every attention output (roadmap §11.3)
    causal_encoder: bool = False  # history patches attend to themselves and earlier ones only (§9.1)
    dense_weight: float = 0.0  # > 0: auxiliary next-patch MAE from every encoder position (§9.1, needs causal)
    anchor_mix: bool = False  # median = learned mix of last / recent mean / damped trend + offset (§11.4)
    multi_origin_weight: float = 0.0  # > 0: auxiliary pinball loss from past origins (campaign exp. 1)
    two_resolution: int = 0  # > 0: native patches on the last N steps, coarser tokens before (exp. 2)


NORMALIZATIONS = ("median_mad", "median_mad_asinh", "mean_std", "mean_std_asinh", "last_diff", "last_diff_asinh")
ASINH_CLAMP = 20.0  # sinh(20) ~ 2.4e8 normalized units: no overflow in fp32

# multi-origin supervision (docs/campagne-timestral-5m.md, experiment 1): per target series,
# MO_ORIGINS origins drawn uniformly in its history (>= MO_MIN_HISTORY real steps before, one
# patch after), each forecasting the patches at MO_OFFSETS from a truly truncated prefix (last
# MO_MAX_CONTEXT steps) re-encoded and re-normalized on its own by the same encoder, predictor
# and head: the head is shared and conditioned on the offset through the future query positions.
MO_ORIGINS = 2
MO_OFFSETS = (1, 4, 16)  # in patches: blocks [o + (d-1) p, o + d p)
MO_MIN_HISTORY = 32
MO_MAX_CONTEXT = 512

COARSE_FACTOR = 4  # two resolutions: native steps averaged per coarse step


def patch_tokens(x: Tensor, observed: Tensor, real: Tensor, p: int) -> tuple[Tensor, Tensor]:
    """[N, T] (T multiple of p) -> tokens [N, T/p, 2p] (values ++ mask), key mask [N, T/p]."""
    N, T = x.shape
    obs = observed & real
    x = torch.where(obs, x, torch.zeros_like(x))
    tokens = torch.cat([x.view(N, T // p, p), obs.view(N, T // p, p).to(x.dtype)], dim=-1)
    return tokens, real.view(N, T // p, p).any(-1)


def coarse_tokens(x: Tensor, observed: Tensor, real: Tensor, p: int) -> tuple[Tensor, Tensor]:
    """[N, T] (T multiple of COARSE_FACTOR * p) -> tokens [N, T / (COARSE_FACTOR p), 2p]: per block
    of COARSE_FACTOR steps, the mean of its observed values (0 if none) ++ its observed fraction;
    key mask: the token covers a real step."""
    N, T = x.shape
    f, n_tok = COARSE_FACTOR, T // (COARSE_FACTOR * p)
    obs = observed & real
    w = obs.to(x.dtype).view(N, T // f, f)
    count = w.sum(-1)
    mean = torch.where(obs, x, torch.zeros_like(x)).view(N, T // f, f).sum(-1) / count.clamp_min(1.0)
    tokens = torch.cat([mean.view(N, n_tok, p), (count / f).view(N, n_tok, p)], dim=-1)
    return tokens, real.view(N, n_tok, f * p).any(-1)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: JepaConfig) -> None:
        super().__init__()
        self.embed = ResidualMLP(2 * cfg.patch_size, cfg.embed_hidden, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, cfg.causal_encoder) for _ in range(cfg.n_layers))

    def forward(self, tokens: Tensor, positions: Tensor, key_mask: Tensor, scale: Tensor | None = None) -> Tensor:
        h = self.embed(tokens)
        if scale is not None:  # [P, d] added to the embeddings (scale indication of coarse tokens)
            h = h + scale.to(h.dtype)
        for block in self.blocks:
            h = block(h, positions, key_mask)
        return h


def last_observed(x: Tensor, observed: Tensor) -> Tensor:
    """Last observed value of each row of ``x`` [N, T] (0 if none)."""
    T = x.shape[1]
    idx = (T - 1 - observed.flip(-1).to(torch.int8).argmax(-1)).clamp_min(0)
    last = x.gather(1, idx[:, None])[:, 0]
    return torch.where(observed.any(-1), last, torch.zeros_like(last))


ANCHOR_DAMPING = 0.98  # damped-trend anchor: the extrapolated slope saturates after ~50 steps
N_ANCHORS = 3


def anchor_candidates(x: Tensor, observed: Tensor, horizon: int, p: int) -> Tensor:
    """[N, T] history -> [N, horizon, 3] candidate levels: last observed value, mean of the
    last 2p observed points, and last value + damped slope (difference of the means of the
    last two patches / p). Missing windows fall back to the last value / a zero slope."""
    if x.shape[1] < 2 * p:
        x, observed = F.pad(x, (2 * p - x.shape[1], 0)), F.pad(observed, (2 * p - x.shape[1], 0))
    last = last_observed(x, observed)
    xs, w = x[:, -2 * p:], observed[:, -2 * p:].to(x.dtype)

    def mean(v: Tensor, wv: Tensor) -> tuple[Tensor, Tensor]:
        n = wv.sum(-1)
        return (v * wv).sum(-1) / n.clamp_min(1.0), n > 0

    recent, has = mean(xs, w)
    recent = torch.where(has, recent, last)
    (m0, h0), (m1, h1) = mean(xs[:, :p], w[:, :p]), mean(xs[:, p:], w[:, p:])
    slope = torch.where(h0 & h1, (m1 - m0) / p, torch.zeros_like(m1))
    h = torch.arange(1, horizon + 1, device=x.device, dtype=x.dtype)
    damp = ANCHOR_DAMPING * (1 - ANCHOR_DAMPING ** h) / (1 - ANCHOR_DAMPING)
    trend = last[:, None] + slope[:, None] * damp
    return torch.stack([last[:, None].expand_as(trend), recent[:, None].expand_as(trend), trend], -1)


def series_stats(x: Tensor, observed: Tensor, kind: str, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Per-row (loc, scale) [N] from the observed history only (``kind`` without ``_asinh``)."""
    ones, zeros = torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])
    if kind == "median_mad":
        return zeros, ones
    w = observed.to(x.dtype)
    n = w.sum(-1).clamp_min(1.0)
    if kind == "mean_std":
        loc = (x * w).sum(-1) / n
        scale = (((x - loc[:, None]) * w) ** 2).sum(-1).div(n).sqrt()
    elif kind == "last_diff":
        loc = last_observed(x, observed)
        both = (observed[:, 1:] & observed[:, :-1]).to(x.dtype)
        scale = ((x[:, 1:] - x[:, :-1]).abs() * both).sum(-1) / both.sum(-1).clamp_min(1.0)
    else:
        raise ValueError(f"unknown normalization {kind!r}")
    return loc, torch.where(scale < eps, ones, scale)


class JepaForecaster(SeriesForecaster):
    def __init__(self, cfg: JepaConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or JepaConfig()
        if cfg.max_horizon % cfg.patch_size:
            raise ValueError("max_horizon must be a multiple of patch_size")
        q = check_quantiles(cfg.quantiles)
        self.quantile_levels = q
        self.n_outputs = len(q)
        self.median_index = q.index(0.5)
        self.max_queries = cfg.max_horizon // cfg.patch_size
        if cfg.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}: {cfg.normalization!r}")
        self.norm_kind = cfg.normalization.removesuffix("_asinh")
        self.norm_asinh = cfg.normalization.endswith("_asinh")
        self.renormalizes = cfg.normalization != "median_mad"
        self._model_space: tuple[Tensor, Tensor, Tensor] | None = None

        self.encoder = PatchEncoder(cfg)
        self.enc_norm = nn.RMSNorm(cfg.d_model)
        self.query = nn.Parameter(0.02 * torch.randn(cfg.d_model))
        self.query_pos = nn.Parameter(0.02 * torch.randn(self.max_queries, cfg.d_model))
        self.predictor = nn.ModuleList(Block(cfg) for _ in range(cfg.n_pred_layers))
        self.pred_norm = nn.RMSNorm(cfg.d_model)
        self.head = ResidualMLP(cfg.d_model, cfg.head_hidden, cfg.patch_size * self.n_outputs)
        if cfg.dense_weight > 0 and not cfg.causal_encoder:
            raise ValueError("dense_weight needs causal_encoder: a bidirectional encoder sees the next patch")
        if cfg.multi_origin_weight > 0 and self.norm_kind == "median_mad":
            raise ValueError("multi_origin_weight needs a prefix-only normalization: the batch median/MAD "
                             "scaler uses the history after the auxiliary origins")
        self.dense_head = nn.Linear(cfg.d_model, cfg.patch_size) if cfg.dense_weight > 0 else None
        self._dense: tuple[Tensor, Tensor, Tensor] | None = None
        if cfg.anchor_mix:  # per future patch weights over N_ANCHORS; starts close to the last value
            self.anchor_logits = nn.Linear(cfg.d_model, N_ANCHORS)
            nn.init.zeros_(self.anchor_logits.weight)
            with torch.no_grad():
                self.anchor_logits.bias.copy_(torch.tensor([4.0, 0.0, 0.0]))
        if cfg.two_resolution:
            if cfg.two_resolution < 0 or cfg.two_resolution % cfg.patch_size:
                raise ValueError("two_resolution must be a positive multiple of patch_size")
            if cfg.dense_weight > 0:
                raise ValueError("dense_weight predicts native patches: not with two_resolution")
            # zero init (no random draw: the other weights start as in the single-resolution model)
            self.coarse_scale = nn.Parameter(torch.zeros(cfg.d_model))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ forecast
    def _history_tokens(self, x: Tensor, observed: Tensor, real: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """History [N, T] -> tokens [N, P, 2p], key mask [N, P], positions [P] in patches counted
        from the origin (last patch 0) and, with two resolutions, the coarse-token flags [P]."""
        p, R = self.cfg.patch_size, self.cfg.two_resolution
        pad = (-x.shape[1]) % p
        if pad:  # left-pad so the last patch ends exactly at the origin
            x, observed, real = (F.pad(t, (pad, 0)) for t in (x, observed, real))
        if not R or x.shape[1] <= R:
            tokens, key_mask = patch_tokens(x, observed, real, p)
            P = key_mask.shape[1]
            return tokens, key_mask, torch.arange(P, device=x.device) - (P - 1), None
        old = x.shape[1] - R  # steps before the boundary, left-padded to whole coarse tokens
        cpad = (-old) % (COARSE_FACTOR * p)
        c_tok, c_key = coarse_tokens(*(F.pad(t[:, :old], (cpad, 0)) for t in (x, observed, real)), p)
        n_tok, n_key = patch_tokens(x[:, old:], observed[:, old:], real[:, old:], p)
        Pc, Pn = c_key.shape[1], R // p
        back = torch.arange(Pc - 1, -1, -1, device=x.device, dtype=torch.float32)  # 0 = next to the boundary
        positions = torch.cat([-(Pn + COARSE_FACTOR * back + (COARSE_FACTOR - 1) / 2),
                               torch.arange(Pn, device=x.device, dtype=torch.float32) - (Pn - 1)])
        coarse = torch.arange(Pc + Pn, device=x.device) < Pc
        return torch.cat([c_tok, n_tok], 1), torch.cat([c_key, n_key], 1), positions, coarse

    def forecast_series(self, x: Tensor, observed: Tensor, real: Tensor, horizon: int | None = None) -> Tensor:
        """One pass: [N, T] history -> [N, K * patch_size, Q], K = ceil(horizon / patch_size)
        (at most max_horizon / patch_size)."""
        q, loc, scale = self._forecast(x, observed, real, horizon)
        if not self.renormalizes:
            return q
        if self.training and self._model_space is None:  # first pass: the loss is computed in this space
            self._model_space = (q, loc, scale)
        u = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP)) if self.norm_asinh else q
        return u * scale[:, None, None].to(u.dtype) + loc[:, None, None].to(u.dtype)

    def _forecast(self, x: Tensor, observed: Tensor, real: Tensor,
                  horizon: int | None) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """``forecast_series`` in the model space: quantiles [N, K * patch_size, Q] and the per-row
        (loc, scale) of the re-normalization (None without one)."""
        p = self.cfg.patch_size
        loc = scale = None
        if self.renormalizes:
            loc, scale = series_stats(x, observed & real, self.norm_kind)
            x = self.to_model_space(x, loc, scale)
        tokens, key_mask, hist_pos, coarse = self._history_tokens(x, observed, real)
        N, P = key_mask.shape
        K = min(-(-(horizon or self.cfg.max_horizon) // p), self.max_queries)
        # positions counted from the origin in patches: history ..0, future patches 1..K
        positions = torch.cat([hist_pos, torch.arange(1, K + 1, device=x.device, dtype=hist_pos.dtype)])
        scale_bias = None if coarse is None else coarse[:, None] * self.coarse_scale
        h = self.encoder(tokens, hist_pos, key_mask, scale_bias)
        if self.training and self.dense_head is not None and self._dense is None:  # first pass only
            self._dense = (h, tokens, key_mask)

        queries = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
        z = torch.cat([self.enc_norm(h), queries], 1)
        mask = torch.cat([key_mask, key_mask.new_ones(N, K)], 1)
        for block in self.predictor:
            z = block(z, positions, mask)
        z_hat = self.pred_norm(z[:, P:])

        raw = self.head(z_hat).view(N, K * p, self.n_outputs)
        m = self.median_index
        median = raw[..., m]
        if self.cfg.anchor_mix:
            w = torch.softmax(self.anchor_logits(z_hat).float(), -1).repeat_interleave(p, 1)  # [N, K*p, 3]
            anchors = anchor_candidates(x.float(), observed & real, K * p, p)
            median = median + (w * anchors).sum(-1).to(raw.dtype)
        elif self.cfg.anchor_last:
            median = median + last_observed(x, observed & real)[:, None].to(raw.dtype)
        lower = median[..., None] - F.softplus(raw[..., :m]).flip(-1).cumsum(-1)  # levels m-1 .. 0
        upper = median[..., None] + F.softplus(raw[..., m + 1 :]).cumsum(-1)  # levels m+1 .. Q-1
        return torch.cat([lower.flip(-1), median[..., None], upper], -1), loc, scale

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Median/MAD-normalized values [N, T] -> model space, with per-row ``loc`` / ``scale`` [N]."""
        u = (z - loc[:, None]) / scale[:, None]
        return torch.asinh(u) if self.norm_asinh else u

    # ------------------------------------------------------------------ multi-origin supervision
    def sample_origins(self, real: Tensor) -> Tensor:
        """[N, T] history -> [N, MO_ORIGINS] auxiliary origins (the prefix is the steps < o), with
        >= MO_MIN_HISTORY real steps before o and the first future patch [o, o + p) inside the
        history; -1 when the history is too short."""
        N, T = real.shape
        first = torch.where(real.any(-1), real.to(torch.int8).argmax(-1).long(), torch.full_like(real[:, 0], T, dtype=torch.long))
        lo, hi = first + MO_MIN_HISTORY, T - self.cfg.patch_size
        u = torch.rand(N, MO_ORIGINS, device=real.device)
        o = (lo[:, None] + (u * (hi - lo + 1).clamp_min(0)[:, None]).long()).clamp(max=max(hi, 0))
        return torch.where((lo <= hi)[:, None], o, torch.full_like(o, -1))

    def multi_origin_batch(self, x: Tensor, observed: Tensor, real: Tensor, origins: Tensor) -> tuple[Tensor, ...]:
        """Truncated prefixes and targets of the valid (series, origin) pairs of ``origins`` [N, n]:
        series index [M], prefix values / observed / real [M, C] (the last C <= MO_MAX_CONTEXT steps
        before o, left-padded; no step >= o is ever gathered), targets and their mask [M, S] and
        the S target steps counted from o (the MO_OFFSETS blocks)."""
        p, T = self.cfg.patch_size, x.shape[1]
        row, j = (origins >= 0).nonzero(as_tuple=True)
        o = origins[row, j]
        first = real.to(torch.int8).argmax(-1).long()[row]
        C = max(1, min(MO_MAX_CONTEXT, int((o - first).max()) if len(o) else 1))
        idx = o[:, None] - C + torch.arange(C, device=x.device)
        inside = idx >= first[:, None]
        idx = idx.clamp_min(0)
        xs, obs, rl = (t[row].gather(1, idx) for t in (x, observed, real))
        xs = torch.where(inside, xs, torch.zeros_like(xs))
        steps = torch.cat([torch.arange((d - 1) * p, d * p) for d in MO_OFFSETS]).to(x.device)
        tidx = o[:, None] + steps
        ymask = tidx < T
        tidx = tidx.clamp(max=T - 1)
        ymask = ymask & observed[row].gather(1, tidx) & real[row].gather(1, tidx)
        y = x[row].gather(1, tidx)
        return row, xs, obs & inside, rl & inside, torch.where(ymask, y, torch.zeros_like(y)), ymask, steps

    def multi_origin_loss(self, x: Tensor, observed: Tensor, real: Tensor, origins: Tensor | None = None) -> Tensor:
        """Auxiliary pinball loss of the forecasts from past origins, each in the model space of its
        own prefix: mean over the valid target points of a series (all its origins and offsets),
        then over the series that have at least one."""
        origins = self.sample_origins(real) if origins is None else origins
        row, xs, obs, rl, y, ymask, steps = self.multi_origin_batch(x, observed, real, origins)
        if len(row) == 0:
            return x.new_zeros(())
        q, loc, scale = self._forecast(xs, obs, rl, int(steps[-1]) + 1)
        q = q[:, steps].float()  # [M, S, Q]
        ym = self.to_model_space(y, loc, scale).float() if self.renormalizes else y.float()
        levels = torch.tensor(self.quantile_levels, device=q.device)
        diff = ym[..., None] - q
        pinball = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
        w = ymask.float()
        num = q.new_zeros(x.shape[0]).index_add_(0, row, (pinball * w).sum(-1))
        den = q.new_zeros(x.shape[0]).index_add_(0, row, w.sum(-1))
        has = (den > 0).float()  # no boolean indexing: no host sync
        return (num / den.clamp_min(1.0) * has).sum() / has.sum().clamp_min(1.0)

    def forward(self, *args, **kwargs) -> dict[str, Tensor]:
        self._model_space = None
        self._dense = None
        out = super().forward(*args, **kwargs)
        if self.training and self.cfg.multi_origin_weight > 0:  # after the main pass: _dense is already set
            hist = {k: v for k, v in kwargs.items() if k != "horizon"}
            out["multi_origin_loss"] = self.multi_origin_loss(*self.target_history(*args[:5], **hist))
        if self._dense is not None:
            out["dense_loss"] = self.dense_loss(*self._dense)
            self._dense = None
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

    def dense_loss(self, h: Tensor, tokens: Tensor, key_mask: Tensor) -> Tensor:
        """Auxiliary next-patch MAE (model space): the causal encoder output at history patch i
        predicts the observed values of patch i + 1. Mean over each series' observed values,
        then over series. Caveat: the model-space normalization uses the whole history, so each
        prefix sees two global statistics (loc, scale) of its own future; the forecast is unaffected."""
        p = self.cfg.patch_size
        pred = self.dense_head(h[:, :-1]).float()
        target, obs = tokens[:, 1:, :p].float(), tokens[:, 1:, p:] > 0.5
        w = (obs & key_mask[:, :-1, None] & key_mask[:, 1:, None]).float()
        n = w.sum((1, 2))
        per_series = ((pred - target).abs() * w).sum((1, 2)) / n.clamp_min(1.0)
        has = (n > 0).float()
        return (per_series * has).sum() / has.sum().clamp_min(1.0)
