"""Model JEPA (E0 / E1): context encoder + latent predictor + anchored quantile head.

    TARGET channels, history only            [N, L]
    -> patches of 16 (values ++ mask)        [N, P, 32]
    -> residual MLP embedding + encoder      n_layers x Block, bidirectional   -> h [N, P, d]
    -> predictor over [RMSNorm(h) ; K future queries]   n_pred_layers x Block  -> z_hat [N, K, d]
    -> per-patch head: 16 steps x Q quantiles, direct up to max_horizon (no rollout)

Quantile head: the median is the last observed history value plus a learned
offset (explicit level anchoring: a random walk only needs offset 0), the other
levels are the median -/+ cumulative softplus widths, so quantiles never cross.

JEPA (``use_jepa``, E1): a target encoder, an EMA copy of the embedding +
encoder (no gradient), reads the whole series, history ++ true future (both in
the history-normalized space). Its outputs at the future patch positions,
layer-normalized, are the targets of ``jepa_proj(z_hat)`` (smooth L1). Only
``jepa_loss`` sees the labels: ``forward`` keeps the no-leak rule. The target
encoder is excluded from ``num_parameters`` and is not used at inference.
E0 is the same model without the target encoder (forecast loss only).

Normalization (``normalization``, roadmap phase 1): the batch arrives median/MAD
normalized (``collate_episodes``); the model may re-normalize each series from its
visible history before the encoder, ``u = T((z - m) / s)``, and maps its quantiles
back with the inverse. An affine re-normalization of an affine one is exactly that
normalization of the raw series, so no data-side change is needed.

- ``median_mad``: identity (m = 0, s = 1), the original model;
- ``mean_std``: m, s = mean / std of the observed history (N2);
- ``last_diff``: m = last observed value, s = mean |first difference| (N4);
- ``*_asinh``: T = asinh after the affine step (N1 = ``median_mad_asinh``, N3 = ``mean_std_asinh``).

When it is not the identity, ``forward`` also returns the first-pass quantiles in
the model space (``quantiles_model``) with ``space_loc`` / ``space_scale``, and the
trainer computes the pinball loss there (``to_model_space`` maps the labels). T is
monotone, so a quantile in u is the image of the same quantile in z.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .patch_v0 import V1_QUANTILES, Block, ResidualMLP, SeriesForecaster, check_quantiles, forecast_origin


@dataclass
class JepaConfig:
    arch: str = "jepa"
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
    quantiles: tuple[float, ...] = V1_QUANTILES
    anchor_last: bool = True  # median = last observed value + offset
    use_jepa: bool = True  # E1; False = E0 (same forecaster, no target encoder)
    normalization: str = "median_mad"  # see module docstring
    gated_attn: bool = False  # sigmoid gate on every attention output (roadmap §11.3)
    causal_encoder: bool = False  # history patches attend to themselves and earlier ones only (§9.1)
    dense_weight: float = 0.0  # > 0: auxiliary next-patch MAE from every encoder position (§9.1, needs causal)
    anchor_mix: bool = False  # median = learned mix of last / recent mean / damped trend + offset (§11.4)


NORMALIZATIONS = ("median_mad", "median_mad_asinh", "mean_std", "mean_std_asinh", "last_diff", "last_diff_asinh")
ASINH_CLAMP = 20.0  # sinh(20) ~ 2.4e8 normalized units: no overflow in fp32


def patch_tokens(x: Tensor, observed: Tensor, real: Tensor, p: int) -> tuple[Tensor, Tensor]:
    """[N, T] (T multiple of p) -> tokens [N, T/p, 2p] (values ++ mask), key mask [N, T/p]."""
    N, T = x.shape
    obs = observed & real
    x = torch.where(obs, x, torch.zeros_like(x))
    tokens = torch.cat([x.view(N, T // p, p), obs.view(N, T // p, p).to(x.dtype)], dim=-1)
    return tokens, real.view(N, T // p, p).any(-1)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: JepaConfig) -> None:
        super().__init__()
        self.embed = ResidualMLP(2 * cfg.patch_size, cfg.embed_hidden, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, cfg.causal_encoder) for _ in range(cfg.n_layers))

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
        if not q:
            raise ValueError("the JEPA forecaster is a quantile model")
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
        self.dense_head = nn.Linear(cfg.d_model, cfg.patch_size) if cfg.dense_weight > 0 else None
        self._dense: tuple[Tensor, Tensor, Tensor] | None = None
        if cfg.anchor_mix:  # per future patch weights over N_ANCHORS; starts close to the last value
            self.anchor_logits = nn.Linear(cfg.d_model, N_ANCHORS)
            nn.init.zeros_(self.anchor_logits.weight)
            with torch.no_grad():
                self.anchor_logits.bias.copy_(torch.tensor([4.0, 0.0, 0.0]))
        if cfg.use_jepa:
            self.jepa_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self._pred_latents: Tensor | None = None

    def num_parameters(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("target_encoder."))

    # ------------------------------------------------------------------ forecast
    def _history_tokens(self, x: Tensor, observed: Tensor, real: Tensor) -> tuple[Tensor, Tensor]:
        pad = (-x.shape[1]) % self.cfg.patch_size
        if pad:  # left-pad so the last patch ends exactly at the origin
            x, observed, real = (F.pad(t, (pad, 0)) for t in (x, observed, real))
        return patch_tokens(x, observed, real, self.cfg.patch_size)

    def forecast_series(self, x: Tensor, observed: Tensor, real: Tensor, horizon: int | None = None) -> Tensor:
        """One pass: [N, T] history -> [N, K * patch_size, Q], K = ceil(horizon / patch_size)
        (at most max_horizon / patch_size). In training mode the predicted latents
        [N, K, d] are kept for ``jepa_loss``."""
        p = self.cfg.patch_size
        loc = scale = None
        if self.renormalizes:
            loc, scale = series_stats(x, observed & real, self.norm_kind)
            x = self.to_model_space(x, loc, scale)
        tokens, key_mask = self._history_tokens(x, observed, real)
        N, P = key_mask.shape
        K = min(-(-(horizon or self.cfg.max_horizon) // p), self.max_queries)
        # positions counted from the origin: history -(P-1)..0, future patches 1..K
        positions = torch.arange(P + K, device=x.device) - (P - 1)
        h = self.encoder(tokens, positions[:P], key_mask)
        if self.training and self.dense_head is not None and self._dense is None:  # first pass only
            self._dense = (h, tokens, key_mask)

        queries = (self.query + self.query_pos[:K]).to(h.dtype).expand(N, K, -1)
        z = torch.cat([self.enc_norm(h), queries], 1)
        mask = torch.cat([key_mask, key_mask.new_ones(N, K)], 1)
        for block in self.predictor:
            z = block(z, positions, mask)
        z_hat = self.pred_norm(z[:, P:])
        if self.training and self._pred_latents is None:  # first pass only (rollout passes are not supervised)
            self._pred_latents = z_hat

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
        q = torch.cat([lower.flip(-1), median[..., None], upper], -1)
        if not self.renormalizes:
            return q
        if self.training and self._model_space is None:  # first pass: the loss is computed in this space
            self._model_space = (q, loc, scale)
        u = torch.sinh(q.clamp(-ASINH_CLAMP, ASINH_CLAMP)) if self.norm_asinh else q
        return u * scale[:, None, None].to(u.dtype) + loc[:, None, None].to(u.dtype)

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        """Median/MAD-normalized values [N, T] -> model space, with per-row ``loc`` / ``scale`` [N]."""
        u = (z - loc[:, None]) / scale[:, None]
        return torch.asinh(u) if self.norm_asinh else u

    def forward(self, *args, **kwargs) -> dict[str, Tensor]:
        self._pred_latents = None
        self._model_space = None
        self._dense = None
        out = super().forward(*args, **kwargs)
        if self._pred_latents is not None:
            out["pred_latents"] = self._pred_latents  # [N_target_series, K, d] (first pass)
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

    # ------------------------------------------------------------------ JEPA
    def jepa_loss(self, out: dict[str, Tensor], inputs: dict[str, Tensor], labels: dict[str, Tensor]
                  ) -> tuple[Tensor, dict[str, Tensor]]:
        """Smooth L1 between ``jepa_proj(z_hat)`` and the layer-normalized target
        encoder outputs at the future patches, mean over each series' real future
        patches, then over series. Returns (loss, stats)."""
        if not self.cfg.use_jepa:
            raise RuntimeError("model built without a target encoder (use_jepa=False)")
        z_hat = out["pred_latents"]
        p, (N, K, d) = self.cfg.patch_size, z_hat.shape
        origin = forecast_origin(inputs["padding_mask"], inputs["lengths"])
        targets = inputs["channel_roles"] == Role.TARGET
        x = inputs["input_values"][..., :origin][targets]
        observed = inputs["input_mask"][..., :origin][targets]
        real = inputs["padding_mask"][..., :origin][targets]
        hist_tokens, hist_mask = self._history_tokens(x, observed, real)
        P = hist_mask.shape[1]

        y, y_obs = labels["target_future"][targets], labels["loss_mask"][targets]
        H = y.shape[1]
        horizon = inputs["lengths"][:, 1][:, None].expand_as(targets)[targets]
        y_real = torch.arange(H, device=y.device)[None, :] < horizon[:, None]
        pad = (-H) % p
        if pad:
            y, y_obs, y_real = (F.pad(t, (0, pad)) for t in (y, y_obs, y_real))
        fut_tokens, fut_mask = patch_tokens(y, y_obs, y_real, p)
        fut_tokens, fut_mask = fut_tokens[:, :K], fut_mask[:, :K]
        valid = fut_mask & y_obs.view(N, -1, p)[:, :K].any(-1)

        with torch.no_grad():
            positions = torch.arange(P + K, device=y.device) - (P - 1)
            h_t = self.target_encoder(torch.cat([hist_tokens, fut_tokens], 1), positions,
                                      torch.cat([hist_mask, fut_mask], 1))
            z_t = F.layer_norm(h_t[:, P:].float(), (d,))
        err = F.smooth_l1_loss(self.jepa_proj(z_hat.float()), z_t, reduction="none").mean(-1)  # [N, K]
        w = valid.to(err.dtype)
        per_series = (err * w).sum(-1) / w.sum(-1).clamp_min(1.0)
        has = valid.any(-1).to(err.dtype)
        loss = (per_series * has).sum() / has.sum().clamp_min(1.0)
        with torch.no_grad():  # collapse watch: mean over dims of the batch std of the (normalized) targets
            n = w.sum().clamp_min(2.0)
            mean = (z_t * w[..., None]).sum((0, 1)) / n
            var = (((z_t - mean) ** 2) * w[..., None]).sum((0, 1)) / (n - 1)
            std = var.sqrt().mean()
        return loss, {"jepa_target_std": std}

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        if not self.cfg.use_jepa:
            return
        for t, s in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1.0 - momentum)
