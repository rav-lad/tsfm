"""Cycle 15: auxiliary-history fusion on top of a frozen forecaster (B).

One shared module lets the target's encoder representation read the history of auxiliary channels of
the same record (other target channels, past covariates). Everything of B is reused and frozen:

    target history  -> B encoder (frozen) ------------------------> h [N, P, d] --+--> B predictor + head
    aux histories   -> B encoder (frozen, same weights, per channel) -> h_a          |      (frozen)
                       (last ``aux_length`` points of each channel)                 |
    h <- h + delta,  delta = u + FFN(RMSNorm(u)),  u = W_o CrossAttn(RMSNorm(h), RMSNorm(h_a))

- Cross-attention from every target history patch to every auxiliary patch token of the same target
  (all channels, all ``aux_length / patch`` patches), RoPE on patch positions counted from the common
  origin, so leads and lags are representable. Weights are shared across channels and there is no
  channel embedding: the module is invariant to the order of the auxiliary channels.
- ``W_o`` starts at zero: delta = 0 at initialization (B exactly).
- Without auxiliary input (no channel, or no observed auxiliary patch) a target's delta is not
  computed; a batch with no auxiliary input runs B's own forward: B is reproduced exactly whatever the
  trained weights.
- Quantiles: B's head is unchanged (anchored median, cumulative softplus widths): still ordered.

Inputs and causality. The batch is the collated batch of ``collate_episodes`` (roles, masks). For each
TARGET channel, the auxiliary channels are the other real channels of the same episode (TARGET,
PAST_ONLY, KNOWN_FUTURE), read **only before the forecast origin** (``input_values[..., :origin]``),
the same cut as the target. Normalization: per channel median/MAD on its visible history (collate),
then B's per-row re-normalization (mean/std + asinh) on the observed values of the auxiliary window.
Masks: a patch token of a channel counts only if it holds at least one observed point; padding and
missing values never enter. Global resource limit (no per-dataset setting): at most ``max_aux``
channels per target, the ones whose first differences correlate most (absolute value) with the
target's over the auxiliary window (history only); each over the last ``aux_length`` points.

Symmetric averaging with auxiliary channels: the whole episode is negated, (x, A) -> (-x, -A), so a
relation y = f(a) of odd f is preserved; see ``tsfm.benchmarks.aux_eval``.

Cost per target: B's cost + max(1, n_aux) * encoder(aux_length) + cross-attention
P * n_aux * aux_length / patch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tsfm.data import Role

from .forecaster import Forecaster, series_stats
from .layers import SwiGLU, forecast_origin, rope


@dataclass
class AuxConfig:
    max_aux: int = 8  # auxiliary channels per target (global limit)
    aux_length: int = 1024  # auxiliary history read per channel (points, multiple of the patch)
    n_heads: int = 3
    ffn_hidden: int = 512


class AuxFusion(nn.Module):
    def __init__(self, d: int, cfg: AuxConfig, rope_base: float) -> None:
        super().__init__()
        self.n_heads, self.rope_base = cfg.n_heads, rope_base
        self.norm_q, self.norm_kv, self.norm_f = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ffn = SwiGLU(d, cfg.ffn_hidden)

    def forward(self, h: Tensor, pos: Tensor, h_a: Tensor, pos_a: Tensor, mask_a: Tensor) -> Tensor:
        """h [N, P, d], pos [P]; h_a [N, M, d], pos_a [M], mask_a [N, M] (every row has a True)."""
        N, P, D = h.shape
        M, H = h_a.shape[1], self.n_heads
        q = self.q(self.norm_q(h)).view(N, P, H, D // H).transpose(1, 2)
        k, v = self.kv(self.norm_kv(h_a)).view(N, M, 2, H, D // H).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos, self.rope_base), rope(k, pos_a, self.rope_base)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_a[:, None, None, :])
        u = self.out(o.transpose(1, 2).reshape(N, P, D))
        return u + self.ffn(self.norm_f(u))


def _diff_corr(x: Tensor, ox: Tensor, a: Tensor, oa: Tensor) -> Tensor:
    """|corr| of first differences of x [T] with each row of a [A, T], on jointly observed steps."""
    dx, da = x[1:] - x[:-1], a[:, 1:] - a[:, :-1]
    w = (ox[1:] & ox[:-1])[None] & oa[:, 1:] & oa[:, :-1]
    w = w.to(x.dtype)
    n = w.sum(-1).clamp_min(1.0)
    mx, ma = (dx[None] * w).sum(-1) / n, (da * w).sum(-1) / n
    cx, ca = (dx[None] - mx[:, None]) * w, (da - ma[:, None]) * w
    den = (cx.pow(2).sum(-1) * ca.pow(2).sum(-1)).sqrt()
    return torch.where(den > 0, (cx * ca).sum(-1).abs() / den.clamp_min(1e-12), torch.zeros_like(den))


class AuxForecaster(nn.Module):
    def __init__(self, base: Forecaster, cfg: AuxConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or AuxConfig()
        if cfg.aux_length % base.cfg.patch_size:
            raise ValueError("aux_length must be a multiple of the patch size")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.fusion = AuxFusion(base.cfg.d_model, cfg, base.cfg.rope_base)
        self.quantile_levels = base.quantile_levels

    # proxies used by the predictor / trainer
    @property
    def model_cfg(self):
        return self.base.cfg

    def to_model_space(self, z: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        return self.base.to_model_space(z, loc, scale)

    def num_parameters(self) -> dict[str, int]:
        f = sum(p.numel() for p in self.fusion.parameters())
        b = sum(p.numel() for p in self.base.parameters())
        return {"base_frozen": b, "fusion_trainable": f, "total": b + f}

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def train(self, mode: bool = True):  # the base stays frozen but records its model-space output
        super().train(mode)
        return self

    # ------------------------------------------------------------------ aux selection
    def gather_aux(self, input_values: Tensor, input_mask: Tensor, padding_mask: Tensor, channel_roles: Tensor,
                   origin: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Per TARGET row (row-major order of ``channel_roles == TARGET``): auxiliary windows
        [N, A, La], observed [N, A, La], real [N, A, La], channel present [N, A]. History only."""
        La, A = self.cfg.aux_length, self.cfg.max_aux
        lo = max(0, origin - La)
        vals = input_values[..., lo:origin]
        obs = (input_mask & padding_mask)[..., lo:origin]
        real = padding_mask[..., lo:origin]
        if vals.shape[-1] < La:  # history shorter than La: left-pad (not real)
            pad = La - vals.shape[-1]
            vals, obs, real = F.pad(vals, (pad, 0)), F.pad(obs, (pad, 0)), F.pad(real, (pad, 0))
        targets = (channel_roles == Role.TARGET).nonzero().tolist()
        N = len(targets)
        av = vals.new_zeros(N, A, La)
        ao = torch.zeros(N, A, La, dtype=torch.bool, device=vals.device)
        ar = torch.zeros_like(ao)
        present = torch.zeros(N, A, dtype=torch.bool, device=vals.device)
        for n, (b, c) in enumerate(targets):
            cand = [k for k in range(channel_roles.shape[1]) if k != c and int(channel_roles[b, k]) >= 0
                    and bool(obs[b, k].any())]
            if not cand:
                continue
            if len(cand) > A:
                score = _diff_corr(vals[b, c].float(), obs[b, c], vals[b, cand].float(), obs[b, cand])
                order = torch.argsort(-score, stable=True)[:A].tolist()
                cand = [cand[i] for i in sorted(order)]
            k = len(cand)
            av[n, :k], ao[n, :k], ar[n, :k] = vals[b, cand], obs[b, cand], real[b, cand]
            present[n, :k] = True
        return av, ao, ar, present

    # ------------------------------------------------------------------ forward
    def encode_aux(self, av: Tensor, ao: Tensor, ar: Tensor) -> tuple[Tensor, Tensor]:
        """[R, La] auxiliary rows -> frozen-encoder tokens [R, Pa, d] and token mask [R, Pa]
        (a patch counts if it holds an observed point)."""
        b, p = self.base, self.base.cfg.patch_size
        x = av
        if b.renormalizes:  # B's per-row re-normalization, on the observed points of the window
            loc, scale = series_stats(x, ao, b.norm_kind)
            x = b.to_model_space(x, loc, scale)
        tokens, key_mask = b._history_tokens(x, ao, ar)  # the encoder sees what B's encoder sees
        Pa = tokens.shape[1]
        tmask = ao.view(ao.shape[0], Pa, p).any(-1)
        pos = torch.arange(Pa, device=x.device) - (Pa - 1)
        return b.encoder(tokens, pos, key_mask), tmask

    def forward(self, input_values: Tensor, input_mask: Tensor, padding_mask: Tensor, channel_roles: Tensor,
                lengths: Tensor, horizon: int | None = None, use_aux: bool = True, **unused: Tensor) -> dict[str, Tensor]:
        origin = forecast_origin(padding_mask, lengths)
        kw = dict(input_values=input_values, input_mask=input_mask, padding_mask=padding_mask,
                  channel_roles=channel_roles, lengths=lengths, horizon=horizon, **unused)
        if not use_aux:
            return self.base(**kw)
        av, ao, ar, present = self.gather_aux(input_values, input_mask, padding_mask, channel_roles, origin)
        has = present.any(-1)
        if not bool(has.any()):
            return self.base(**kw)
        if (horizon or input_values.shape[-1] - origin) > self.base.cfg.max_horizon:
            raise NotImplementedError("auxiliary fusion covers one pass (horizon <= max_horizon)")
        rows = has.nonzero()[:, 0]
        N_a, A, La = av[rows].shape
        sel = present[rows].reshape(-1)
        h_flat, m_flat = self.encode_aux(av[rows].reshape(-1, La)[sel], ao[rows].reshape(-1, La)[sel],
                                         ar[rows].reshape(-1, La)[sel])
        Pa, d = h_flat.shape[1], h_flat.shape[2]
        h_a = h_flat.new_zeros(N_a * A, Pa, d)
        m_a = torch.zeros(N_a * A, Pa, dtype=torch.bool, device=h_flat.device)
        h_a[sel], m_a[sel] = h_flat, m_flat
        h_a, m_a = h_a.view(N_a, A * Pa, d), m_a.view(N_a, A * Pa)
        pos_a = (torch.arange(Pa, device=h_a.device) - (Pa - 1)).repeat(A)
        ok = m_a.any(-1)  # rows whose channels hold an observed patch
        rows, h_a, m_a = rows[ok], h_a[ok], m_a[ok]
        if not len(rows):
            return self.base(**kw)

        def hook(h: Tensor, pos: Tensor, key_mask: Tensor) -> Tensor:
            delta = self.fusion(h[rows], pos, h_a.to(h.dtype), pos_a, m_a)
            out = h.clone()
            out[rows] = h[rows] + delta
            return out

        return self.base(**kw, hook=hook)
