"""Hybrid NorMuon + AdamW optimizer for pinball-loss Time Series Foundation Models.

Implements the Toto 2.0 (arXiv:2605.20119, Sec. 2.3) optimizer recipe:
- **NorMuon** (Li et al., 2025) on all internal 2D Transformer matrices:
  Nesterov momentum -> Polar Express / quintic Newton-Schulz orthogonalization ->
  per-neuron (row-wise) second-moment EMA normalization (restores adaptive step sizing
  under piecewise-constant sign-valued pinball gradients) -> AdamW-matched RMS scaling ->
  Cautious Weight Decay (Chen et al., 2025: decay only weights whose sign aligns with update).
- **AdamW** (``betas=(0.91, 0.972)``, ``wd=0`` on biases/norms/embeddings/heads per u-muP++)
  on all remaining parameters.

Subclasses ``torch.optim.Optimizer`` so standard schedulers (``LambdaLR``), gradient clipping,
and ``state_dict`` / ``load_state_dict`` checkpoint resumption work out of the box.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


@torch.no_grad()
def polar_express_orthogonalize(grad: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Quintic Newton-Schulz / Polar Express matrix orthogonalization (Jordan 2024 / Amsel 2026)."""
    if grad.ndim != 2:
        raise ValueError(f"orthogonalization expects 2D tensor, got shape {tuple(grad.shape)}")
    return polar_express_orthogonalize_batch(grad.unsqueeze(0), steps=steps, eps=eps).squeeze(0)


@torch.no_grad()
def polar_express_orthogonalize_batch(grads: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Batched quintic Newton-Schulz / Polar Express over ``[K, M, N]`` (20x fewer CUDA launches)."""
    if grads.ndim != 3:
        raise ValueError(f"batched orthogonalization expects 3D tensor [K, M, N], got {tuple(grads.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = grads.device.type == "cuda" and torch.cuda.is_bf16_supported()
    x = grads.to(torch.bfloat16) if use_bf16 else grads.float()
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    norms = x.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1)
    x = x / (norms + eps)
    for _ in range(steps):
        A = torch.bmm(x, x.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        x = a * x + torch.bmm(B, x)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(grads.dtype)


class HybridNorMuonAdamW(torch.optim.Optimizer):
    """Single optimizer combining batched NorMuon (2D hidden matrices) and foreach AdamW (other params)."""

    def __init__(
        self,
        param_groups: list[dict],
        lr: float = 1e-3,
        muon_momentum: float = 0.95,
        muon_beta2: float = 0.999,
        muon_ns_steps: int = 5,
        muon_rms_scale: float = 0.2,
        adam_betas: tuple[float, float] = (0.91, 0.972),
        eps: float = 1e-8,
        cautious_wd: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=0.0,
            kind="adamw",
            muon_momentum=muon_momentum,
            muon_beta2=muon_beta2,
            muon_ns_steps=muon_ns_steps,
            muon_rms_scale=muon_rms_scale,
            adam_betas=adam_betas,
            eps=eps,
            cautious_wd=cautious_wd,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            eps = float(group["eps"])

            if kind == "normuon":
                mu = float(group["muon_momentum"])
                beta2 = float(group["muon_beta2"])
                ns_steps = int(group["muon_ns_steps"])
                rms_scale = float(group["muon_rms_scale"])
                cautious = bool(group["cautious_wd"])

                # Group identical-shape 2D matrices for single-kernel batched Polar Express!
                buckets: dict[tuple, list[Tensor]] = {}
                for p in group["params"]:
                    if p.grad is None or p.grad.ndim != 2:
                        continue
                    buckets.setdefault((p.shape, p.device, p.dtype), []).append(p)

                for (_, _, p_dtype), plist in buckets.items():
                    ms: list[Tensor] = []
                    v_rows: list[Tensor] = []
                    steps_b: list[int] = []
                    for p in plist:
                        st = self.state[p]
                        if len(st) == 0:
                            st["step"] = 0
                            st["buf"] = torch.zeros_like(p, dtype=torch.float32)
                            st["v_row"] = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)
                        st["step"] += 1
                        g32 = p.grad.detach().float()
                        buf = st["buf"]
                        buf.mul_(mu).add_(g32)
                        ms.append(g32.add(buf, alpha=mu))
                        v_rows.append(st["v_row"])
                        steps_b.append(st["step"])

                    m_stack = torch.stack(ms, dim=0)  # [K, M, N]
                    orth_stack = polar_express_orthogonalize_batch(m_stack, steps=ns_steps).float()
                    row_sq = (orth_stack * orth_stack).mean(dim=-1, keepdim=True)  # [K, M, 1]
                    v_stack = torch.stack(v_rows, dim=0)
                    v_stack.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
                    bc2 = torch.tensor(
                        [1.0 - beta2 ** s for s in steps_b], device=v_stack.device, dtype=torch.float32
                    ).view(-1, 1, 1)
                    denom = (v_stack / bc2).sqrt().add_(eps)
                    upd_stack = (orth_stack / denom) * rms_scale  # [K, M, N]

                    for i, p in enumerate(plist):
                        v_rows[i].copy_(v_stack[i])
                        upd = upd_stack[i]
                        if wd > 0.0:
                            if cautious:
                                mask = (p.data.float() * upd > 0.0).to(p_dtype)
                                p.data.add_(p.data * mask, alpha=-lr * wd)
                            else:
                                p.data.mul_(1.0 - lr * wd)
                        p.data.add_(upd.to(p_dtype), alpha=-lr)
            else:
                beta1, beta2 = group["adam_betas"]
                # Fused foreach AdamW grouped by (device, dtype) -> ~10x fewer CUDA launches!
                a_buckets: dict[tuple, tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], int]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    key = (p.device, p.dtype, st["step"])
                    if key not in a_buckets:
                        a_buckets[key] = ([], [], [], [], st["step"])
                    ps, gs, ms_l, vs_l, _ = a_buckets[key]
                    ps.append(p.data)
                    gs.append(g)
                    ms_l.append(st["exp_avg"])
                    vs_l.append(st["exp_avg_sq"])

                for (_, p_dtype, step_i), (ps, gs, ms_l, vs_l, _) in a_buckets.items():
                    torch._foreach_mul_(ms_l, beta1)
                    torch._foreach_add_(ms_l, gs, alpha=1.0 - beta1)
                    torch._foreach_mul_(vs_l, beta2)
                    torch._foreach_addcmul_(vs_l, gs, gs, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_i
                    bc2 = 1.0 - beta2 ** step_i
                    step_size = lr / bc1
                    denom = torch._foreach_div(vs_l, bc2)
                    torch._foreach_sqrt_(denom)
                    torch._foreach_add_(denom, eps)
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    if p_dtype == torch.float32:
                        torch._foreach_addcdiv_(ps, ms_l, denom, value=-step_size)
                    else:
                        upd = torch._foreach_div(ms_l, denom)
                        for p_t, u_t in zip(ps, upd):
                            p_t.add_(u_t.to(p_dtype), alpha=-step_size)

        return loss


_MUON_INTERNAL_PREFIXES = ("blocks.", "layers.", "encoder.blocks.", "predictor.", "adapter.blocks.")
_NO_DECAY_SUBSTRINGS = ("embed", "head", "norm", "bias", "query", "role_embed", "scale_embed", "cal_proj", "per_dim_scale", "v_res")


def make_normuon_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    muon_lr_mult: float = 1.5,
    muon_momentum: float = 0.95,
    muon_beta2: float = 0.999,
    new_param_lr_mult: float = 1.0,
) -> HybridNorMuonAdamW:
    """Build Toto 2.0-style HybridNorMuonAdamW partitioning internal 2D matrices vs embeddings/heads/norms."""
    muon_params, adam_decay, adam_no_decay, new_decay, new_no_decay = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = new_param_lr_mult != 1.0 and (".group_attn." in name or name.startswith("adapter."))
        is_internal_mat = (
            p.ndim == 2
            and any(name.startswith(pref) or f".{pref}" in name for pref in _MUON_INTERNAL_PREFIXES)
            and not any(tok in name for tok in ("norm", "embed", "head"))
        )
        if is_internal_mat and not is_new:
            muon_params.append(p)
        elif is_new:
            (new_decay if p.ndim >= 2 else new_no_decay).append(p)
        else:
            no_wd = p.ndim < 2 or any(tok in name for tok in _NO_DECAY_SUBSTRINGS)
            (adam_no_decay if no_wd else adam_decay).append(p)

    groups: list[dict] = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "kind": "normuon",
                "lr": lr * muon_lr_mult,
                "weight_decay": weight_decay,
            }
        )
    if adam_decay:
        groups.append({"params": adam_decay, "kind": "adamw", "lr": lr, "weight_decay": weight_decay})
    if adam_no_decay:
        groups.append({"params": adam_no_decay, "kind": "adamw", "lr": lr, "weight_decay": 0.0})
    if new_decay:
        groups.append(
            {"params": new_decay, "kind": "adamw", "lr": lr * new_param_lr_mult, "weight_decay": weight_decay}
        )
    if new_no_decay:
        groups.append({"params": new_no_decay, "kind": "adamw", "lr": lr * new_param_lr_mult, "weight_decay": 0.0})

    return HybridNorMuonAdamW(
        groups,
        lr=lr,
        muon_momentum=muon_momentum,
        muon_beta2=muon_beta2,
    )
