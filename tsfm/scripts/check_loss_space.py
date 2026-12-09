"""Numerical audit of the cycle-10 ``--loss-space affine`` objective (arm C) on small synthetic batches.

    PYTHONPATH=src python scripts/check_loss_space.py [--batches 4] [--ckpt runs/r09/r09_ctx2_s0_long/last.pt]

Checks, on batches of the ctx2 long training distribution and the checkpoint arms T/C start from:
1. targets: ``target_future`` finite everywhere (masked_pinball multiplies by the mask, NaN * 0 = NaN);
2. formula: sinh(to_model_space(y)) == (y - loc) / scale (the affine target), and
   sinh(quantiles_model) * scale + loc == the decoded ``quantiles`` (the loss sees the forecast);
3. masks: changing y at masked positions leaves both losses unchanged;
4. gradients: both losses backpropagate finite gradients; norms before clipping (clip = 1.0);
5. stability: share of model-space quantiles at the ASINH_CLAMP (gradient 0 there) and of |u| targets
   beyond 1e2 / 1e4 (where sinh-space errors dominate); no value is dropped or clipped by the check;
6. weighting: share of each loss carried by the 1 % of series with the largest per-series loss.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsfm.models.forecaster import ASINH_CLAMP  # noqa: E402
from tsfm.training.loader import make_train_loader, split_batch, to_torch  # noqa: E402
from tsfm.training.losses import masked_pinball  # noqa: E402
from tsfm.training.trainer import load_model  # noqa: E402


def per_series_pinball(q, y, mask, levels):
    lv = torch.as_tensor(levels, dtype=q.dtype)
    d = y.unsqueeze(-1) - q[..., : y.shape[-1], :]
    l = torch.maximum(lv * d, (lv - 1) * d).mean(-1)
    m = mask.to(l.dtype)
    tot = m.sum(-1)
    return ((l * m).sum(-1) / tot.clamp_min(1e-8))[tot > 0]


def spaces(model, out, labels):
    y, mask = labels["target_future"], labels["loss_mask"]
    qm, (B, C, H) = out["quantiles_model"], y.shape
    loc, scale = out["space_loc"].reshape(-1), out["space_scale"].reshape(-1)
    y_model = model.to_model_space(y.reshape(B * C, H), loc, scale).reshape(B, C, H)
    q_aff = torch.sinh(qm.float().clamp(-ASINH_CLAMP, ASINH_CLAMP))
    y_aff = ((y.reshape(B * C, H) - loc[:, None]) / scale[:, None]).reshape(B, C, H)
    return qm.float(), y_model, q_aff, y_aff, mask, loc.reshape(B, C), scale.reshape(B, C)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/r09/r09_ctx2_s0_long/last.pt")
    ap.add_argument("--data-config", default="configs/train_r09_ctx2_long.yaml")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    torch.manual_seed(0)
    model = load_model(ROOT / a.ckpt, "cpu").train()  # train mode: the model exposes its loss space
    levels = model.quantile_levels
    loader = make_train_loader(str(ROOT / a.data_config), a.batch_size, 0, start_batch=0, num_batches=a.batches)
    agg = {k: [] for k in ("ps_model", "ps_aff", "u_abs", "q_at_clamp")}
    ok = True
    for b, batch in enumerate(loader):
        inputs, labels = split_batch(to_torch(batch, "cpu"))
        y = labels["target_future"]
        fin = bool(torch.isfinite(y).all())
        ok &= fin
        model.zero_grad(set_to_none=True)
        out = model(**inputs)
        qm, y_model, q_aff, y_aff, mask, loc, scale = spaces(model, out, labels)
        sel = mask.bool()
        # 2. formula
        e_id = (torch.sinh(y_model) - y_aff)[sel].abs().max().item() / max(1.0, y_aff[sel].abs().max().item())
        dec = q_aff * scale[..., None, None] + loc[..., None, None]
        H = y.shape[-1]
        tgt = out["target_channels"]
        e_dec = ((dec[..., :H, :] - out["quantiles"][..., :H, :].float()).abs()[tgt].max()
                 / out["quantiles"][..., :H, :].float().abs()[tgt].max().clamp_min(1.0)).item()
        # 3. masks: perturb masked targets
        y2 = torch.where(sel, y, y + 1e3 * torch.randn_like(y))
        l_m = masked_pinball(qm, y_model, mask, levels, per_series=True)
        l_a = masked_pinball(q_aff, y_aff, mask, levels, per_series=True)
        B, C, _ = y.shape
        y2m = model.to_model_space(y2.reshape(B * C, H), loc.reshape(-1), scale.reshape(-1)).reshape(B, C, H)
        y2a = ((y2.reshape(B * C, H) - loc.reshape(-1)[:, None]) / scale.reshape(-1)[:, None]).reshape(B, C, H)
        d_mask = max(abs((masked_pinball(qm, y2m, mask, levels, per_series=True) - l_m).item()),
                     abs((masked_pinball(q_aff, y2a, mask, levels, per_series=True) - l_a).item()))
        # 4. gradients (pre-clip norms)
        gn = {}
        for name, l in (("model", l_m), ("affine", l_a)):
            model.zero_grad(set_to_none=True)
            l.backward(retain_graph=True)
            g = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters() if p.grad is not None))
            gn[name] = g.item()
            ok &= bool(torch.isfinite(g))
        # 5./6. stability and weighting
        agg["ps_model"].append(per_series_pinball(qm.detach(), y_model, mask, levels))
        agg["ps_aff"].append(per_series_pinball(q_aff.detach(), y_aff, mask, levels))
        agg["u_abs"].append(y_aff[sel].abs())
        agg["q_at_clamp"].append((qm.detach()[tgt].abs() >= ASINH_CLAMP).float().flatten())
        ok &= e_id < 1e-4 and e_dec < 1e-4 and d_mask == 0.0
        print(f"batch {b}: targets finite {fin} | identity err {e_id:.1e} | decode err {e_dec:.1e} | "
              f"masked-target change {d_mask:.1e} | loss model {l_m.item():.4f} affine {l_a.item():.4f} | "
              f"grad norm model {gn['model']:.3f} affine {gn['affine']:.3f}")
    u = torch.cat(agg["u_abs"])
    print(f"|u| targets: n={u.numel()} median {u.median():.3f} p99 {u.quantile(0.99) if u.numel() < 2**24 else float('nan'):.2f} "
          f"max {u.max():.1f} | > 1e2: {(u > 1e2).float().mean():.2e} | > 1e4: {(u > 1e4).float().mean():.2e}")
    print(f"model-space quantiles at the +-{ASINH_CLAMP} clamp: {torch.cat(agg['q_at_clamp']).mean():.2e}")
    for name in ("ps_model", "ps_aff"):
        v = torch.cat(agg[name]).sort(descending=True).values
        k = max(1, len(v) // 100)
        print(f"{name}: {len(v)} series, top 1 % carry {v[:k].sum() / v.sum():.1%} of the loss, "
              f"top 10 % {v[: max(1, len(v) // 10)].sum() / v.sum():.1%}")
    print("ALL CHECKS OK" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
