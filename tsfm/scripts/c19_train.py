"""Cycle 19: B code checks, paired training of the A / M shifts on synthetic data, synthetic holdout.

  python scripts/c19_train.py --run B0 [--batches 1024] [--holdout 64] [--workers 6]

Writes runs/c19/theta_<run>.npz (A, M; synthetic-only weights) and
reports/research/19_median_readout/train_<run>.json (+ .log via stdout).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent))
import c19_data  # noqa: E402

REP = ROOT / "reports" / "research" / "19_median_readout"


def tensors(model, nb):
    """Collated numpy batch -> z [N,64,D], q [N,64,16,9], y, w [N,64,16] (model space, numpy fp32)."""
    import torch

    import c19_common as cc
    from tsfm.training import split_batch, to_torch

    inputs, labels = split_batch(to_torch(nb, cc.DEVICE))
    x, observed, real, targets = cc.series_inputs(inputs)
    z, q, loc, scale = cc.parts(model, x, observed, real, cc.FULL)
    yt = labels["target_future"][targets].float()
    mask = labels["loss_mask"][targets].float()
    ym = model.to_model_space(yt, loc, scale)
    N, H = ym.shape
    total = mask.sum(-1, keepdim=True)
    w = torch.where(total > 0, mask / total.clamp_min(1e-8), torch.zeros_like(mask))
    yp = torch.zeros(N, cc.FULL, device=ym.device)
    wp = torch.zeros(N, cc.FULL, device=ym.device)
    yp[:, :H], wp[:, :H] = torch.where(mask > 0, ym, torch.zeros_like(ym)), w
    K = z.shape[1]
    return (z.cpu().numpy(), q.reshape(N, K, 16, 9).cpu().numpy(), yp.reshape(N, K, 16).cpu().numpy(),
            wp.reshape(N, K, 16).cpu().numpy(), inputs, labels, (x, observed, real, targets))


def grad_checks(model, nb):
    """Step 2: autograd on B's own construction and loss (masked_pinball, per-series)."""
    import torch

    import c19_common as cc
    from tsfm.training import split_batch, to_torch
    from tsfm.training.losses import masked_pinball

    inputs, labels = split_batch(to_torch(nb, cc.DEVICE))
    x, observed, real, targets = cc.series_inputs(inputs)
    with torch.enable_grad():
        z, q0, loc, scale, raw0, anchor = cc.parts(model, x, observed, real, cc.FULL, keep_raw=True)
        raw = raw0.detach().clone().requires_grad_(True)
        q = cc.build_q(model, raw, anchor)
        assert torch.equal(q.detach(), q0)
        c = torch.zeros(q.shape[:2], device=q.device, requires_grad=True)
        H = labels["target_future"].shape[-1]
        yt = labels["target_future"][targets].float()
        ym = model.to_model_space(yt, loc, scale).detach()
        mask = labels["loss_mask"][targets]
        qq = (q + c[..., None])[:, :H, :]
        loss9 = masked_pinball(qq[:, None], ym[:, None], mask[:, None], model.quantile_levels, per_series=True)
        loss9.backward()
        g_c = c.grad[:, :H].clone()
        g_raw_med = raw.grad[..., model.median_index][:, :H].clone()
    total = mask.float().sum(-1, keepdim=True)
    has = (total > 0).float()
    w = mask.float() / total.clamp_min(1e-8) * has / has.sum()
    above = (q[:, :H, :].detach() > ym[..., None]).float().sum(-1)
    ties = (q[:, :H, :].detach() == ym[..., None]).any(-1) & mask
    expected = (above - 4.5) / 9 * w
    off = mask & ~ties
    with torch.enable_grad():
        c2 = torch.zeros(q.shape[:2], device=q.device, requires_grad=True)
        qm = (q.detach() + c2[..., None])[:, :H, 4:5]
        loss1 = masked_pinball(qm[:, None], ym[:, None], mask[:, None], (0.5,), per_series=True)
        loss1.backward()
    g_med = c2.grad[:, :H]
    exp_med = ((q[:, :H, 4].detach() > ym).float() - 0.5) * w
    res = {
        "loss_is_mean_of_9_pinballs": bool(torch.allclose(
            loss9, sum(masked_pinball(qq[:, None, :, k:k + 1].detach(), ym[:, None], mask[:, None],
                                      (model.quantile_levels[k],), per_series=True) for k in range(9)) / 9,
            rtol=1e-5)),
        "max_abs_common_translation_grad_vs_formula": float((g_c - expected)[off].abs().max()),
        "max_abs_raw_median_grad_vs_common_translation": float((g_raw_med - g_c)[mask].abs().max()),
        "max_abs_median_only_grad_vs_formula": float((g_med - exp_med)[off].abs().max()),
        "mean_abs_grad_9q": float(g_c[mask].abs().mean()), "mean_abs_grad_median": float(g_med[mask].abs().mean()),
        "positions": int(mask.sum()), "ties": int(ties.sum()),
    }
    return res


def holdout_metrics(model, pool_iter, thetas):
    import cycle19 as c19

    sums = {k: {"pinball9": 0.0, "mae": 0.0} for k in thetas}
    nb = 0
    for _, b, _ in pool_iter:
        z, q, y, w, *_ = tensors(model, b)
        yy, ww = c19._labels(y, w, q.shape[:-1])
        for name, th in thetas.items():
            t = th if th is not None else np.zeros((z.shape[-1] + 1, 16))
            p9, _ = c19._objective(z.astype(np.float64), q.astype(np.float64), yy, ww, t, False)
            p1, _ = c19._objective(z.astype(np.float64), q.astype(np.float64), yy, ww, t, True)
            sums[name]["pinball9"] += p9
            sums[name]["mae"] += 2 * p1
        nb += 1
    return {k: {m: v / nb for m, v in d.items()} for k, d in sums.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--batches", type=int, default=1024)
    ap.add_argument("--holdout", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    s = int(a.run[1])
    t0, c0 = time.perf_counter(), time.process_time()
    ctx = mp.get_context("spawn")
    import torch

    import c19_common as cc
    import cycle19 as c19

    torch.set_num_threads(8)
    out_device = cc.DEVICE
    model = cc.load_b(a.run)
    h0 = cc.state_hash(model)
    out = {"device": out_device, "run": a.run, "split": f"train/c19_s{s}", "holdout_split": f"val_id/c19_holdout_s{s}"}

    with ctx.Pool(2, initializer=c19_data.init, initargs=(out["holdout_split"],)) as pool:
        first = pool.apply(c19_data.batch, (0,))[1]
    out["grad_checks"] = grad_checks(model, first)
    # init identity, label invariance, parts() == forecast_series
    z, q, y, w, inputs, labels, (x, obs, real, tg) = tensors(model, first)
    ref = model.forecast_series(x, obs, real, cc.FULL)
    zz, qq, loc, scale = cc.parts(model, x, obs, real, cc.FULL)
    assert torch.equal(ref, cc.inverse_inner(model, qq, loc, scale)), "parts != forecast_series"
    assert np.array_equal(c19.predict(z, q, np.zeros((z.shape[-1] + 1, 16))), q.astype(np.float64))
    pert = dict(first)
    pert["target_future"] = first["target_future"] + 1e3
    z2, q2, *_ = tensors(model, pert)
    assert np.array_equal(z, z2) and np.array_equal(q, q2), "inference depends on future labels"
    out["checks"] = {"parts_equal_forecast_series": True, "init_identity": True, "label_invariance": True}
    print(json.dumps(out, indent=1), flush=True)

    pair = c19.PairedReadout(d=z.shape[-1], steps=a.batches)
    logs, fam = [], {}
    tb = time.perf_counter()
    with ctx.Pool(a.workers, initializer=c19_data.init, initargs=(out["split"],)) as pool:
        for k, nb, fams in pool.imap(c19_data.batch, range(a.batches)):
            for f in fams:
                fam[f] = fam.get(f, 0) + 1
            z, q, y, w, *_ = tensors(model, nb)
            logs.append(pair.step(z, q, y, w, source="synthetic"))
            if k < 3 or k % 64 == 0:
                el = time.perf_counter() - tb
                print(f"batch {k} {logs[-1]} {el:.0f}s eta {el / (k + 1) * (a.batches - k - 1) / 60:.1f} min "
                      f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB", flush=True)
    theta = pair.final()
    assert cc.state_hash(model) == h0, "B parameters changed"
    out["B_unchanged"] = True
    out["episodes"] = a.batches * c19_data.BATCH
    out["families"] = fam
    out["train_logs_first_last"] = [logs[0], logs[-1]]
    out["train_seconds"] = time.perf_counter() - tb
    (ROOT / "runs" / "c19").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "runs" / "c19" / f"theta_{a.run}.npz", A=theta["A"], M=theta["M"])
    with ctx.Pool(a.workers, initializer=c19_data.init, initargs=(out["holdout_split"],)) as pool:
        out["holdout"] = holdout_metrics(model, pool.imap(c19_data.batch, range(a.holdout)),
                                         {"B": None, "A": theta["A"], "M": theta["M"]})
    out["holdout_batches"] = a.holdout
    out["theta_norms"] = {k: float(np.linalg.norm(v)) for k, v in theta.items()}
    out["wall_s"], out["cpu_s_main"] = time.perf_counter() - t0, time.process_time() - c0
    out["peak_rss_mib_main"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    REP.mkdir(parents=True, exist_ok=True)
    (REP / f"train_{a.run}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("holdout", "theta_norms", "wall_s")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
