"""Cycle 15, step 3: does the auxiliary fusion learn to use auxiliary information? Short CPU
training of the fusion on top of frozen B0, synthetic data only, then evaluation on disjoint sets.

    python scripts/c15_synth.py --steps 600 --batch 32 --max-minutes 25 [--out runs/c15/synth_s0]

Data: the existing multivariate generator (``tsfm.data.multivariate.MultivariateGenerator``, univariate
sources = B's generator mix, ``configs/train_c10_cal25.yaml``), context 512, horizon 32, one TARGET,
1-3 PAST_ONLY covariates:
- ``info``: every covariate is a parent of the target through the lag operator (R2,
  target = base + a z_{t - tau}, tau in 1..32, strong effect): steps h <= tau of the future are
  driven by covariate values the target's history does not contain;
- ``indep``: null tasks, every covariate is a decoy independent of the target (R8);
- ``shuffled``: ``info`` targets with the covariates of another ``info`` episode (misaligned);
- ``none``: ``info`` targets without covariates (must be B exactly).
Train split ``train/c15_aux`` (2/3 info, 1/3 indep), validation split ``val_id/c15_aux``: disjoint
random streams (``tsfm.data.rng``). Loss: B's (pinball in the model space, mean per series).

Reports, on each validation set, the pinball loss and the median MAE (collate-normalized scale)
of B and of B + fusion, overall and on the steps h <= tau / h > tau (info and shuffled), plus:
- receives: at initialization the forecast equals B exactly and the gradient reaching the zero
  output projection is non-zero (the auxiliary signal is wired in);
- learns: after training, info improves on B, mainly on h <= tau, while shuffled / indep do not;
- no future: random future values (target and covariates) leave the forecast bit-identical.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.data import Episode, SyntheticEpisodeSource, collate_episodes, load_config  # noqa: E402
from tsfm.data.dataset import MULTIVARIATE  # noqa: E402
from tsfm.models.aux_fusion import AuxConfig, AuxForecaster  # noqa: E402
from tsfm.training import split_batch, to_torch  # noqa: E402
from tsfm.training.losses import masked_pinball  # noqa: E402
from tsfm.training.trainer import load_model  # noqa: E402

L, H = 512, 32
MV = dict(enabled=True, min_channels=2, max_channels=4, max_targets=1, known_future_probability=0.0,
          decoy_fraction_range=[0.0, 0.0], minimum_decoy_fraction_of_tasks=0.0, past_only_ops={"lag": 1.0},
          strength={"strong": 1.0}, max_lag=32, target_parent_probability=0.0)


def source(split: str, null: bool) -> SyntheticEpisodeSource:
    cfg = copy.deepcopy(load_config(ROOT / "configs/train_c10_cal25.yaml"))
    cfg["sequence"] = {**cfg["sequence"], "context_lengths": {L: 1.0}, "horizons": {H: 1.0},
                       "bucket_contexts_per_batch": False, "max_horizon_ratio": None}
    cfg["multivariate"] = {**MV, "minimum_decoy_fraction_of_tasks": 1.0 if null else 0.0}
    cfg["augmentations"] = {"probability_any": 0.0}  # no time reversal etc.: the lag relation stays causal
    return SyntheticEpisodeSource(cfg, split=split)


def tau_of(ep: Episode) -> int:
    edges = ep.meta.get("graph", {}).get("edges", []) if isinstance(ep.meta.get("graph"), dict) else []
    lags = [e.get("lag", 0) for e in edges]
    return int(max(lags)) if lags else 0


def strip(ep: Episode) -> Episode:
    t = ep.target_channels
    return Episode(values=ep.values[t], observed_mask=ep.observed_mask[t], loss_mask=ep.loss_mask[t], roles=ep.roles[t],
                   context_length=ep.context_length, prediction_length=ep.prediction_length, origin=ep.origin, meta=ep.meta)


def swap_cov(ep: Episode, other: Episode) -> Episode:
    t, o = ep.target_channels, np.flatnonzero(other.roles != 0)
    v = np.concatenate([ep.values[t], other.values[o]], 0)
    m = np.concatenate([ep.observed_mask[t], other.observed_mask[o]], 0)
    lm = np.concatenate([ep.loss_mask[t], np.zeros((len(o), ep.prediction_length), bool)], 0)
    r = np.concatenate([ep.roles[t], other.roles[o]])
    return Episode(values=v, observed_mask=m, loss_mask=lm, roles=r, context_length=ep.context_length,
                   prediction_length=ep.prediction_length, origin=ep.origin, meta=ep.meta)


def get_meta(src: SyntheticEpisodeSource, i: int) -> Episode:
    ep = src.episode(i, family=MULTIVARIATE)
    rec_meta = ep.meta
    if "graph" not in rec_meta:  # the record metadata are kept by the sampler under "record"
        rec_meta = {**rec_meta, **(rec_meta.get("record") or {})}
        ep.meta = rec_meta
    return ep


def loss_of(model, out, labels) -> torch.Tensor:
    y, mask = labels["target_future"], labels["loss_mask"]
    q, (B, C, Hh) = out["quantiles_model"], y.shape
    loc, scale = out["space_loc"].reshape(-1), out["space_scale"].reshape(-1)
    y = model.to_model_space(y.reshape(B * C, Hh), loc, scale).reshape(B, C, Hh)
    return masked_pinball(q.float(), y, mask, model.quantile_levels, per_series=True)


@torch.no_grad()
def evaluate(model, eps: list[Episode], taus: np.ndarray, use_aux: bool, bs: int = 64) -> dict[str, np.ndarray]:
    """Per episode and step: pinball (collate-normalized scale, mean over levels) and |median error|."""
    model.eval()
    pin, ae = [], []
    lv = torch.tensor(model.quantile_levels)
    for s in range(0, len(eps), bs):
        inputs, labels = split_batch(to_torch(collate_episodes(eps[s:s + bs], pad_to_multiple=32)))
        out = model(**inputs, horizon=1024, use_aux=use_aux)
        ti = (inputs["channel_roles"] == 0).to(torch.int8).argmax(1)  # the (single) TARGET channel
        rows = torch.arange(len(ti))
        tgt = labels["target_future"][rows, ti]
        q = out["quantiles"][rows, ti, :H]
        d = tgt[..., None] - q
        pin.append(torch.maximum(lv * d, (lv - 1) * d).mean(-1).numpy())
        ae.append((tgt - q[..., 4]).abs().numpy())
    return {"pinball": np.concatenate(pin), "ae": np.concatenate(ae), "tau": taus}


def summarize(b: dict, f: dict) -> dict:
    h = np.arange(1, H + 1)[None, :]
    inf = h <= b["tau"][:, None]
    out = {}
    for k in ("pinball", "ae"):
        out[f"{k}_B"] = float(b[k].mean())
        out[f"{k}_F"] = float(f[k].mean())
        out[f"{k}_ratio"] = float(f[k].mean() / b[k].mean())
        if b["tau"].max() > 0:
            out[f"{k}_ratio_h_le_tau"] = float(f[k][inf].mean() / b[k][inf].mean())
            out[f"{k}_ratio_h_gt_tau"] = float(f[k][~inf].mean() / b[k][~inf].mean()) if (~inf).any() else None
    # per-episode paired ratio of pinball, with a bootstrap interval
    r = np.log(f["pinball"].mean(1) / b["pinball"].mean(1))
    rng = np.random.default_rng(0)
    bt = r[rng.integers(0, len(r), (2000, len(r)))].mean(1)
    out["pinball_paired_gmean"] = float(np.exp(r.mean()))
    out["pinball_paired_ci"] = [float(np.exp(np.percentile(bt, 2.5))), float(np.exp(np.percentile(bt, 97.5)))]
    out["share_better"] = float((r < 0).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/c11/c11_B_s0/last.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-val", type=int, default=384)
    ap.add_argument("--max-minutes", type=float, default=25.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/c15/synth_s0")
    ap.add_argument("--report", default="reports/research/15_covariates/synthetic.json")
    ap.add_argument("--info-only", action="store_true", help="diagnostic: train on info episodes only")
    ap.add_argument("--eval-only", action="store_true", help="load <out>/fusion.pt, skip training")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    base = load_model(ROOT / a.base, "cpu")
    model = AuxForecaster(base, AuxConfig(aux_length=L))  # synthetic context = 512: the whole history
    print(model.num_parameters(), flush=True)
    tr_info, tr_ind = source("train/c15_aux", False), source("train/c15_aux", True)
    va_info, va_ind = source("val_id/c15_aux", False), source("val_id/c15_aux", True)

    t0 = time.time()
    # ---------------- validation sets (fixed before training)
    info = [get_meta(va_info, i) for i in range(a.n_val)]
    ind = [get_meta(va_ind, 100_000 + i) for i in range(a.n_val)]
    taus = np.array([tau_of(e) for e in info])
    sets = {"info": info, "indep": ind, "shuffled": [swap_cov(e, info[(i + 1) % len(info)]) for i, e in enumerate(info)],
            "none": [strip(e) for e in info]}
    set_tau = {"info": taus, "indep": np.zeros(len(ind), int), "shuffled": taus, "none": taus}
    print(f"validation sets built in {time.time() - t0:.0f}s; tau median {np.median(taus):.0f}, "
          f"channels {np.mean([e.n_channels for e in info]):.2f}", flush=True)

    # ---------------- receives (initialization)
    ev_b = {k: evaluate(model, v, set_tau[k], use_aux=False) for k, v in sets.items()}
    ev_0 = {k: evaluate(model, v[:64], set_tau[k][:64], use_aux=True) for k, v in sets.items()}
    init_equal = all(np.array_equal(ev_0[k]["pinball"], ev_b[k]["pinball"][:64]) for k in sets)
    model.train()
    inputs, labels = split_batch(to_torch(collate_episodes(info[:32], pad_to_multiple=32)))
    loss_of(model, model(**inputs, horizon=1024), labels).backward()
    g_out = float(model.fusion.out.weight.grad.abs().sum())
    g_other = float(sum(p.grad.abs().sum() for n, p in model.fusion.named_parameters() if p.grad is not None and "out" not in n))
    model.zero_grad(set_to_none=True)
    print(f"init: forecasts == B on every set: {init_equal}; |grad| on W_o {g_out:.3e}, other fusion params {g_other:.3e}",
          flush=True)

    # ---------------- training (fusion only)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    log, step, t_train = [float("nan")], 0, time.time()
    if a.eval_only:
        ck = torch.load(out / "fusion.pt", weights_only=False)
        model.fusion.load_state_dict(ck["fusion"])
        step, a.steps = ck["steps"], 0
    sid = 0
    while step < a.steps and (time.time() - t_train) / 60 < a.max_minutes:
        eps = []
        for _ in range(a.batch):
            src = tr_ind if (sid % 3 == 2 and not a.info_only) else tr_info
            eps.append(get_meta(src, sid))
            sid += 1
        model.train()
        inputs, labels = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=32)))
        loss = loss_of(model, model(**inputs, horizon=1024), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        step += 1
        log.append(float(loss))
        if step % 25 == 0:
            print(f"step {step} loss {np.mean(log[-25:]):.4f} ({time.time() - t_train:.0f}s, "
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB)", flush=True)
    train_s = time.time() - t_train
    if not a.eval_only:
        torch.save({"fusion": model.fusion.state_dict(), "aux_config": model.config_dict(), "base": a.base, "steps": step},
                   out / "fusion.pt")

    # ---------------- learns (validation)
    ev_f = {k: evaluate(model, v, set_tau[k], use_aux=True) for k, v in sets.items()}
    res = {k: summarize(ev_b[k], ev_f[k]) for k in sets}
    none_exact = bool(np.array_equal(ev_f["none"]["pinball"], ev_b["none"]["pinball"]))
    # ---------------- no future: random future values of target and covariates
    model.eval()
    with torch.no_grad():
        inputs, _ = split_batch(to_torch(collate_episodes(info[:16], pad_to_multiple=32)))
        ref = model(**inputs, horizon=1024)["quantiles"]
        origin = int(inputs["lengths"][0, 0]) + int(inputs["padding_mask"][0, 0].to(torch.int8).argmax())
        v, m = inputs["input_values"].clone(), inputs["input_mask"].clone()
        v[..., origin:] = torch.randn_like(v[..., origin:]) * 100
        m[..., origin:] = True
        alt = model(**{**inputs, "input_values": v, "input_mask": m}, horizon=1024)["quantiles"]
        no_future = bool(torch.equal(ref, alt))
        v2 = inputs["input_values"].clone()
        v2[:, 1:, origin - 32:origin] = torch.randn_like(v2[:, 1:, origin - 32:origin]) * 3
        reach = float((model(**{**inputs, "input_values": v2}, horizon=1024)["quantiles"] - ref).abs().mean())
    report = {"steps": step, "batch": a.batch, "episodes_seen": step * a.batch, "train_seconds": train_s,
              "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
              "params": model.num_parameters(), "init_forecast_equals_B": init_equal,
              "init_grad_out": g_out, "init_grad_other": g_other, "none_equals_B_after_training": none_exact,
              "future_values_change_nothing": no_future, "aux_history_perturbation_effect": reach,
              "loss_first_50": float(np.mean(log[:50])), "loss_last_50": float(np.mean(log[-50:])),
              "tau_median": float(np.median(taus)), "sets": res}
    rp = ROOT / a.report
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
