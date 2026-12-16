"""Cycle 17 evaluation on clean dev (labels used for scoring only; nothing here feeds training).

--mode bound: per config, offline_sae_bound(median, S, target) with the repo's reduction: target set to
  NaN where the label is missing or the window's Seasonal-Naive scale is not usable (score() drops those
  windows), per-window weight 1/se (identical over the observed steps of a window), MASE = sum / count of
  valid scalable steps; rel. MASE = geometric mean of MASE / snaive_MASE (reference CSV). Column 0 must
  give C16 = score() of the C16 forecast. No optimal weight is stored, only aggregated losses.
  Gate: bound rel. MASE <= C16 rel. MASE - 0.003.
--mode c17: predict(q, S, z, weights_<run>) -> score(); B, C16, C17 tables, gate (MASE <= C16 - 0.003,
  WQL <= C16, MASE gain without 10S > 0), configs won / lost, split by configs where C16 already
  regressed vs B, and quantiles of the learned weight on active patches per horizon bucket.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
import cycle17  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task, score, seasonal_error  # noqa: E402

REP = ROOT / "reports" / "research" / "17_seasonal_weight"
BUCKETS = ((0, 16), (16, 96), (96, 384), (384, 10**9))


def geo(v):
    return math.exp(np.mean(np.log(v)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--mode", choices=("bound", "c17"), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    run = a.run
    t0, c0 = time.perf_counter(), time.process_time()
    ref = {r["dataset"]: r for r in csv.DictReader(open(ROOT / "reports/research/16_diagnostic/gift"
                                                        / f"c16_{run}_devclean.csv"))}
    weights = None
    if a.mode == "c17":
        w = np.load(ROOT / "runs" / "c17" / f"weights_{run}.npz")
        weights = [w[f"arr_{i}"] for i in range(4)]
    rows, alphas = [], {b: [] for b in BUCKETS}
    worst = worst_b = 0.0
    for cfg in all_configs():
        name = cfg.config_name
        if name not in ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        key = name.replace("/", "__")
        task = load_task(a.root, cfg, "dev_clean")
        pz = np.load(ROOT / "runs" / "c16" / "preds" / run / f"{key}.npz")
        cz = np.load(ROOT / "runs" / "c17" / "dev" / run / f"{key}.npz")
        if list(pz["ids"]) != task.item_ids or list(cz["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: ids differ")
        q = pz["quantiles"].astype(np.float64)
        S = cz["template"]
        z = cycle17.features(q, S, cz["gains"], cz["lag"], cz["span"])
        c16 = cycle17.predict(q, S, z)
        s_b = score(task, q[..., 4], q)
        s_16 = score(task, c16[..., 4], c16)
        r = {"config": name, "freq": name.rsplit("/", 2)[1], "term": cfg.term, "n": len(q), "H": q.shape[1],
             "snaive_MASE": float(ref[name]["snaive_MASE"]), "snaive_WQL": float(ref[name]["snaive_WQL"]),
             "MASE_B": s_b["MASE"], "WQL_B": s_b["WQL"], "MASE_C16": s_16["MASE"], "WQL_C16": s_16["WQL"],
             "share_active": float((cz["lag"] > 0).mean())}
        dref = abs(s_b["MASE"] - float(ref[name]["MASE"])) / s_b["MASE"]
        worst_b = max(worst_b, dref)
        if dref > 1e-4:  # GPU preds vs CPU reference CSV: ~1e-6 expected
            raise AssertionError(f"{name}: B rescored != reference CSV ({dref:.1e})")
        if a.mode == "bound":
            y = task.labels.astype(np.float64)
            se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
            scalable = np.isfinite(se) & (se > 0)
            yt = np.where(scalable[:, None] & np.isfinite(y), y, np.nan)  # NaN = ignored observation
            count = int(np.isfinite(yt).sum())
            sae = cycle17.offline_sae_bound(q[..., 4], S, yt)  # [n, 2]: C16, ideal patch weight
            w = np.where(scalable, 1.0 / np.where(scalable, se, 1.0), 0.0)  # equal weight inside a window
            m16, mb = (float((sae[:, k] * w).sum() / count) for k in (0, 1))
            dev = abs(m16 - s_16["MASE"]) / s_16["MASE"]
            worst = max(worst, dev)
            if dev > 1e-9:
                raise AssertionError(f"{name}: bound column 0 {m16} != C16 {s_16['MASE']}")
            r.update(MASE_bound=mb, MASE_C16_from_bound=m16)
        else:
            a17 = cycle17._forward(z, weights)[1]  # [n, patches]
            c17 = cycle17.predict(q, S, z, weights)
            s_17 = score(task, c17[..., 4], c17)
            r.update(MASE_C17=s_17["MASE"], WQL_C17=s_17["WQL"])
            act = cycle17._patch(np.isfinite(S).astype(float)).any(axis=2)
            start = np.arange(act.shape[1]) * cycle17.P
            for lo, hi in BUCKETS:
                sel = act & ((start >= lo) & (start < hi))[None, :]
                if sel.any():
                    alphas[(lo, hi)].append(a17[sel])
        rows.append(r)
        print(f"{name:<40} B {r['MASE_B']:.5f} C16 {r['MASE_C16']:.5f} "
              + (f"bound {r['MASE_bound']:.5f}" if a.mode == "bound" else f"C17 {r['MASE_C17']:.5f}"), flush=True)

    def rel(col, metric="MASE", sel=lambda r: True):
        rs = [r for r in rows if sel(r)]
        return geo([r[col] / r[f"snaive_{metric}"] for r in rs])

    not10 = lambda r: r["freq"] != "10S"  # noqa: E731
    summ = {"run": run, "mode": a.mode, "configs": len(rows),
            "rel_MASE_B": rel("MASE_B"), "rel_WQL_B": rel("WQL_B", "WQL"),
            "rel_MASE_C16": rel("MASE_C16"), "rel_WQL_C16": rel("WQL_C16", "WQL"),
            "rel_MASE_B_wo10S": rel("MASE_B", sel=not10), "rel_MASE_C16_wo10S": rel("MASE_C16", sel=not10),
            "threshold": rel("MASE_C16") - 0.003, "max_rel_B_vs_cpu_csv": worst_b}
    if a.mode == "bound":
        summ.update(rel_MASE_bound=rel("MASE_bound"), rel_MASE_bound_wo10S=rel("MASE_bound", sel=not10),
                    max_rel_dev_col0_vs_C16=worst)
        summ["margin_ok"] = summ["rel_MASE_bound"] <= summ["threshold"]
    else:
        summ.update(rel_MASE_C17=rel("MASE_C17"), rel_WQL_C17=rel("WQL_C17", "WQL"),
                    rel_MASE_C17_wo10S=rel("MASE_C17", sel=not10))
        g = {r["config"]: math.log(r["MASE_C16"] / r["MASE_C17"]) for r in rows}
        summ["configs_better_vs_C16"] = sum(v > 0 for v in g.values())
        summ["configs_worse_vs_C16"] = sum(v < 0 for v in g.values())
        groups = {}
        for lab, sel in (("C16_regressed_vs_B", lambda r: r["MASE_C16"] > r["MASE_B"]),
                         ("C16_improved_vs_B", lambda r: r["MASE_C16"] < r["MASE_B"]),
                         ("C16_equal_B", lambda r: r["MASE_C16"] == r["MASE_B"])):
            rs = [r for r in rows if sel(r)]
            if rs:
                groups[lab] = {"configs": len(rs), "geo_B": geo([r["MASE_B"] / r["snaive_MASE"] for r in rs]),
                               "geo_C16": geo([r["MASE_C16"] / r["snaive_MASE"] for r in rs]),
                               "geo_C17": geo([r["MASE_C17"] / r["snaive_MASE"] for r in rs]),
                               "C17_better_vs_C16": sum(g[r["config"]] > 0 for r in rs),
                               "C17_worse_vs_C16": sum(g[r["config"]] < 0 for r in rs)}
        summ["groups"] = groups
        summ["alpha_quantiles_active_patches"] = {
            f"{lo}-{hi if hi < 10**9 else 'end'}": (dict(zip(("n", "q05", "q25", "q50", "q75", "q95"),
                                                             [int(sum(len(v) for v in vs))] + np.quantile(
                                                                 np.concatenate(vs), [.05, .25, .5, .75, .95]).tolist()))
                                                   if vs else None)
            for (lo, hi), vs in alphas.items()}
        summ["gate"] = {"mase": summ["rel_MASE_C17"] <= summ["threshold"],
                        "wql": summ["rel_WQL_C17"] <= summ["rel_WQL_C16"],
                        "gain_wo10S": summ["rel_MASE_C17_wo10S"] < summ["rel_MASE_C16_wo10S"]}
        summ["pass"] = all(summ["gate"].values())
    summ["wall_s"], summ["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    REP.mkdir(parents=True, exist_ok=True)
    tag = f"{a.mode}_{run}" + ("_part" if a.datasets else "")
    with open(REP / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (REP / f"{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
