"""Cycle 18, step 2: score B, C16, C18 on clean dev from the frozen inputs of c18_dev.py, plus the two
hindsight margins (evaluation only; no dev-target coefficient is stored or reused).

Repo reduction: per config MASE = mean over valid and scalable steps of |y - f| / se (se = Seasonal-Naive
in-sample error of the window, constant over its steps), rel. = geometric mean of MASE / snaive_MASE.
Bounds: targets NaN where missing or non-scalable; per-window sums weighted 1/se, divided by the
config's count. Col 0 of both bounds must give C16. Per window: patch <= window <= min(C16, C18).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
import cycle17 as c17  # noqa: E402
import cycle18 as c18  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task, score, seasonal_error  # noqa: E402

REP = ROOT / "reports" / "research" / "18_past_weight"
BUCKETS = ((0, 16), (16, 96), (96, 384), (384, 10**9))
BNAMES = ("0-15", "16-95", "96-383", "384+")


def geo(v):
    return math.exp(np.mean(np.log(v)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run = a.run
    t0, c0 = time.perf_counter(), time.process_time()
    ref = {r["dataset"]: r for r in csv.DictReader(open(ROOT / "reports/research/16_diagnostic/gift"
                                                        / f"c16_{run}_devclean.csv"))}
    probe = {r["config"]: r for r in csv.DictReader(open(ROOT / "reports/research/16_diagnostic/probe"
                                                          / f"probe_{run}.csv")) if r["variant"] == "seasonal"}
    rows = []
    cls = {k: {"windows": 0, "delta_sum": 0.0} for k in ("up", "down", "equal")}
    lead = {k: {"C18_minus_C16": 0.0, "C16_minus_B": 0.0} for k in BNAMES}
    alphas = []
    worst = {"col0_window": 0.0, "col0_patch": 0.0, "patch_gt_window": 0.0, "window_gt_c16": 0.0,
             "window_gt_c18": 0.0, "B_vs_csv": 0.0, "C16_vs_probe": 0.0}
    for cfg in all_configs():
        name = cfg.config_name
        if name not in ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        key = name.replace("/", "__")
        task = load_task(a.root, cfg, "dev_clean")
        pz = np.load(ROOT / "runs" / "c16" / "preds" / run / f"{key}.npz")
        cz = np.load(ROOT / "runs" / "c18" / "dev" / run / f"{key}.npz")
        if list(pz["ids"]) != task.item_ids or list(cz["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: ids differ")
        q = pz["quantiles"].astype(np.float64)
        S, alpha, active = cz["template"], cz["alpha"], cz["active"]
        q16 = c18.forecast(q, S, 0.25 * active)
        q18 = c18.forecast(q, S, alpha)
        sb, s16, s18 = (score(task, f[..., 4], f) for f in (q, q16, q18))
        worst["B_vs_csv"] = max(worst["B_vs_csv"], abs(sb["MASE"] / float(ref[name]["MASE"]) - 1))
        worst["C16_vs_probe"] = max(worst["C16_vs_probe"], abs(s16["MASE"] / float(probe[name]["MASE"]) - 1))
        # repo weights: 1/se per window over its valid steps, / count of the config
        y = task.labels.astype(np.float64)
        se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
        scal = np.isfinite(se) & (se > 0)
        yt = np.where(scal[:, None] & np.isfinite(y), y, np.nan)
        cnt = int(np.isfinite(yt).sum())
        w = np.where(scal, 1.0 / np.where(scal, se, 1.0), 0.0) / cnt
        m = q[..., 4]
        win = c18.offline_sae_bound(m, S, yt, active)
        pat = c17.offline_sae_bound(m, np.where(active[:, None], S, np.nan), yt)
        e16 = np.where(np.isfinite(yt), np.abs(yt - q16[..., 4]), 0.0)
        e18 = np.where(np.isfinite(yt), np.abs(yt - q18[..., 4]), 0.0)
        eb = np.where(np.isfinite(yt), np.abs(yt - m), 0.0)
        sae16, sae18 = e16.sum(1), e18.sum(1)
        tol = 1e-9 * np.maximum(1.0, sae16)
        for k, v in (("col0_window", np.abs(win[:, 0] - sae16)), ("col0_patch", np.abs(pat[:, 0] - sae16)),
                     ("patch_gt_window", pat[:, 1] - win[:, 1]), ("window_gt_c16", win[:, 1] - sae16),
                     ("window_gt_c18", win[:, 1] - sae18)):
            worst[k] = max(worst[k], float((v / np.maximum(1.0, sae16)).max()))
            if (v > tol).any():
                raise AssertionError(f"{name}: bound check {k} fails")
        mase16 = float((sae16 * w).sum())
        if abs(mase16 / s16["MASE"] - 1) > 1e-9:
            raise AssertionError(f"{name}: repo reduction {mase16} != score {s16['MASE']}")
        d = (sae18 - sae16) * w
        for lab, sel in (("up", alpha > 0.25), ("down", active & (alpha < 0.25)), ("equal", active & (alpha == 0.25))):
            cls[lab]["windows"] += int(sel.sum())
            cls[lab]["delta_sum"] += float(d[sel].sum())
        for (lo, hi), bn in zip(BUCKETS, BNAMES):
            lead[bn]["C18_minus_C16"] += float(((e18 - e16)[:, lo:hi] * w[:, None]).sum())
            lead[bn]["C16_minus_B"] += float(((e16 - eb)[:, lo:hi] * w[:, None]).sum())
        alphas.append(alpha[active])
        rows.append({"config": name, "dataset": name.split("/")[0], "freq": name.rsplit("/", 2)[1], "term": cfg.term,
                     "n": len(q), "share_active": float(active.mean()),
                     "snaive_MASE": float(ref[name]["snaive_MASE"]), "snaive_WQL": float(ref[name]["snaive_WQL"]),
                     "MASE_B": sb["MASE"], "WQL_B": sb["WQL"], "MASE_C16": s16["MASE"], "WQL_C16": s16["WQL"],
                     "MASE_C18": s18["MASE"], "WQL_C18": s18["WQL"],
                     "MASE_bound_window": float((win[:, 1] * w).sum()), "MASE_bound_patch": float((pat[:, 1] * w).sum())})
        r = rows[-1]
        print(f"{name:<40} B {r['MASE_B']:.5f} C16 {r['MASE_C16']:.5f} C18 {r['MASE_C18']:.5f} "
              f"win {r['MASE_bound_window']:.5f} patch {r['MASE_bound_patch']:.5f}", flush=True)

    def rel(col, metric="MASE", sel=lambda r: True):
        return geo([r[col] / r[f"snaive_{metric}"] for r in rows if sel(r)])

    not10 = lambda r: r["freq"] != "10S"  # noqa: E731
    g = {r["config"]: math.log(r["MASE_C16"] / r["MASE_C18"]) for r in rows}
    per_ds = defaultdict(float)
    for r in rows:
        per_ds[r["dataset"]] += math.log(r["MASE_C18"] / r["MASE_C16"]) / len(rows)  # share of the log geo mean
    al = np.concatenate(alphas)
    s = {"run": run, "configs": len(rows), "instances": sum(r["n"] for r in rows)}
    for v in ("B", "C16", "C18", "bound_window", "bound_patch"):
        s[f"rel_MASE_{v}"] = rel(f"MASE_{v}")
        s[f"rel_MASE_{v}_wo10S"] = rel(f"MASE_{v}", sel=not10)
    for v in ("B", "C16", "C18"):
        s[f"rel_WQL_{v}"] = rel(f"WQL_{v}", "WQL")
    s["threshold"] = s["rel_MASE_C16"] - 0.003
    s["gate"] = {"mase": s["rel_MASE_C18"] <= s["threshold"], "wql": s["rel_WQL_C18"] <= s["rel_WQL_C16"],
                 "gain_wo10S": s["rel_MASE_C18_wo10S"] < s["rel_MASE_C16_wo10S"]}
    s["pass"] = all(s["gate"].values())
    s["configs_better_vs_C16"] = sum(v > 0 for v in g.values())
    s["configs_worse_vs_C16"] = sum(v < 0 for v in g.values())
    s["configs_equal_C16"] = sum(v == 0 for v in g.values())
    s["window_classes"] = cls
    s["lead_buckets_summed_MASE_contrib"] = lead
    s["alpha_active"] = {"n": int(len(al)), "share_eq_025": float((al == 0.25).mean()),
                         "share_gt": float((al > 0.25).mean()), "share_lt": float((al < 0.25).mean()),
                         "quantiles_05_25_50_75_95": np.quantile(al, [.05, .25, .5, .75, .95]).tolist()}
    s["dataset_log_share_C18_vs_C16_worst"] = sorted(per_ds.items(), key=lambda t: -t[1])[:8]
    s["dataset_log_share_C18_vs_C16_best"] = sorted(per_ds.items(), key=lambda t: t[1])[:5]
    s["checks_max_rel"] = worst
    s["wall_s"], s["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    s["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    REP.mkdir(parents=True, exist_ok=True)
    with open(REP / f"eval_{run}{a.tag}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (REP / f"eval_{run}{a.tag}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
