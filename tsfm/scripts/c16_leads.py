"""Cycle 16, steps 2-3: per-config comparison and error location inside the forecasts (CPU, no model call).

Reads saved clean-dev forecasts (runs/c16/preds/<run>/<config>.npz, written by
eval_gift.py --split dev_clean --save-preds) and the clean-dev tasks. For every config it checks that the
saved instance ids equal the task's and that the rescored MASE equals the evaluator's CSV, then computes:

- per-lead additive MASE contributions (they sum to the config's raw MASE; checked to 1e-9),
- lead_parts / compare_leads of probe_tsfm_b.py (B0, B1 against T0, T1),
- the error ratio across output-patch boundaries vs inside patches,
- amplitude ratio and phase lag on periodic configs, signed bias per lead bucket.

Outputs in reports/research/16_diagnostic/: leads_config.csv, leads_patch.csv, leads_season.csv,
leads_bias.csv, leads_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
from probe_tsfm_b import compare_leads, lead_parts  # noqa: E402
from tsfm.benchmarks.gift_eval import (all_configs, load_task, naive, score,  # noqa: E402
                                       seasonal_error, seasonal_naive)

OUT = ROOT / "reports" / "research" / "16_diagnostic"
BUCKETS = ((0, 16), (16, 96), (96, 384), (384, None))
PATCH = 16


def per_step(task, point: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Additive per-lead MASE contributions on the cells `score` keeps.
    Returns (contrib [pl], MASE, mean scaled error per lead [pl], signed scaled error per lead [pl])."""
    y = task.labels.astype(np.float64)
    f = point.astype(np.float64)
    se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
    scalable = np.isfinite(se) & (se > 0)
    keep = np.isfinite(y) & scalable[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ase = np.abs(y - f) / se[:, None]
        sgn = (y - f) / se[:, None]
    ase = np.where(keep, ase, 0.0)
    sgn = np.where(keep, sgn, 0.0)
    n_keep = keep.sum()
    contrib = ase.sum(axis=0) / n_keep
    per_lead_n = keep.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_lead = np.where(per_lead_n > 0, ase.sum(axis=0) / per_lead_n, np.nan)
        bias_lead = np.where(per_lead_n > 0, sgn.sum(axis=0) / per_lead_n, np.nan)
    return contrib, float(ase[keep].mean()), mean_lead, bias_lead


def patch_ratios(mean_lead: np.ndarray) -> tuple[float, float, int]:
    """Mean log(e[16k] / e[16k-1]) (first step of patch k vs last of patch k-1) and the same for two
    adjacent steps inside a patch, log(e[16k+8] / e[16k+7]), over k >= 1 where both exist."""
    pl = len(mean_lead)
    across, inside = [], []
    for k in range(1, pl // PATCH + 1):
        a, b = PATCH * k, PATCH * k - 1
        c, d = PATCH * k + 8, PATCH * k + 7
        if c < pl and all(np.isfinite(mean_lead[[a, b, c, d]])) and min(mean_lead[[a, b, c, d]]) > 0:
            across.append(math.log(mean_lead[a] / mean_lead[b]))
            inside.append(math.log(mean_lead[c] / mean_lead[d]))
    if not across:
        return math.nan, math.nan, 0
    return float(np.mean(across)), float(np.mean(inside)), len(across)


def season_shape(task, point: np.ndarray) -> tuple[float, int]:
    """Amplitude ratio sqrt(sum f_dev^2 / sum y_dev^2), deviations from each window's own mean, and the
    lag in [-m/2, m/2] maximizing the summed cross-correlation of f_dev with y_dev (positive = forecast late)."""
    m = task.seasonality
    y = task.labels.astype(np.float64)
    f = point.astype(np.float64)
    ok = np.isfinite(y).all(axis=1)
    y, f = y[ok], f[ok]
    if not len(y):
        return math.nan, 0
    yd = y - y.mean(axis=1, keepdims=True)
    fd = f - f.mean(axis=1, keepdims=True)
    amp = math.sqrt((fd ** 2).sum() / max((yd ** 2).sum(), 1e-300))
    best, best_lag = -np.inf, 0
    for lag in range(-(m // 2), m // 2 + 1):
        if lag >= 0:
            c = (fd[:, lag:] * yd[:, : yd.shape[1] - lag]).sum()
        else:
            c = (fd[:, :lag] * yd[:, -lag:]).sum()
        if c > best:
            best, best_lag = c, lag
    return amp, best_lag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--preds", default=str(ROOT / "runs" / "c16" / "preds"))
    ap.add_argument("--csv-dir", default=str(OUT / "gift"))
    ap.add_argument("--runs", nargs=4, default=["B0", "B1", "T0", "T1"])
    a = ap.parse_args()
    runs = a.runs
    csvs = {r: {row["dataset"]: row for row in csv.DictReader(open(Path(a.csv_dir) / f"c16_{r}_devclean.csv"))}
            for r in runs}
    cfg_rows, patch_rows, season_rows, bias_rows = [], [], [], []
    parts = {r: [] for r in runs}
    naive_mase, names = [], []
    worst_rel = 0.0
    for cfg in all_configs():
        name = cfg.config_name
        if name not in csvs[runs[0]]:
            continue
        task = load_task(a.root, cfg, "dev_clean")
        sn = score(task, seasonal_naive(task.contexts, task.prediction_length, task.seasonality))["MASE"]
        nv = score(task, naive(task.contexts, task.prediction_length, task.seasonality))["MASE"]
        ctx = np.array([min(len(c), 4096) for c in task.contexts])
        row = {"config": name, "freq": name.rsplit("/", 2)[1], "term": cfg.term, "domain": cfg.domain,
               "n_instances": len(task.contexts), "prediction_length": task.prediction_length,
               "context_median": float(np.median(ctx)), "context_min": int(ctx.min()), "snaive_MASE": sn,
               "naive_MASE": nv}
        for r in runs:
            z = np.load(Path(a.preds) / r / (name.replace("/", "__") + ".npz"))
            if list(z["ids"]) != task.item_ids:
                raise AssertionError(f"{r} {name}: instance ids differ from the task")
            contrib, mase, mean_lead, bias_lead = per_step(task, z["point"])
            ref = float(csvs[r][name]["MASE"])
            rel = abs(mase - ref) / ref
            worst_rel = max(worst_rel, rel)
            if rel > 1e-6:
                raise AssertionError(f"{r} {name}: rescored MASE {mase} != csv {ref}")
            if abs(contrib.sum() - mase) > 1e-9 * mase:
                raise AssertionError(f"{r} {name}: lead contributions do not sum to MASE")
            p = lead_parts(contrib)
            parts[r].append(p)
            row[f"MASE_{r}"] = mase
            row[f"relMASE_{r}"] = mase / sn
            for j, v in enumerate(p):
                row[f"part{j}_{r}"] = v
            across, inside, k = patch_ratios(mean_lead)
            e1 = mean_lead[0]
            rest = mean_lead[1:PATCH]
            patch_rows.append({"config": name, "run": r, "freq": row["freq"], "term": cfg.term,
                               "boundaries": k, "log_across": across, "log_inside": inside,
                               "log_lead1_over_leads2to16": math.log(e1 / np.nanmean(rest))
                               if len(rest) and np.nanmean(rest) > 0 and e1 > 0 else math.nan})
            for (lo, hi), lab in zip(BUCKETS, ("1-16", "17-96", "97-384", "385+")):
                seg = bias_lead[lo:hi]
                if len(seg):
                    bias_rows.append({"config": name, "run": r, "bucket": lab,
                                      "signed_scaled_error": float(np.nanmean(seg))})
            if task.seasonality > 1 and task.prediction_length >= task.seasonality and sn < nv:
                amp, lag = season_shape(task, z["point"])
                season_rows.append({"config": name, "run": r, "seasonality": task.seasonality,
                                    "amplitude_ratio": amp, "phase_lag": lag})
        g = np.mean([math.log(row[f"MASE_{runs[s]}"] / row[f"MASE_{runs[2 + s]}"]) for s in (0, 1)])
        row["g_B_vs_T"] = g
        cfg_rows.append(row)
        naive_mase.append(sn)
        names.append(name)
        print(f"{name:<40} g={g:+.4f}", flush=True)

    N = len(cfg_rows)
    for r in cfg_rows:
        r["contribution"] = r["g_B_vs_T"] / N
    rep = compare_leads(np.array(parts[runs[0]]), np.array(parts[runs[1]]),
                        np.stack([np.array(parts[runs[2]]), np.array(parts[runs[3]])]), np.array(naive_mase))
    total = sum(r["g_B_vs_T"] for r in cfg_rows) / N
    assert abs(rep["by_lead"].sum() - math.log(rep["B"] / rep["reference"])) < 1e-12
    by_seed = rep["by_seed_config_lead"].mean(axis=1)
    order = sorted(cfg_rows, key=lambda r: -r["g_B_vs_T"])
    datasets = sorted({r["config"].rsplit("/", 2)[0] for r in cfg_rows})
    loo = {}
    for ds in datasets:
        kept = [r for r in cfg_rows if r["config"].rsplit("/", 2)[0] != ds]
        loo[ds] = {"configs_left_out": N - len(kept),
                   "B_over_T_without": math.exp(sum(r["g_B_vs_T"] for r in kept) / len(kept))}
    summary = {
        "configs": N, "max_rescore_rel_diff": worst_rel,
        "B_geomean": rep["B"], "T_geomean": rep["reference"], "log_B_over_T": total,
        "by_lead": dict(zip(("1-16", "17-96", "97-384", "385+"), rep["by_lead"].tolist())),
        "by_lead_seed0": dict(zip(("1-16", "17-96", "97-384", "385+"), by_seed[0].tolist())),
        "by_lead_seed1": dict(zip(("1-16", "17-96", "97-384", "385+"), by_seed[1].tolist())),
        "closing_one_component": rep["closing_one_component"].tolist(),
        "top10_B_behind": [(r["config"], r["g_B_vs_T"]) for r in order[:10]],
        "top10_B_ahead": [(r["config"], r["g_B_vs_T"]) for r in order[::-1][:10]],
        "leave_one_dataset_out": loo,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leads_summary.json").write_text(json.dumps(summary, indent=1))
    for fname, rows in (("leads_config.csv", cfg_rows), ("leads_patch.csv", patch_rows),
                        ("leads_season.csv", season_rows), ("leads_bias.csv", bias_rows)):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: summary[k] for k in ("configs", "B_geomean", "T_geomean", "by_lead",
                                             "by_lead_seed0", "by_lead_seed1")}, indent=1))


if __name__ == "__main__":
    main()
