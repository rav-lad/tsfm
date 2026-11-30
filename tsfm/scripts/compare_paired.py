"""Paired comparison of arms against a control on the per-series files of scripts/eval_paired.py.

    python scripts/compare_paired.py --series reports/research/x/series --control n3 \
        --arms causal dense10 --out reports/research/x [--targeted val2_ar val2_short_horizon]

Writes ``<out>/synthetic.csv`` (one row per arm, seed and suite: series count, median / mean
MASE, [q0.1, q0.9] coverage, median / mean SQL) and ``<out>/paired.json``. For every arm and
seed that has a control file with the same seed, the selection statistic of the campaign
protocol is the geometric mean over suites of median MASE candidate / control (< 1 = better),
with a 95 % bootstrap interval that resamples series within each suite (same draw for both
arms). The same is reported for the mean MASE, for SQL and for the ``--targeted`` suites.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[str, dict[str, np.ndarray]]:
    rows: dict[str, list[list[str]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["suite"]].append([r["episode"], r["channel"], r["mase"], r["sql"], r["covered"], r["n"]])
    out = {}
    for suite, rs in rows.items():
        a = np.array(rs, dtype=float)
        out[suite] = {"key": a[:, :2].astype(int), "mase": a[:, 2], "sql": a[:, 3], "covered": a[:, 4], "n": a[:, 5]}
    return out


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


def paired(cand, ctrl, suites, metric, stat, n_boot, rng) -> dict:
    ratios = {s: float(stat(cand[s][metric]) / stat(ctrl[s][metric])) for s in suites}
    boot = np.ones(n_boot)
    for s in suites:
        c, t = cand[s][metric], ctrl[s][metric]
        idx = rng.integers(0, len(c), size=(n_boot, len(c)))
        boot *= (stat(c[idx], axis=1) / stat(t[idx], axis=1)) ** (1 / len(suites))
    return {"geomean_ratio": geo(list(ratios.values())), "ci95": [float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975))], "per_suite": ratios}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targeted", nargs="*", default=[])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    series = Path(args.series)
    files = {}
    for p in sorted(series.glob("*_s*.csv")):
        arm, seed = p.stem.rsplit("_s", 1)
        if arm in (args.control, *args.arms):
            files[(arm, int(seed))] = load(p)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "synthetic.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "suite", "n_series", "mase_median", "mase_mean", "coverage_10_90",
                    "sql_median", "sql_mean", "series_file"])
        for (arm, seed), data in sorted(files.items()):
            for s, d in sorted(data.items()):
                w.writerow([arm, seed, s, len(d["mase"]), f"{np.median(d['mase']):.6f}", f"{np.mean(d['mase']):.6f}",
                            f"{d['covered'].sum() / d['n'].sum():.6f}", f"{np.nanmedian(d['sql']):.6f}",
                            f"{np.nanmean(d['sql']):.6f}", f"series/{arm}_s{seed}.csv"])

    result: dict = {"control": args.control, "targeted": args.targeted, "comparisons": {}}
    for (arm, seed), cand in sorted(files.items()):
        if arm == args.control or (args.control, seed) not in files:
            continue
        ctrl = files[(args.control, seed)]
        suites = sorted(set(cand) & set(ctrl))
        for s in suites:
            if not np.array_equal(cand[s]["key"], ctrl[s]["key"]):
                raise ValueError(f"{arm} seed {seed}: series of {s} do not match the control")
        rng = np.random.default_rng(seed)
        res = {
            "suites": len(suites),
            "median_mase": paired(cand, ctrl, suites, "mase", np.median, args.n_boot, rng),
            "mean_mase": paired(cand, ctrl, suites, "mase", np.mean, args.n_boot, rng),
            "median_sql": paired(cand, ctrl, suites, "sql", np.median, args.n_boot, rng),
        }
        tgt = [s for s in args.targeted if s in suites]
        if tgt:
            res["targeted_median_mase"] = paired(cand, ctrl, tgt, "mase", np.median, args.n_boot, rng)
        result["comparisons"][f"{arm}_s{seed}"] = res
        m = res["median_mase"]
        print(f"{arm}_s{seed:<3} vs {args.control}: median MASE ratio {m['geomean_ratio']:.4f} "
              f"[{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] | mean {res['mean_mase']['geomean_ratio']:.4f} | "
              f"SQL {res['median_sql']['geomean_ratio']:.4f}"
              + (f" | targeted {res['targeted_median_mase']['geomean_ratio']:.4f}" if tgt else ""))
        for s in suites:
            print(f"    {s:<22} {m['per_suite'][s]:.4f}")
    (out / "paired.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
