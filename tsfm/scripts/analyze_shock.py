"""Errors on the level-shock suite split by shock age at the origin and by persist / decay.

    python scripts/analyze_shock.py --suite data/holdouts/holdout_shock/val3_level_shock \
        --series reports/research/04_persistance_niveau/shock/series --control n3ctrl --arms shock \
        --out reports/research/04_persistance_niveau/shock

The per-series files come from ``scripts/eval_paired.py --root data/holdouts/holdout_shock``. The age
is origin - t0 (steps observed since the shock). Writes ``<out>/by_age.csv`` (one row per arm, seed,
age bucket and mode: series count, median / mean MASE, [q0.1, q0.9] coverage, median SQL) and
``<out>/by_age.json`` with the candidate / control ratio of median MASE per bucket and its 95 %
bootstrap interval (series resampled within the bucket, same draw for both arms).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BUCKETS = [(1, 4), (5, 16), (17, 64), (65, 10**9)]


def bucket(age: int) -> str:
    for lo, hi in BUCKETS:
        if lo <= age <= hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    raise ValueError(age)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    suite = Path(args.suite)
    origin = np.load(suite / "episodes.npz")["origin"]
    groups = {}
    for i, line in enumerate((suite / "meta.jsonl").read_text(encoding="utf-8").splitlines()):
        info = json.loads(line)["latent_parameters"]["level_shock"]
        groups[i] = (bucket(int(origin[i]) - int(info["t0"])), "persist" if info["persist"] else "decay")

    files = {}
    for p in sorted(Path(args.series).glob("*_s*.csv")):
        arm, seed = p.stem.rsplit("_s", 1)
        if arm in (args.control, *args.arms):
            with open(p, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["suite"] == suite.name]
            files[(arm, int(seed))] = {
                "key": np.array([[int(r["episode"]), int(r["channel"])] for r in rows]),
                **{k: np.array([float(r[k]) for r in rows]) for k in ("mase", "sql", "covered", "n")},
            }

    labels = [(b, m) for b in [bucket(lo) for lo, _ in BUCKETS] for m in ("persist", "decay", "all")]

    def select(d, b, m):
        g = [groups[int(e)] for e in d["key"][:, 0]]
        return np.array([gb == b and (m == "all" or gm == m) for gb, gm in g])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "by_age.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "age_bucket", "mode", "n_series", "mase_median", "mase_mean", "coverage_10_90",
                    "sql_median"])
        for (arm, seed), d in sorted(files.items()):
            for b, m in labels:
                sel = select(d, b, m)
                if sel.any():
                    w.writerow([arm, seed, b, m, int(sel.sum()), f"{np.median(d['mase'][sel]):.6f}",
                                f"{np.mean(d['mase'][sel]):.6f}", f"{d['covered'][sel].sum() / d['n'][sel].sum():.6f}",
                                f"{np.nanmedian(d['sql'][sel]):.6f}"])

    result: dict = {"control": args.control, "buckets": [bucket(lo) for lo, _ in BUCKETS], "comparisons": {}}
    for (arm, seed), cand in sorted(files.items()):
        if arm == args.control or (args.control, seed) not in files:
            continue
        ctrl = files[(args.control, seed)]
        if not np.array_equal(cand["key"], ctrl["key"]):
            raise ValueError(f"{arm} seed {seed}: series do not match the control")
        rng = np.random.default_rng(seed)
        res = {}
        for b, m in labels:
            sel = select(cand, b, m)
            if not sel.any():
                continue
            c, t = cand["mase"][sel], ctrl["mase"][sel]
            idx = rng.integers(0, len(c), size=(args.n_boot, len(c)))
            boot = np.median(c[idx], axis=1) / np.median(t[idx], axis=1)
            res[f"{b}/{m}"] = {"n": int(sel.sum()), "median_mase_ratio": float(np.median(c) / np.median(t)),
                               "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                               "coverage": [float(cand["covered"][sel].sum() / cand["n"][sel].sum()),
                                            float(ctrl["covered"][sel].sum() / ctrl["n"][sel].sum())]}
        result["comparisons"][f"{arm}_s{seed}"] = res
        print(f"{arm}_s{seed} vs {args.control} (median MASE ratio, coverage cand / ctrl):")
        for k, v in res.items():
            print(f"    {k:<16} n {v['n']:>5} | {v['median_mase_ratio']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"
                  f" | cov {v['coverage'][0]:.1%} / {v['coverage'][1]:.1%}")
    (out / "by_age.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
