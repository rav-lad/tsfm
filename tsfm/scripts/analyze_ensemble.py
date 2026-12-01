"""Experiment 07a: two-teacher forecast ensemble vs each teacher, from the saved quantiles only.

    python scripts/analyze_ensemble.py --preds holdout_v2=runs/x/preds/holdout_v2 holdout_v2b=runs/x/preds/holdout_v2b \
        --teachers teacher_s0 teacher_s1 --manifest reports/research/07_distillation/manifest.json \
        --out reports/research/07_distillation

Inputs are the files of scripts/dump_quantiles.py (one directory per independent draw). The
ensemble is the arithmetic mean of the two teachers' quantiles, point by point and level by
level, before any scoring; no teacher is ever picked with the future. Its median is the
point forecast. Per target series: MASE, SQL (2 * mean pinball / MASE scale), [q0.1, q0.9]
coverage, MASE per horizon bucket, and the teachers' disagreement
``D = mean |m0 - m1| / 2 / scale`` (m = median forecasts).

Writes ``synthetic.csv`` (draw, arm, seed, suite), ``horizon.csv``, ``paired.json`` (geometric
mean over suites of median MASE ratios with 95 % bootstrap intervals that resample episodes
within each suite, the same draw for all arms), ``gate_07a.json`` (thresholds read from the
manifest, fixed before this script runs) and ``diagnostic.csv`` / ``diagnostic.json``
(disagreement vs common error per suite and horizon, common error vs simple baselines).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BUCKETS = ((1, 16), (17, 64), (65, 192), (193, 720), (721, 1024))
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def series_metrics(q: np.ndarray, t: dict) -> dict[str, np.ndarray]:
    y, mask, step, off, scale = t["y"].astype(np.float64), t["mask"], t["step"], t["offsets"], t["scale"]
    starts = off[:-1]
    n = np.add.reduceat(mask.astype(np.float64), starts)
    q = q.astype(np.float64)
    med = q[:, 4]
    err = np.abs(y - med) * mask
    diff = y[:, None] - q
    pin = np.maximum(LEVELS * diff, (LEVELS - 1) * diff).mean(-1) * mask
    cov = ((y >= q[:, 0]) & (y <= q[:, -1]) & mask).astype(np.float64)
    out = {"mase": np.add.reduceat(err, starts) / n / scale,
           "sql": 2 * np.add.reduceat(pin, starts) / n / scale,
           "covered": np.add.reduceat(cov, starts), "n": n, "median": med}
    for lo, hi in BUCKETS:
        inb = mask & (step >= lo) & (step <= hi)
        cnt = np.add.reduceat(inb.astype(np.float64), starts)
        s = np.add.reduceat(np.abs(y - med) * inb, starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"h{lo}"] = np.where(cnt > 0, s / cnt / scale, np.nan)
    return out


def disagreement(m0: np.ndarray, m1: np.ndarray, t: dict, sel: np.ndarray | None = None) -> np.ndarray:
    mask = t["mask"] if sel is None else t["mask"] & sel
    starts = t["offsets"][:-1]
    cnt = np.add.reduceat(mask.astype(np.float64), starts)
    s = np.add.reduceat(np.abs(m0 - m1) / 2 * mask, starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / cnt / t["scale"], np.nan)


def episode_bootstrap(episodes: np.ndarray, n_boot: int, rng) -> list[np.ndarray]:
    """n_boot index arrays over the series of one suite, resampling whole episodes."""
    order = np.argsort(episodes, kind="stable")
    uniq, start, count = np.unique(episodes[order], return_index=True, return_counts=True)
    G = len(uniq)
    if (count == 1).all():
        return list(order[rng.integers(0, G, size=(n_boot, G))])
    out = []
    for _ in range(n_boot):
        e = rng.integers(0, G, size=G)
        c = count[e]
        base = np.repeat(start[e] - np.cumsum(c) + c, c)
        out.append(order[base + np.arange(c.sum())])
    return out


def ratio_stats(cand: dict, ctrl: list[dict], suites: list[str], metric: str, stat, boots: dict) -> dict:
    """Geomean over suites of stat(cand) / mean_k stat(ctrl_k) (ctrl = one teacher or both), with CI."""
    per = {s: float(stat(cand[s][metric]) / np.mean([stat(c[s][metric]) for c in ctrl])) for s in suites}
    n_boot = len(next(iter(boots.values())))
    logb = np.zeros(n_boot)
    for s in suites:
        for b, idx in enumerate(boots[s]):
            den = np.mean([stat(c[s][metric][idx]) for c in ctrl])
            logb[b] += np.log(stat(cand[s][metric][idx]) / den) / len(suites)
    boot = np.exp(logb)
    return {"geomean_ratio": geo(list(per.values())),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "per_suite": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, help="draw=directory of scripts/dump_quantiles.py")
    ap.add_argument("--teachers", nargs=2, required=True, help="the two prediction files, e.g. teacher_s0 teacher_s1")
    ap.add_argument("--manifest", required=True, help="manifest.json holding the 07a thresholds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-bucket-series", type=int, default=30)
    args = ap.parse_args()

    rules = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["thresholds_07a"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = ("teacher_s0", "teacher_s1", "ensemble")
    paired, gate, synth, hrows, drows, diag = {}, {"rules": rules, "draws": {}}, [], [], [], {}
    for spec in args.preds:
        draw, d = spec.split("=", 1)
        d = Path(d)
        tz = np.load(d / "targets.npz", allow_pickle=False)
        qz = [np.load(d / f"{t}.npz") for t in args.teachers]
        suites = sorted({k.split("/")[0] for k in tz.files})
        T, M = {}, {a: {} for a in arms}
        for s in suites:
            t = {k: tz[f"{s}/{k}"] for k in ("y", "mask", "step", "offsets", "episode", "channel", "scale",
                                              "family", "naive", "seasonal_naive", "best")}
            q0, q1 = qz[0][f"{s}/q"], qz[1][f"{s}/q"]
            if not (q0.shape == q1.shape == (len(t["y"]), 9)):
                raise ValueError(f"{draw} {s}: prediction shapes {q0.shape} {q1.shape} vs {len(t['y'])} points")
            qe = 0.5 * (q0.astype(np.float64) + q1.astype(np.float64))  # mean before scoring
            T[s] = t
            for a, q in zip(arms, (q0, q1, qe)):
                M[a][s] = series_metrics(q, t)
            M["ensemble"][s]["D"] = disagreement(M["teacher_s0"][s]["median"], M["teacher_s1"][s]["median"], t)
            for lo, hi in BUCKETS:
                M["ensemble"][s][f"D{lo}"] = disagreement(M["teacher_s0"][s]["median"], M["teacher_s1"][s]["median"],
                                                          t, (t["step"] >= lo) & (t["step"] <= hi))

        # per suite table
        for a, seed in zip(arms, ("0", "1", "0+1")):
            for s in suites:
                m = M[a][s]
                synth.append([draw, a.split("_s")[0], seed, s, len(m["mase"]), np.median(m["mase"]), np.mean(m["mase"]),
                              m["covered"].sum() / m["n"].sum(), np.median(m["sql"]), np.mean(m["sql"])])

        # paired statistics, one bootstrap draw shared by every comparison
        rng = np.random.default_rng(7)
        boots = {s: episode_bootstrap(T[s]["episode"], args.n_boot, rng) for s in suites}
        E, A, B = M["ensemble"], M["teacher_s0"], M["teacher_s1"]
        comp = {}
        for name, cand, ctrl in (("ensemble_vs_teacher_mean", E, [A, B]), ("ensemble_vs_teacher_s0", E, [A]),
                                 ("ensemble_vs_teacher_s1", E, [B]), ("teacher_s1_vs_teacher_s0", B, [A])):
            comp[name] = {"median_mase": ratio_stats(cand, ctrl, suites, "mase", np.median, boots),
                          "mean_mase": ratio_stats(cand, ctrl, suites, "mase", np.mean, boots),
                          "median_sql": ratio_stats(cand, ctrl, suites, "sql", np.median, boots)}
        comp["coverage_10_90"] = {a: {s: float(M[a][s]["covered"].sum() / M[a][s]["n"].sum()) for s in suites}
                                  for a in arms}
        paired[draw] = comp
        for name in ("ensemble_vs_teacher_mean", "ensemble_vs_teacher_s0", "ensemble_vs_teacher_s1", "teacher_s1_vs_teacher_s0"):
            r = comp[name]["median_mase"]
            print(f"{draw:<12} {name:<26} median MASE {r['geomean_ratio']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
                  f" | mean {comp[name]['mean_mase']['geomean_ratio']:.4f} | SQL {comp[name]['median_sql']['geomean_ratio']:.4f}")

        # gate 07a on this draw
        tm = comp["ensemble_vs_teacher_mean"]["median_mase"]
        guard = {s: tm["per_suite"][s] for s in rules["guard_suites"]}
        checks = {
            "gain_vs_teacher_mean": tm["geomean_ratio"] <= rules["max_ratio_vs_teacher_mean"],
            "beats_teacher_s0": comp["ensemble_vs_teacher_s0"]["median_mase"]["geomean_ratio"] < rules["max_ratio_vs_each_teacher"],
            "beats_teacher_s1": comp["ensemble_vs_teacher_s1"]["median_mase"]["geomean_ratio"] < rules["max_ratio_vs_each_teacher"],
            "guard": all(v <= rules["guard_max_ratio"] for v in guard.values()),
        }
        gate["draws"][draw] = {"ratio_vs_teacher_mean": tm["geomean_ratio"],
                               "ratio_vs_teacher_s0": comp["ensemble_vs_teacher_s0"]["median_mase"]["geomean_ratio"],
                               "ratio_vs_teacher_s1": comp["ensemble_vs_teacher_s1"]["median_mase"]["geomean_ratio"],
                               "guard_ratios": guard, "checks": checks, "passed": all(checks.values())}

        # horizon buckets: ensemble vs teacher mean, per suite then geomean
        for lo, hi in BUCKETS:
            k = f"h{lo}"
            per = {}
            for s in suites:
                sel = ~np.isnan(E[s][k])
                if sel.sum() < args.min_bucket_series:
                    continue
                me, m0, m1 = (np.median(X[s][k][sel]) for X in (E, A, B))
                per[s] = (me, m0, m1)
                hrows.append([draw, f"{lo}-{hi}", s, int(sel.sum()), m0, m1, me, me / (0.5 * (m0 + m1)),
                              np.median(E[s][f"D{lo}"][sel])])
            if per:
                hrows.append([draw, f"{lo}-{hi}", "geomean", len(per), "", "", "",
                              geo([v[0] / (0.5 * (v[1] + v[2])) for v in per.values()]), ""])

        # diagnostic: disagreement vs common error, common error vs simple baselines
        diag[draw] = {}
        for s in suites:
            e, a, b, t = E[s], A[s], B[s], T[s]
            tmean = 0.5 * (np.median(a["mase"]) + np.median(b["mase"]))
            row = {"n_series": len(e["mase"]), "mase_teacher_s0": float(np.median(a["mase"])),
                   "mase_teacher_s1": float(np.median(b["mase"])), "mase_ensemble": float(np.median(e["mase"])),
                   "disagreement_median": float(np.median(e["D"])),
                   "disagreement_over_teacher_mase": float(np.median(e["D"] / (0.5 * (a["mase"] + b["mase"])))),
                   "ensemble_gain_median": float(np.median(1 - e["mase"] / (0.5 * (a["mase"] + b["mase"])))),
                   "mase_naive": float(np.median(t["naive"])), "mase_seasonal_naive": float(np.median(t["seasonal_naive"])),
                   "common_vs_seasonal_naive": float(np.median(e["mase"]) / np.median(t["seasonal_naive"])),
                   "common_vs_naive": float(np.median(e["mase"]) / np.median(t["naive"])),
                   "teacher_mean_vs_seasonal_naive": float(tmean / np.median(t["seasonal_naive"]))}
            diag[draw][s] = row
            drows.append([draw, s, *row.values()])

    gate["passed"] = all(g["passed"] for g in gate["draws"].values())
    common = {s: min(diag[d][s]["common_vs_seasonal_naive"] for d in diag) for s in next(iter(diag.values()))}
    ranking = sorted(common, key=common.get, reverse=True)
    diag_out = {"per_draw": diag, "common_vs_seasonal_naive_min_over_draws": common,
                "highest_common_error_vs_seasonal_naive": ranking[:2]}

    def write(name, header, rows):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])

    write("synthetic.csv", ["draw", "arm", "seed", "suite", "n_series", "mase_median", "mase_mean", "coverage_10_90",
                            "sql_median", "sql_mean"], synth)
    write("horizon.csv", ["draw", "steps", "suite", "n_series", "mase_teacher_s0", "mase_teacher_s1", "mase_ensemble",
                          "ratio_ensemble_vs_teacher_mean", "disagreement_median"], hrows)
    write("diagnostic.csv", ["draw", "suite", *next(iter(next(iter(diag.values())).values())).keys()], drows)
    (out / "paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (out / "gate_07a.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (out / "diagnostic.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")
    print(f"gate 07a: {'PASSED' if gate['passed'] else 'FAILED'} "
          + " | ".join(f"{d}: {g['checks']}" for d, g in gate["draws"].items()))
    print("highest common error vs seasonal naive (min over draws):",
          ", ".join(f"{s} {common[s]:.3f}" for s in ranking[:4]))


if __name__ == "__main__":
    main()
