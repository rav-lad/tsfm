"""Aggregate research-08 runs: GIFT-Eval (dev / test) scores, breakdowns and training statistics.

    python scripts/summarize_research08.py [--split dev] [--ref e0]

Reads ``reports/research/08_synthetic_generators/gift/<run>[_dev].csv`` and ``runs/r08/<run>/``
(train.log, run.json, metrics.jsonl). Writes ``results_<split>.json`` and ``results_<split>.md``
next to the CSVs' parent folder:

- rel. MASE / rel. WQL: geometric mean over configs of model / Seasonal Naive (dev: Seasonal Naive
  on the same dev windows, columns snaive_*; test: official Seasonal Naive scores), overall and by
  term, domain and frequency;
- paired comparison with the reference run: geometric-mean ratio over shared configs with a 95 %
  bootstrap interval (configs resampled) and the number of configs won. This interval reflects
  config-to-config variation only, not seed noise (seed spread of a changed mix reaches ~0.012);
- training: final training loss (mean of the last 20 logged steps), median episodes/s, median
  data wait, wall-clock and GPU-hours of the training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R08 = ROOT / "reports/research/08_synthetic_generators"
REF_DIR = ROOT / "benchmarks/gift_eval/reference"


def load(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["dataset"]: r for r in csv.DictReader(f)}


def official_snaive() -> dict[str, dict]:
    with open(REF_DIR / "Seasonal_Naive.csv", encoding="utf-8") as f:
        return {r["dataset"]: {"MASE": float(r["eval_metrics/MASE[0.5]"]),
                               "WQL": float(r["eval_metrics/mean_weighted_sum_quantile_loss"])}
                for r in csv.DictReader(f)}


def ratios(rows: dict[str, dict], split: str, metric: str) -> dict[str, float]:
    sn = official_snaive() if split == "test" else None
    out = {}
    for k, r in rows.items():
        m = float(r[metric])
        b = sn[k][metric] if sn else float(r[f"snaive_{metric}"])
        if b > 0 and math.isfinite(b) and math.isfinite(m) and m > 0:
            out[k] = m / b
    return out


def gmean(v) -> float:
    v = list(v)
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def groups(key: str) -> dict[str, str]:
    name, freq, term = key.rsplit("/", 2) if key.count("/") >= 2 else (key, "?", "?")
    return {"term": term, "freq": freq.upper()}


def breakdown(rat: dict[str, float], rows: dict[str, dict]) -> dict:
    out: dict = {"all": gmean(rat.values()), "n": len(rat)}
    for g in ("term", "freq", "domain"):
        d: dict[str, list] = {}
        for k, v in rat.items():
            lab = rows[k].get("domain", "?") if g == "domain" else groups(k)[g]
            d.setdefault(lab, []).append(v)
        out[g] = {lab: gmean(v) for lab, v in sorted(d.items())}
    return out


def paired(a: dict[str, float], b: dict[str, float], n_boot: int = 4000, seed: int = 0) -> dict:
    keys = sorted(set(a) & set(b))
    lr = np.log([a[k] / b[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = np.exp(lr[rng.integers(0, len(lr), (n_boot, len(lr)))].mean(axis=1))
    return {"ratio": float(np.exp(lr.mean())), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "wins": int((lr < 0).sum()), "n": len(keys)}


def train_stats(run_dir: Path) -> dict:
    out: dict = {}
    log = run_dir / "train.log"
    if log.exists():
        steps = re.findall(r"step\s+(\d+)/(\d+) \| loss ([\d.]+) .*?\| ([\d.]+) ep/s \| data wait (\d+)%", log.read_text(errors="ignore"))
        if steps:
            out["final_loss"] = float(np.mean([float(s[2]) for s in steps[-20:]]))
            out["median_ep_per_s"] = float(np.median([float(s[3]) for s in steps]))
            out["median_data_wait_pct"] = float(np.median([float(s[4]) for s in steps]))
            out["steps"] = int(steps[-1][0])
            if out["median_ep_per_s"] > 0:
                eps = int(steps[-1][0]) * 64
                out["train_hours_est"] = eps / out["median_ep_per_s"] / 3600
    rj = run_dir / "run.json"
    if rj.exists():
        d = json.loads(rj.read_text())
        out["data_config"] = d.get("train_config", {}).get("data_config")
        out["seed"] = d.get("train_config", {}).get("seed")
        out["total_episodes"] = d.get("train_config", {}).get("total_episodes")
        for k in ("git_commit", "config_hash", "elapsed_hours", "wall_hours"):
            if k in d:
                out[k] = d[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--ref", default="e0")
    args = ap.parse_args()
    suffix = "_dev" if args.split == "dev" else ""
    files = sorted(p for p in (R08 / "gift").glob(f"*{suffix}.csv")
                   if not p.stem.startswith("seasonal_naive") and (args.split == "dev") == p.stem.endswith("_dev"))
    runs = {p.stem[: -len(suffix)] if suffix else p.stem: load(p) for p in files}
    res: dict = {"split": args.split, "ref": args.ref, "runs": {}}
    rat = {n: {m: ratios(rows, args.split, m) for m in ("MASE", "WQL")} for n, rows in runs.items()}
    for n, rows in runs.items():
        e = {"MASE": breakdown(rat[n]["MASE"], rows), "WQL": breakdown(rat[n]["WQL"], rows),
             "train": train_stats(ROOT / "runs/r08" / n)}
        if args.ref in rat and n != args.ref:
            e["paired_vs_ref"] = {m: paired(rat[n][m], rat[args.ref][m]) for m in ("MASE", "WQL")}
        res["runs"][n] = e
    (R08 / f"results_{args.split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [f"# Research 08 — GIFT-Eval {args.split} split", "",
          f"rel. = geometric mean over configs of metric / Seasonal Naive. Paired ratio vs `{args.ref}` with a",
          "95 % bootstrap interval over configs (not over seeds).", "",
          "| run | rel. MASE | short | medium | long | rel. WQL | ratio vs ref [95 % CI] | configs won | final loss | ep/s | data wait |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for n, e in res["runs"].items():
        t = e["MASE"]["term"]
        p = e.get("paired_vs_ref", {}).get("MASE")
        tr = e["train"]
        md.append(f"| {n} | {e['MASE']['all']:.3f} | {t.get('short', float('nan')):.3f} | {t.get('medium', float('nan')):.3f} | "
                  f"{t.get('long', float('nan')):.3f} | {e['WQL']['all']:.3f} | "
                  + (f"{p['ratio']:.3f} [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}] | {p['wins']}/{p['n']}" if p else "— | —")
                  + f" | {tr.get('final_loss', float('nan')):.4f} | {tr.get('median_ep_per_s', float('nan')):.0f} | "
                  f"{tr.get('median_data_wait_pct', float('nan')):.0f} % |")
    for g in ("freq", "domain"):
        labs = sorted({lab for e in res["runs"].values() for lab in e["MASE"][g]})
        md += ["", f"## rel. MASE by {g}", "", "| run | " + " | ".join(labs) + " |", "|---|" + "---:|" * len(labs)]
        for n, e in res["runs"].items():
            md.append(f"| {n} | " + " | ".join(f"{e['MASE'][g].get(lab, float('nan')):.3f}" for lab in labs) + " |")
    (R08 / f"results_{args.split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6 + len(res["runs"])]))


if __name__ == "__main__":
    main()
