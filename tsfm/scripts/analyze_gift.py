"""Failure analysis of GIFT-Eval results (roadmap §5.4): where does the gap come from?

    uv run python scripts/analyze_gift.py reports/gift_eval/approach1/jepa_e0_v6_best_sym.csv
    uv run python scripts/analyze_gift.py --summary reports/gift_eval/approach1/*.csv

Per config, ``gap = log(MASE ours / MASE ref)`` (ref = Timestral-5M by default). The
leaderboard aggregate is exp(mean of log(MASE / Seasonal-Naive MASE)), so
``exp(mean gap)`` is exactly the ratio of the two aggregates and ``gap / n`` is each
config's additive share of the log gap. Groups (frequency, term, domain) sum these shares.
``--summary`` prints the relative MASE and relative WQL (CRPS) of several result files.
``--compare A B [C ...]`` pairs each file with A config by config: d = log(MASE / MASE_A),
exp(mean d) is exactly the ratio of the two aggregates; a bootstrap over configs gives
its 95 % interval and the win count says how many configs improved. Configs are not
independent (same datasets at three terms), so the interval is optimistic: calibrate it
on seed repeats of one recipe before trusting it.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from tsfm.benchmarks.gift_eval import all_configs, load_reference, relative_gmean


def load_rows(path: str | Path) -> dict[str, dict[str, float]]:
    with open(path, encoding="utf-8") as f:
        return {r["dataset"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"])} for r in csv.DictReader(f)}


def summary(paths: list[str]) -> None:
    snaive = load_reference("Seasonal_Naive")
    print(f"| run | configs | rel. MASE | rel. WQL |\n|---|---:|---:|---:|")
    for p in paths:
        rows = load_rows(p)
        mase = relative_gmean({k: v["MASE"] for k, v in rows.items()}, {k: v["MASE"] for k, v in snaive.items()})
        wql = relative_gmean({k: v["WQL"] for k, v in rows.items()}, {k: v["WQL"] for k, v in snaive.items()})
        print(f"| {Path(p).stem} | {len(rows)} | {mase:.3f} | {wql:.3f} |")


def compare(paths: list[str], n_boot: int = 10_000) -> None:
    base = load_rows(paths[0])
    rng = np.random.default_rng(0)
    print(f"paired vs {Path(paths[0]).stem}\n\n| run | ratio of aggregates | 95 % bootstrap | wins | by term (short / med / long) |")
    print("|---|---:|---:|---:|---|")
    for p in paths[1:]:
        rows = load_rows(p)
        keys = [k for k in base if k in rows]
        d = np.array([np.log(rows[k]["MASE"] / base[k]["MASE"]) for k in keys])
        boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
        lo, hi = np.exp(np.percentile(boot, [2.5, 97.5]))
        terms = " / ".join(f"{np.exp(d[[k.endswith('/' + t) for k in keys]].mean()):.3f}" for t in ("short", "medium", "long"))
        print(f"| {Path(p).stem} | {np.exp(d.mean()):.3f} | [{lo:.3f}, {hi:.3f}] | {int((d < 0).sum())}/{len(d)} | {terms} |")


def analyze(path: str, ref_name: str, top: int) -> None:
    rows = load_rows(path)
    ref, snaive = load_reference(ref_name), load_reference("Seasonal_Naive")
    cfgs = {c.config_name: c for c in all_configs()}
    keys = [k for k in rows if k in ref and k in cfgs]
    n = len(keys)
    gap = {k: float(np.log(rows[k]["MASE"] / ref[k]["MASE"])) for k in keys}
    rel = {k: rows[k]["MASE"] / snaive[k]["MASE"] for k in keys}
    total = sum(gap.values()) / n
    print(f"# {Path(path).stem} vs {ref_name}: {n} configs, aggregate ratio {np.exp(total):.3f} "
          f"(log gap {total:.4f})\n")

    def group(label: str, fn) -> None:
        g: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            g[fn(cfgs[k])].append(k)
        print(f"## by {label}\n\n| {label} | configs | rel. MASE ours | rel. MASE {ref_name} | share of log gap |")
        print("|---|---:|---:|---:|---:|")
        for name, ks in sorted(g.items(), key=lambda kv: -sum(gap[k] for k in kv[1])):
            ours = np.exp(np.mean([np.log(rel[k]) for k in ks]))
            theirs = np.exp(np.mean([np.log(ref[k]["MASE"] / snaive[k]["MASE"]) for k in ks]))
            share = sum(gap[k] for k in ks) / n
            print(f"| {name} | {len(ks)} | {ours:.3f} | {theirs:.3f} | {share / total:6.1%} |")
        print()

    group("frequency", lambda c: c.freq_label)
    group("term", lambda c: c.term)
    group("domain", lambda c: c.domain)
    print(f"## top {top} configs by share of log gap\n")
    print(f"| config | MASE ours | MASE {ref_name} | rel. to SNaive | share |\n|---|---:|---:|---:|---:|")
    for k in sorted(keys, key=lambda k: -gap[k])[:top]:
        print(f"| {k} | {rows[k]['MASE']:.3f} | {ref[k]['MASE']:.3f} | {rel[k]:.3f} | {gap[k] / n / total:6.1%} |")
    worse = [k for k in keys if rel[k] > 1]
    print(f"\nconfigs worse than Seasonal Naive: {len(worse)} / {n}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="eval_gift.py CSV file(s)")
    ap.add_argument("--ref", default="Timestral-5M")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--summary", action="store_true", help="only print rel. MASE / WQL per file")
    ap.add_argument("--compare", action="store_true", help="paired comparison of each file with the first one")
    args = ap.parse_args()
    if args.summary:
        summary(args.results)
    elif args.compare:
        compare(args.results)
    else:
        for p in args.results:
            analyze(p, args.ref, args.top)


if __name__ == "__main__":
    main()
