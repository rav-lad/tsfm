"""GIFT-Eval test, one row per config (97): our runs and the official leaderboard references.

    PYTHONPATH=src python scripts/export_gift_per_config.py      # from tsfm/

Writes ``reports/research/09_ratio_horizon_contexte/per_config_test.csv`` and prints the
aggregates. Columns, for each model: raw ``MASE`` / ``WQL`` and ``rel`` = value / official
Seasonal Naive of the same config. Aggregate = geometric mean of ``rel`` over the 97 configs
(the GIFT-Eval leaderboard convention, same code as ``summarize_research08.py``).

Sources:
- ours: ``reports/research/08_synthetic_generators/gift/c_e4_s{0,1}_long.csv`` and
  ``reports/research/09_ratio_horizon_contexte/gift/r09_{ctx2,cap2}_s{0,1}_long.csv``, produced
  by ``scripts/eval_gift.py --split test --max-context 2048 --full-horizon`` (symmetric averaging
  on by default) through our re-implementation of the protocol (``src/tsfm/benchmarks/gift_eval.py``);
- references: the official leaderboard CSVs in ``benchmarks/gift_eval/reference/`` (columns
  ``eval_metrics/MASE[0.5]`` and ``eval_metrics/mean_weighted_sum_quantile_loss``), copied as
  published, NOT re-evaluated by us.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "benchmarks/gift_eval/reference"
G8 = ROOT / "reports/research/08_synthetic_generators/gift"
G9 = ROOT / "reports/research/09_ratio_horizon_contexte/gift"
OUT = ROOT / "reports/research/09_ratio_horizon_contexte/per_config_test.csv"

OURS = {f"{tag}_s{s}": d / f"{stem}_s{s}_long.csv" for s in (0, 1)
        for tag, d, stem in (("e4", G8, "c_e4"), ("ctx2", G9, "r09_ctx2"), ("cap2", G9, "r09_cap2"))}
REFS = ("Timestral-5M", "Timestral-28M", "chronos_bolt_small")


def read_ours(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["dataset"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"]), "pl": int(r["prediction_length"]),
                               "domain": r["domain"]} for r in csv.DictReader(f)}


def read_ref(name: str) -> dict[str, dict]:
    with open(REF / f"{name}.csv", encoding="utf-8") as f:
        return {r["dataset"]: {"MASE": float(r["eval_metrics/MASE[0.5]"]),
                               "WQL": float(r["eval_metrics/mean_weighted_sum_quantile_loss"]),
                               "domain": r["domain"]} for r in csv.DictReader(f)}


def gmean(v) -> float:
    v = [x for x in v if x > 0 and math.isfinite(x)]
    return float(np.exp(np.mean(np.log(v))))


def main() -> None:
    sn = read_ref("Seasonal_Naive")
    models = {k: read_ours(p) for k, p in OURS.items()} | {k: read_ref(k) for k in REFS}
    keys = sorted(set(sn).intersection(*models.values()))
    assert len(keys) == 97, len(keys)
    pl = models["e4_s0"]

    cols = ["config", "dataset", "freq", "term", "domain", "prediction_length", "snaive_MASE", "snaive_WQL"]
    for m in models:
        cols += [f"{m}_MASE", f"{m}_relMASE", f"{m}_WQL", f"{m}_relWQL"]
    rows = []
    for k in keys:
        name, freq, term = k.rsplit("/", 2) if k.count("/") >= 2 else (k, "?", "?")
        r = {"config": k, "dataset": name, "freq": freq, "term": term, "domain": sn[k]["domain"],
             "prediction_length": pl[k]["pl"], "snaive_MASE": sn[k]["MASE"], "snaive_WQL": sn[k]["WQL"]}
        for m, d in models.items():
            r[f"{m}_MASE"], r[f"{m}_WQL"] = d[k]["MASE"], d[k]["WQL"]
            r[f"{m}_relMASE"], r[f"{m}_relWQL"] = d[k]["MASE"] / sn[k]["MASE"], d[k]["WQL"] / sn[k]["WQL"]
        rows.append(r)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} configs -> {OUT.relative_to(ROOT)}")
    print(f"{'model':20s} relMASE  relWQL   short   medium  long")
    for m in models:
        by = {t: gmean(r[f"{m}_relMASE"] for r in rows if r["term"] == t) for t in ("short", "medium", "long")}
        print(f"{m:20s} {gmean(r[f'{m}_relMASE'] for r in rows):.4f}  {gmean(r[f'{m}_relWQL'] for r in rows):.4f}"
              f"   {by['short']:.3f}   {by['medium']:.3f}   {by['long']:.3f}")


if __name__ == "__main__":
    main()
