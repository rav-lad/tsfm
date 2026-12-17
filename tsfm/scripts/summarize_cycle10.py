"""Cycle 10 summary: GIFT-Eval scores of the inference-context and continuation runs.

    PYTHONPATH=src python scripts/summarize_cycle10.py            # from tsfm/

Runs are read from ``reports/research/10_cycle_ctx2/gift/<name>[_dev].csv`` (and their ``.log``:
total predictor time, peak GPU memory). ctx2 at context 2048 that was not re-run comes from
research 09 (``09_ratio_horizon_contexte/gift/r09_ctx2_s{s}_long[_dev].csv``, same checkpoint,
same evaluator settings). rel. = geometric mean over configs of metric / Seasonal Naive (dev:
same-window Seasonal Naive columns; test: official Seasonal Naive). Writes ``results.md`` and
``results.json`` next to ``PLAN.md``; with ``--calibration`` also the empirical coverage of each
quantile level from the saved test forecasts (``runs/c10/preds/<name>``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import breakdown, gmean, load, paired, ratios  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C10 = ROOT / "reports/research/10_cycle_ctx2"
G10, G09 = C10 / "gift", ROOT / "reports/research/09_ratio_horizon_contexte/gift"


def csv_path(name: str, split: str) -> Path | None:
    suf = "_dev" if split == "dev" else ""
    p = G10 / f"{name}{suf}.csv"
    if p.exists():
        return p
    m = re.fullmatch(r"ctx2_s(\d)_c2048", name)  # research 09 result, same checkpoint and settings
    if m:
        q = G09 / f"r09_ctx2_s{m.group(1)}_long{suf}.csv"
        return q if q.exists() else None
    return None


def log_stats(name: str, split: str) -> dict:
    p = G10 / f"{name}{'_dev' if split == 'dev' else ''}.log"
    if not p.exists():
        return {}
    m = re.search(r"predictor time (\d+)s \| peak GPU memory (\d+) MiB", p.read_text(encoding="utf-8"))
    return {"predictor_s": int(m.group(1)), "peak_mib": int(m.group(2))} if m else {}


def score(name: str, split: str) -> dict | None:
    p = csv_path(name, split)
    if p is None:
        return None
    rows = load(p)
    m, w = ratios(rows, split, "MASE"), ratios(rows, split, "WQL")
    return {"name": name, "split": split, "source": str(p.relative_to(ROOT)), "mase": breakdown(m, rows),
            "wql": gmean(w.values()), "ratios": m, **log_stats(name, split)}


def calibration(name: str) -> dict | None:
    """Coverage of each quantile level (share of labels below it) and of the 10-90 interval,
    pooled over all test points of all configs (each config weighted by its points)."""
    import csv as _csv

    from tsfm.benchmarks.gift_eval import all_configs, load_task

    d = ROOT / "runs/c10/preds" / name
    if not d.exists():
        return None
    below, inside, n = np.zeros(9), 0.0, 0
    per_cfg = {}
    for cfg in all_configs():
        f = d / (cfg.config_name.replace("/", "__") + ".npz")
        if not f.exists():
            continue
        z = np.load(f)
        task = load_task(ROOT / "data/gift_eval", cfg, "test")
        order = {k: j for j, k in enumerate(z["ids"].tolist())}
        q = z["quantiles"][[order[k] for k in task.item_ids]].astype(np.float64)
        y = task.labels.astype(np.float64)
        ok = np.isfinite(y)
        b = (y[..., None] <= q)[ok].mean(0)
        c = ((y >= q[..., 0]) & (y <= q[..., 8]))[ok].mean()
        k = int(ok.sum())
        below += b * k
        inside += c * k
        n += k
        per_cfg[cfg.config_name] = {"cov_10_90": float(c), "below_q50": float(b[4])}
    return {"below": (below / n).round(4).tolist(), "cov_10_90": round(inside / n, 4),
            "median_cfg_cov_10_90": float(np.median([v["cov_10_90"] for v in per_cfg.values()])),
            "per_config": per_cfg}


def table(results: list[dict]) -> list[str]:
    out = ["| run | split | rel. MASE | rel. WQL | short | medium | long | predictor time | peak GPU MiB |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        t = r["mase"]["term"]
        out.append(f"| {r['name']} | {r['split']} | {r['mase']['all']:.4f} | {r['wql']:.4f} | {t.get('short', 0):.3f} | "
                   f"{t.get('medium', 0):.3f} | {t.get('long', 0):.3f} | {r.get('predictor_s', '—')} s | "
                   f"{r.get('peak_mib', '—')} |")
    return out


def groups(results: list[dict], g: str) -> list[str]:
    labs = sorted({k for r in results for k in r["mase"][g]})
    out = [f"| run | " + " | ".join(labs) + " |", "|---|" + "---:|" * len(labs)]
    for r in results:
        out.append(f"| {r['name']} ({r['split']}) | " + " | ".join(f"{r['mase'][g].get(k, float('nan')):.3f}" for k in labs) + " |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: every csv found + ctx2 2048)")
    ap.add_argument("--calibration", nargs="*", default=[], help="run names with saved test forecasts")
    a = ap.parse_args()
    names = a.runs or sorted({p.stem.removesuffix("_dev") for p in G10.glob("*.csv")} | {"ctx2_s0_c2048", "ctx2_s1_c2048"})
    results = [r for n in names for s in ("dev", "test") if (r := score(n, s))]
    lines = ["# Cycle 10 — results", "", "Generated by `scripts/summarize_cycle10.py`.", "", *table(results), ""]
    for g in ("freq", "domain"):
        lines += [f"## rel. MASE by {g}", "", *groups(results, g), ""]
    # paired comparisons of interest (same split, same seed)
    pairs = [(f"ctx2_s{s}_c{c}", f"ctx2_s{s}_c2048") for s in (0, 1) for c in (4096, 8192)]
    pairs += [(n, re.sub(r"c10_[A-Z]_", "c10_T_", n)) for n in names if n.startswith("c10_") and "_T_" not in n]
    lines += ["## Paired ratios (geometric mean over shared configs, 95 % bootstrap over configs)", "",
              "| run | vs | split | ratio [95 % CI] | configs won |", "|---|---|---|---|---:|"]
    by = {(r["name"], r["split"]): r for r in results}
    for x, y in pairs:
        for s in ("dev", "test"):
            if (x, s) in by and (y, s) in by:
                p = paired(by[(x, s)]["ratios"], by[(y, s)]["ratios"])
                lines.append(f"| {x} | {y} | {s} | {p['ratio']:.4f} [{p['ci95'][0]:.4f}, {p['ci95'][1]:.4f}] | {p['wins']}/{p['n']} |")
    cal = {n: c for n in a.calibration if (c := calibration(n))}
    if cal:
        lines += ["", "## Calibration on GIFT test (pooled over all labelled points)", "",
                  "| run | P(y ≤ q_τ) for τ = 0.1 … 0.9 | 10-90 coverage (nominal 0.80) | median over configs |",
                  "|---|---|---:|---:|"]
        for n, c in cal.items():
            lines.append(f"| {n} | {' / '.join(f'{v:.3f}' for v in c['below'])} | {c['cov_10_90']:.3f} | "
                         f"{c['median_cfg_cov_10_90']:.3f} |")
    (C10 / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump = [{k: v for k, v in r.items() if k != "ratios"} for r in results]
    (C10 / "results.json").write_text(json.dumps({"runs": dump, "calibration": {n: {k: v for k, v in c.items()
                                      if k != "per_config"} for n, c in cal.items()}}, indent=1), encoding="utf-8")
    print("\n".join(lines[:4 + len(results) + 2]))


if __name__ == "__main__":
    main()
