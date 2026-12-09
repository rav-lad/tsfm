"""History length available to the model in each GIFT-Eval config (test or dev windows).

    PYTHONPATH=src python scripts/gift_context_stats.py --split test --out <csv>

For each config: number of windows, median / min history length, and the share of windows whose
full history is shorter than 2048, 4096 and 8192 points (those windows see their whole history
whatever the cap: a longer ``--max-context`` changes nothing for them). The MASE denominator always
uses the full history (``gift_eval.score``), independent of ``--max-context``.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from tsfm.benchmarks.gift_eval import all_configs, load_task

CAPS = (2048, 4096, 8192)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gift_eval")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for cfg in all_configs():
        task = load_task(a.root, cfg, a.split)
        if not task.contexts:
            continue
        n = np.array([len(c) for c in task.contexts])
        r = {"config": cfg.config_name, "windows": len(n), "hist_min": int(n.min()), "hist_median": int(np.median(n)),
             "hist_max": int(n.max())}
        for c in CAPS:
            r[f"share_below_{c}"] = round(float((n < c).mean()), 4)
        rows.append(r)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = sum(r["windows"] for r in rows)
    for c in CAPS:
        k = sum(1 for r in rows if r[f"share_below_{c}"] < 1.0)
        print(f"cap {c}: {k}/{len(rows)} configs have at least one window with more history than {c}; "
              f"windows-weighted share with history < {c}: "
              f"{sum(r['windows'] * r[f'share_below_{c}'] for r in rows) / tot:.3f}")


if __name__ == "__main__":
    main()
