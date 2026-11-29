"""Score checkpoints on the frozen capability suites (roadmap §13, configs/holdout_v2.yaml).

    uv run python scripts/build_holdouts.py --holdout configs/holdout_v2.yaml --out data/holdouts/holdout_v2
    uv run python scripts/eval_suites.py --models runs/approach1/jepa_e0_n3/best.pt runs/approach1/jepa_e0_n3_long/best.pt
    uv run python scripts/eval_suites.py --models runs/approach1/jepa_e0_n3_long/best.pt --max-context 2048 8192

Per suite: median MASE of the model and of the best baseline, win rate against the best
baseline and [q0.1, q0.9] coverage (nominal 80 %). The aggregate is the geometric mean over
suites of median MASE / median seasonal-naive MASE. Full-horizon queries, single pass (no
symmetric averaging), so decisions do not depend on GIFT-Eval tricks. ``--max-context``
scores each model at several history lengths (the long-context suite needs > 2048).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tsfm.training.evaluate import evaluate_suite
from tsfm.training.trainer import load_model, resolve_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--root", default="data/holdouts/holdout_v2")
    ap.add_argument("--suites", nargs="*", help="default: every suite under --root")
    ap.add_argument("--max-context", type=int, nargs="*", default=[None])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="reports/suites")
    ap.add_argument("--name", help="report name (default: derived from the first model)")
    args = ap.parse_args()

    root = Path(args.root)
    suites = args.suites or sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists())
    device = resolve_device(args.device)
    cache: dict = {}
    results: dict[str, dict[str, dict]] = {}
    for path in args.models:
        model = load_model(path, device)
        for ctx in args.max_context:
            label = "_".join(Path(path).with_suffix("").parts[-2:]) + (f"_ctx{ctx}" if ctx else "")
            results[label] = {}
            for s in suites:
                r = evaluate_suite(model, root / s, device, args.batch_size, None, cache, max_context=ctx)
                results[label][s] = {k: v for k, v in r.items() if k != "by_family"}
                print(f"{label:<40} {s:<22} MASE {r['mase_model']:.3f} | snaive {r['mase_seasonal_naive']:.3f} | "
                      f"best {r['mase_best']:.3f} | win {r['win_rate_vs_best']:.0%} | cov {r.get('coverage', float('nan')):.0%}")

    labels = list(results)
    lines = [f"# Capability suites ({root.name})", "",
             "Median MASE per suite (single pass, full-horizon queries); last row: geometric mean over suites "
             "of median MASE / median seasonal-naive MASE. Coverage of [q0.1, q0.9] in parentheses (nominal 80 %).", "",
             "| suite | seasonal naive | best baseline | " + " | ".join(labels) + " |",
             "|---|---:|---:|" + "---:|" * len(labels)]
    first = results[labels[0]]
    for s in suites:
        cells = [f"{results[l][s]['mase_model']:.3f} ({results[l][s].get('coverage', float('nan')):.0%})" for l in labels]
        lines.append(f"| {s} | {first[s]['mase_seasonal_naive']:.3f} | {first[s]['mase_best']:.3f} | " + " | ".join(cells) + " |")
    agg = [np.exp(np.mean([np.log(results[l][s]["mase_model"] / results[l][s]["mase_seasonal_naive"]) for s in suites]))
           for l in labels]
    lines.append("| **aggregate** | 1.000 | | " + " | ".join(f"**{a:.3f}**" for a in agg) + " |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or labels[0]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out / (name + '.md')}")


if __name__ == "__main__":
    main()
