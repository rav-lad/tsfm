"""Per-series scores of checkpoints on the frozen capability suites, for paired comparisons.

    python scripts/eval_paired.py --out reports/research/x/series \
        n3:0=runs/approach1/jepa_e0_n3/best.pt n3:1=runs/approach1/jepa_e0_n3_s1/best.pt \
        causal:0=runs/approach1/jepa_e0_n3_causal/best.pt

Each ``arm:seed=checkpoint`` writes ``<out>/<arm>_s<seed>.csv`` with one row per target series
of every suite (suite, episode, channel, MASE, SQL, covered points, scored points) and a
``.json`` with the checkpoint path, its SHA-256 and the suite list. Same inference setting as
scripts/eval_suites.py: full-horizon queries, single pass; history truncated to ``--max-context``
(2048, the GIFT-Eval reference setting; MASE scales keep the full history).
``scripts/compare_paired.py`` turns these files into synthetic.csv and the paired verdict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from tsfm.training.evaluate import evaluate_suite
from tsfm.training.trainer import load_model, resolve_device


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="arm:seed=checkpoint")
    ap.add_argument("--root", default="data/holdouts/holdout_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=2048, help="the GIFT-Eval reference setting")
    args = ap.parse_args()

    root = Path(args.root)
    suites = sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    cache: dict = {}
    for spec in args.models:
        label, path = spec.split("=", 1)
        arm, seed = label.split(":")
        model = load_model(path, device)
        name = f"{arm}_s{seed}"
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["suite", "episode", "channel", "mase", "sql", "covered", "n"])
            for s in suites:
                r = evaluate_suite(model, root / s, device, args.batch_size, None, cache,
                                   max_context=args.max_context, per_series=True)
                w.writerows([s, *row] for row in r["series"])
                print(f"{name:<24} {s:<22} n {r['n_series']:>5} | MASE {r['mase_model']:.4f} | "
                      f"SQL {r.get('sql_model', float('nan')):.4f} | cov {r.get('coverage', float('nan')):.1%}", flush=True)
        meta = {"arm": arm, "seed": int(seed), "checkpoint": path, "sha256": sha256(path),
                "n_parameters": model.num_parameters(), "root": str(root), "suites": suites,
                "inference": f"full-horizon queries, single pass, context <= {args.max_context}"}
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
