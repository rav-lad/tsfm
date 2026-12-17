"""Audit the *training episodes* (not raw generator records) of data configs, as the model sees them.

    python scripts/audit_episodes.py configs/train_v6.yaml configs/train_gen_e1_tafsut.yaml ... \
        --n 3000 --out reports/research/08_synthetic_generators/tafsut_audit

Episodes come from ``SyntheticEpisodeSource`` (the training path: record generation with
``length = L + H + slack``, augmentations, origin draw, history missingness). Per episode, on the
target channel, with the model's normalization (mean / std of the observed history):

- ``ctx_const``: near-constant observed history (std < 1e-6 (1 + |mean|));
- ``fut_const``: near-constant future; ``ctx_zero_frac``: share of exact zeros in the history;
- ``z_max``: max |future - mean| / std (scale of the targets after normalization);
- ``naive_mase``: MAE of the last-value forecast / in-sample MAE of one-step differences (how hard
  the horizon is relative to the history: 0 = trivial, >> 1 = unforeseeable jumps);
- ``trivial``: future equal to the last observed value (|error| < 1e-9 everywhere);
- ``miss_frac``: share of unobserved history points.

Writes ``episodes.csv`` and ``summary.md`` (by config and by context-length bucket; for Tafsut
also component frequencies vs preset weights, NaN-fill fraction, fallbacks).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource

BUCKETS = [(1, 64, "≤64"), (65, 512, "65-512"), (513, 10**9, ">512")]


def measure(args) -> list[dict]:
    path, lo, hi = args
    src = SyntheticEpisodeSource(load_config(path))
    rows = []
    for i in range(lo, hi):
        ep = src.episode(i)
        L = ep.context_length
        y = ep.values[0].astype(np.float64)
        obs = ep.observed_mask[0, :L]
        h, f = y[:L][obs], y[L:]
        mu, sd = h.mean(), h.std()
        last = h[-1]
        d = np.abs(np.diff(h))
        scale = d.mean() if len(d) and d.mean() > 0 else np.nan
        err = np.abs(f - last)
        lp = ep.meta.get("latent_parameters") or {}
        rows.append({
            "config": Path(path).stem, "family": ep.meta.get("family"), "kind": str(ep.meta.get("kind")),
            "component": lp.get("component", ""), "L": L, "H": len(f),
            "ctx_const": float(sd < 1e-6 * (1 + abs(mu))), "fut_const": float(f.std() < 1e-6 * (1 + abs(f.mean()))),
            "ctx_zero_frac": float((h == 0).mean()), "z_max": float(np.abs(f - mu).max() / max(sd, 1e-8)),
            "naive_mase": float(err.mean() / scale) if np.isfinite(scale) else np.nan,
            "trivial": float(err.max() < 1e-9), "miss_frac": float(1 - obs.mean()),
            "nan_filled": float(lp.get("nan_filled_fraction", np.nan)) if "nan_filled_fraction" in lp else np.nan,
            "fallbacks": len(lp.get("component_fallbacks", []) or []),
        })
    return rows


def q(v, p):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return float(np.quantile(v, p)) if len(v) else float("nan")


def summarize(rows: list[dict]) -> list[str]:
    out = ["| group | n | ctx const | fut const | trivial | ctx zeros (mean) | z_max p50 / p99 | naive MASE p50 / p90 / >10 | history missing |",
           "|---|---:|---:|---:|---:|---:|---|---|---:|"]
    def line(name, rs):
        if not rs:
            return
        m = lambda k: np.nanmean([r[k] for r in rs])
        nm = [r["naive_mase"] for r in rs]
        out.append(f"| {name} | {len(rs)} | {m('ctx_const'):.1%} | {m('fut_const'):.1%} | {m('trivial'):.1%} | "
                   f"{m('ctx_zero_frac'):.1%} | {q([r['z_max'] for r in rs], .5):.1f} / {q([r['z_max'] for r in rs], .99):.0f} | "
                   f"{q(nm, .5):.2f} / {q(nm, .9):.2f} / {np.nanmean([x > 10 for x in nm if np.isfinite(x)]):.1%} | {m('miss_frac'):.1%} |")
    for c in dict.fromkeys(r["config"] for r in rows):
        rc = [r for r in rows if r["config"] == c]
        line(f"**{c}**", rc)
        for lo, hi, lab in BUCKETS:
            line(f"{c} L {lab}", [r for r in rc if lo <= r["L"] <= hi])
        for fam in sorted({r["family"] for r in rc}):
            if fam in ("tafsut", "cauker"):
                line(f"{c} [{fam} only]", [r for r in rc if r["family"] == fam])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="reports/research/08_synthetic_generators/tafsut_audit")
    args = ap.parse_args()
    step = max(args.n // args.workers, 1)
    tasks = [(c, k, min(k + step, args.n)) for c in args.configs for k in range(0, args.n, step)]
    with Pool(args.workers) as p:
        rows = [r for part in p.map(measure, tasks) for r in part]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Training-episode audit", "", f"{args.n} episodes per config (training path, seed of the config).", ""]
    md += summarize(rows)
    taf = [r for r in rows if r["family"] == "tafsut"]
    if taf:
        from tsfm.data.generators.tafsut import TafsutGenerator
        g = TafsutGenerator()
        pw = dict(zip(g.names, g.p))
        cnt = Counter(r["component"] for r in taf)
        n = len(taf)
        md += ["", "## Tafsut components: empirical frequency vs preset weight", "",
               f"NaN-filled share of points: mean {np.nanmean([r['nan_filled'] for r in taf]):.2%}; "
               f"episodes with a component fallback: {np.mean([r['fallbacks'] > 0 for r in taf]):.2%}.", "",
               "| component | preset weight | empirical | ctx const | trivial | naive MASE p50 | >10 | ctx zeros |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, w in sorted(pw.items(), key=lambda kv: -kv[1]):
            rs = [r for r in taf if r["component"] == name]
            if not rs:
                md.append(f"| {name} | {w:.3f} | 0 | | | | | |")
                continue
            nm = [r["naive_mase"] for r in rs]
            md.append(f"| {name} | {w:.3f} | {cnt[name] / n:.3f} | {np.mean([r['ctx_const'] for r in rs]):.0%} | "
                      f"{np.mean([r['trivial'] for r in rs]):.0%} | {q(nm, .5):.2f} | "
                      f"{np.nanmean([x > 10 for x in nm if np.isfinite(x)]):.0%} | {np.mean([r['ctx_zero_frac'] for r in rs]):.0%} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
