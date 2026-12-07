"""Research 08: why does CauKer complement the baseline? Post-hoc analysis, no generator is tuned on it.

    python scripts/analyze_complementarity.py features   # cache features (generators + GIFT dev contexts)
    python scripts/analyze_complementarity.py report      # needs results_dev.json (summarize_research08.py)

1. Same features (``analyze_generators.features``: autocorrelation, spectrum, trend / seasonal strength,
   intermittency, tails, volatility clustering, breaks, nonlinearity) on
   - synthetic series of each generator variant: baseline (train_v6), CauKer (E4's settings) and each
     stage B CauKer ablation (CauKer records only), our G3 GP, Tafsut; context 256, horizon 96;
   - GIFT-Eval **dev** contexts (last 256 points of up to 30 windows per config; configs whose
     series are shorter are skipped, i.e. most M / Q / A configs).
2. Coverage: features are mapped to normal scores (pooled ranks); for each GIFT context, the distance
   to its nearest synthetic neighbour in each generator set. "Coverage gain" of the E4 mix for a
   config = median over its contexts of log(d_baseline / d_baseline∪cauker).
3. Report: Spearman correlation between per-config coverage gain and per-config forecast gain
   (log MASE E0 / E4, dev split), and gmean ratio of every run vs E0 by tercile of GIFT context
   characteristics (seasonal strength, trend strength, acf1, spectral entropy, nonlinearity) and by
   which synthetic set is nearest.
Writes ``complementarity/`` (features_*.csv, coverage.csv, report.md, plots).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_generators import features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/research/08_synthetic_generators/complementarity"
L, H, N_SYN, N_CTX = 256, 96, 1500, 30
SETS = {  # name -> (config, family restriction)
    "baseline": ("configs/train_v6.yaml", None),
    "cauker": ("configs/train_gen_e4_base_cauker.yaml", "cauker"),
    "cauker_noscm": ("configs/train_gen_b_noscm.yaml", "cauker"),
    "cauker_ks": ("configs/train_gen_b_ks.yaml", "cauker"),
    "cauker_nomean": ("configs/train_gen_b_nomean.yaml", "cauker"),
    "cauker_nocomp": ("configs/train_gen_b_nocomp.yaml", "cauker"),
    "cauker_linear": ("configs/train_gen_b_linear.yaml", "cauker"),
    "g3_gp": ("configs/train_v6.yaml", "gaussian_process"),
    "tafsut": ("configs/train_gen_e1_tafsut.yaml", None),
}
COV = ("acf1", "acf10", "pacf2_5", "spectral_entropy", "trend_strength", "seasonal_strength", "zero_frac",
       "repeat_frac", "diff_kurtosis", "arch_acf1", "jump_ratio", "var_break", "nonlinearity")
GROUP_FEATURES = ("seasonal_strength", "trend_strength", "acf1", "spectral_entropy", "nonlinearity")


def _syn(args):
    from tsfm.data.config import deep_merge, load_config
    from tsfm.data.dataset import SyntheticEpisodeSource

    name, cfg, fam, ids = args
    c = deep_merge(load_config(ROOT / cfg), {"sequence": {"context_lengths": {str(L): 1.0}, "horizons": {str(H): 1.0}},
                                              "missingness": {"complete": 1.0}, "augmentations": {"probability_any": 0.0}})
    src = SyntheticEpisodeSource(c, split="debug")
    rows = []
    for i in ids:
        ep = src.episode(int(i), family=fam)
        f = features(ep.values[0], L)
        f.update(set=name, kind=str(ep.meta.get("kind"))[:40])
        rows.append(f)
    return rows


def _gift(args):
    from tsfm.benchmarks.gift_eval import all_configs, load_task

    keys = set(args)
    rows = []
    for cfg in all_configs():
        if cfg.config_name not in keys:
            continue
        task = load_task(ROOT / "data/gift_eval", cfg, split="dev")
        n = len(task.contexts)
        if n == 0:
            continue
        idx = np.unique(np.linspace(0, n - 1, min(N_CTX, n)).astype(int))
        for i in idx:
            ctx = np.asarray(task.contexts[i], dtype=np.float64)
            ctx = ctx[np.isfinite(ctx)] if ctx.ndim == 1 else ctx
            if ctx.ndim != 1 or len(ctx) < L:
                continue
            lab = np.asarray(task.labels[i], dtype=np.float64).ravel()[:H]
            lab = np.where(np.isfinite(lab), lab, ctx[-1])
            f = features(np.r_[ctx[-L:], lab], L)
            f.update(set="gift", config=cfg.config_name)
            rows.append(f)
    return rows


def write(rows, path):
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_features():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(np.arange(N_SYN), 3)
    tasks = [(n, c, f, ids) for n, (c, f) in SETS.items() for ids in chunks]
    from tsfm.benchmarks.gift_eval import all_configs
    names = [c.config_name for c in all_configs()]
    gtasks = [names[k::6] for k in range(6)]
    with Pool(6) as p:
        syn = [r for part in p.map(_syn, tasks) for r in part]
        gift = [r for part in p.map(_gift, gtasks) for r in part]
    write(syn, OUT / "features_synthetic.csv")
    write(gift, OUT / "features_gift_dev.csv")
    print(f"{len(syn)} synthetic, {len(gift)} GIFT contexts ({len({r['config'] for r in gift})} configs)")


def _matrix(rows):
    X = np.array([[float(r.get(k) or "nan") for k in COV] for r in rows], dtype=float)
    X[:, COV.index("jump_ratio")] = np.log1p(np.clip(X[:, COV.index("jump_ratio")], 0, 1e6))
    X[:, COV.index("diff_kurtosis")] = np.arcsinh(X[:, COV.index("diff_kurtosis")])
    return X


def _normal_scores(X):
    from scipy.stats import norm, rankdata
    Z = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j].copy()
        ok = np.isfinite(col)
        r = rankdata(col[ok]) / (ok.sum() + 1)
        Z[ok, j] = norm.ppf(r)
        Z[~ok, j] = 0.0
    return Z


def cmd_report():
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr

    syn = [r for r in read(OUT / "features_synthetic.csv") if r.get("constant") != "True"]
    gift = [r for r in read(OUT / "features_gift_dev.csv") if r.get("constant") != "True"]
    Z = _normal_scores(np.vstack([_matrix(syn), _matrix(gift)]))
    Zs, Zg = Z[: len(syn)], Z[len(syn):]
    sets = np.array([r["set"] for r in syn])
    d = {s: cKDTree(Zs[sets == s]).query(Zg, k=1)[0] for s in SETS}
    d["mix_e4"] = np.minimum(d["baseline"], d["cauker"])
    cfgs = np.array([r["config"] for r in gift])

    res = json.loads((OUT.parent / "results_dev.json").read_text())["runs"]
    gift_csv = {}
    for run in res:
        with open(OUT.parent / "gift" / f"{run}_dev.csv", encoding="utf-8") as f:
            gift_csv[run] = {r["dataset"]: float(r["MASE"]) / float(r["snaive_MASE"]) for r in csv.DictReader(f)
                             if float(r["snaive_MASE"]) > 0 and math.isfinite(float(r["MASE"]))}
    base = gift_csv["e0"]

    md = ["# Complementarity analysis (post hoc; GIFT dev contexts; nothing is tuned on it)", "",
          f"{len(syn)} synthetic series ({N_SYN} per set, context {L}), {len(gift)} GIFT dev contexts from "
          f"{len(set(cfgs))} configs with ≥ {L} history points (short M / Q / A configs excluded).", "",
          "## 1. Distance from GIFT dev contexts to the nearest synthetic series (normal-score feature space)", "",
          "| set | median NN distance | share of GIFT contexts nearest to this set (baseline vs CauKer only) |", "|---|---:|---:|"]
    nearest_c = d["cauker"] < d["baseline"]
    for s in list(SETS) + ["mix_e4"]:
        share = f"{nearest_c.mean():.0%}" if s == "cauker" else (f"{1 - nearest_c.mean():.0%}" if s == "baseline" else "")
        md.append(f"| {s} | {np.median(d[s]):.2f} | {share} |")

    cov = []
    for c in sorted(set(cfgs)):
        m = cfgs == c
        g = float(np.median(np.log(d["baseline"][m] / d["mix_e4"][m])))
        fg = math.log(base[c] / gift_csv["e4"][c]) if c in base and c in gift_csv.get("e4", {}) else math.nan
        cov.append({"config": c, "coverage_gain": g, "share_nearest_cauker": float(nearest_c[m].mean()),
                    "forecast_gain_e4": fg, "n_contexts": int(m.sum())})
    write(cov, OUT / "coverage.csv")
    ok = [r for r in cov if math.isfinite(r["forecast_gain_e4"])]
    rho, p = spearmanr([r["coverage_gain"] for r in ok], [r["forecast_gain_e4"] for r in ok])
    rho2, p2 = spearmanr([r["share_nearest_cauker"] for r in ok], [r["forecast_gain_e4"] for r in ok])
    md += ["", "## 2. Does the coverage added by CauKer predict where E4 gains?", "",
           f"Per config (n = {len(ok)}): Spearman(coverage gain, log MASE E0/E4) = **{rho:.2f}** (p = {p:.3f}); "
           f"Spearman(share of contexts nearer to CauKer than to baseline, gain) = **{rho2:.2f}** (p = {p2:.3f}).", ""]
    half = np.median([r["share_nearest_cauker"] for r in ok])
    for lab, sel in (("configs mostly nearer to CauKer", [r for r in ok if r["share_nearest_cauker"] > half]),
                     ("configs mostly nearer to baseline", [r for r in ok if r["share_nearest_cauker"] <= half])):
        md.append(f"- {lab} (n = {len(sel)}): E4 / E0 = {math.exp(-np.mean([r['forecast_gain_e4'] for r in sel])):.3f}")

    # per-config GIFT characteristics (median over contexts) -> terciles -> gmean ratios of every run
    feats = {c: {k: float(np.nanmedian([float(r.get(k) or 'nan') for r, cc in zip(gift, cfgs) if cc == c]))
                 for k in GROUP_FEATURES} for c in set(cfgs)}
    runs = [r for r in res if r != "e0"]
    md += ["", "## 3. rel. MASE ratio vs E0 by GIFT context characteristic (terciles over configs, dev)", "",
           "| characteristic | tercile | n | " + " | ".join(runs) + " |", "|---|---|---:|" + "---:|" * len(runs)]
    for k in GROUP_FEATURES:
        vals = np.array([feats[c][k] for c in feats])
        t1, t2 = np.nanquantile(vals, [1 / 3, 2 / 3])
        for lab, lo, hi in (("low", -np.inf, t1), ("mid", t1, t2), ("high", t2, np.inf)):
            sel = [c for c in feats if lo < feats[c][k] <= hi or (lab == "low" and feats[c][k] == lo)]
            cells = []
            for run in runs:
                v = [math.log(gift_csv[run][c] / base[c]) for c in sel if c in gift_csv[run] and c in base]
                cells.append(f"{math.exp(np.mean(v)):.3f}" if v else "")
            md.append(f"| {k} | {lab} (≤ {hi:.2f}) | {len(sel)} | " + " | ".join(cells) + " |")

    # feature profile of the GIFT contexts nearer to CauKer vs nearer to baseline
    md += ["", "## 4. What do the GIFT contexts that CauKer covers better look like? (medians)", "",
           "| feature | nearer to CauKer | nearer to baseline | baseline synthetic | CauKer synthetic |", "|---|---:|---:|---:|---:|"]
    G = _matrix(gift)
    S = _matrix(syn)
    for j, k in enumerate(COV):
        md.append(f"| {k} | {np.nanmedian(G[nearest_c, j]):.3f} | {np.nanmedian(G[~nearest_c, j]):.3f} | "
                  f"{np.nanmedian(S[sets == 'baseline', j]):.3f} | {np.nanmedian(S[sets == 'cauker', j]):.3f} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    {"features": cmd_features, "report": cmd_report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
