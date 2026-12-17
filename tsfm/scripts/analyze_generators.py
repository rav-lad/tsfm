"""Synthetic data quality: compare generator backends on statistical features (CPU only).

    python scripts/analyze_generators.py --out reports/research/08_synthetic_generators/data_quality \
        --n 1500 --workers 6

For every backend (a training config, or a single family of it) it draws ``--n`` series of a
fixed geometry (context ``--context`` + horizon ``--horizon``) from the *training* pipeline
(same episode source, augmentations included; missingness is a mask and is ignored here),
on a split never used for training (``debug``). Per series it computes:

- autocorrelation: acf1, sum of squared ACF lags 1-10 (acf10), |PACF| lags 2-5 (pacf2_5);
- spectrum: normalized spectral entropy of the periodogram, forecastability = 1 - entropy;
  the mean log-PSD per backend is also plotted;
- decomposition (dominant period from the ACF, moving-average trend, phase means):
  trend strength and seasonal strength (Wang, Smith & Hyndman 2006);
- stationarity: ADF p-value (statsmodels, fixed lag 8);
- intermittency: fraction of exact zeros, fraction of steps repeating the previous value;
- heavy tails: excess kurtosis of first differences;
- volatility clustering: lag-1 autocorrelation of squared demeaned differences;
- structural breaks: jump ratio max|d| / (1.4826 MAD(d)) and |log| std ratio of the
  differences between halves;
- nonlinearity: relative SSE reduction of AR(5) + squares/cross terms over linear AR(5);
- predictability on the horizon: MAE of AR(10) (least squares on the context) and of the
  seasonal naive, both divided by the naive MAE;
- pathologies: near-constant context, max/std > 50, values > 1e6, NaN-filled fraction (Tafsut).

Redundancy: fraction of series whose nearest neighbour (z-normalized, resampled to 128 points,
within the same backend) has a correlation > 0.99. Throughput: series / s of one process at
three geometries. Outputs: features.csv (one row per series), summary.json / summary.md
(medians, fractions, throughput), and PNG figures. Nothing here looks at benchmark data.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = {  # name -> (config, family restriction)
    "baseline": ("configs/train_v6.yaml", None),
    "tafsut": ("configs/train_gen_e1_tafsut.yaml", None),
    "cauker": ("configs/train_gen_e2_cauker.yaml", None),
}
COLORS = {"baseline": "#257de0", "tafsut": "#f47230", "cauker": "#00b894"}
FEATURES = ("acf1", "acf10", "pacf2_5", "spectral_entropy", "trend_strength", "seasonal_strength", "adf_p",
            "zero_frac", "repeat_frac", "diff_kurtosis", "arch_acf1", "jump_ratio", "var_break", "nonlinearity",
            "ar_rel_mae", "snaive_rel_mae")


def _source(cfg_path: str, context: int, horizon: int) -> SyntheticEpisodeSource:
    cfg = copy.deepcopy(load_config(ROOT / cfg_path))
    cfg["sequence"] = {**cfg["sequence"], "context_lengths": {context: 1.0}, "horizons": {horizon: 1.0}}
    return SyntheticEpisodeSource(cfg, split="debug")


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[: nlags + 1]
    return r / r[0] if r[0] > 0 else np.zeros(nlags + 1)


def pacf_from_acf(r: np.ndarray, k: int) -> np.ndarray:
    """Durbin-Levinson."""
    out, phi = [], np.zeros(0)
    v = 1.0
    for m in range(1, k + 1):
        a = (r[m] - (phi @ r[1:m][::-1] if m > 1 else 0.0)) / v if v > 1e-12 else 0.0
        phi = np.r_[phi - a * phi[::-1], a]
        v *= max(1 - a * a, 1e-12)
        out.append(a)
    return np.array(out)


def dominant_period(r: np.ndarray, n: int) -> int:
    """First ACF peak above 0.2 between lags 2 and n/3 (else 0 = no season)."""
    hi = min(len(r) - 2, n // 3)
    for lag in range(2, hi):
        if r[lag] > 0.2 and r[lag] >= r[lag - 1] and r[lag] >= r[lag + 1]:
            return lag
    return 0


def _ma(x: np.ndarray, w: int) -> np.ndarray:
    w = max(3, w | 1)
    pad = np.r_[np.full(w // 2, x[0]), x, np.full(w // 2, x[-1])]
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def _lagmat(x: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([x[p - k - 1 : len(x) - k - 1] for k in range(p)])
    return X, x[p:]


def _sse(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def features(values: np.ndarray, L: int) -> dict:
    from statsmodels.tsa.stattools import adfuller

    y = values.astype(np.float64)
    ctx, fut = y[:L], y[L:]
    s = ctx.std()
    out: dict = {"constant": bool(s <= 1e-8 * (1 + abs(ctx.mean())))}
    out["max_over_std"] = float(np.abs(ctx - ctx.mean()).max() / s) if s > 0 else 0.0
    out["huge"] = bool(np.abs(y).max() > 1e6)
    if out["constant"]:
        return out
    z = (ctx - ctx.mean()) / s
    r = acf(z, 60)
    out["acf1"] = float(r[1])
    out["acf10"] = float((r[1:11] ** 2).sum())
    out["pacf2_5"] = float(np.abs(pacf_from_acf(r, 5)[1:]).mean())
    pg = np.abs(np.fft.rfft(z))[1:] ** 2
    p = pg / pg.sum() if pg.sum() > 0 else np.ones_like(pg) / len(pg)
    out["spectral_entropy"] = float(-(p * np.log(p + 1e-300)).sum() / math.log(len(p)))
    period = dominant_period(acf(z, L // 2), L)
    out["period"] = period
    trend = _ma(z, period if period else 13)
    detr = z - trend
    if period:
        phase = np.arange(L) % period
        season = (np.bincount(phase, detr) / np.bincount(phase))[phase]
    else:
        season = np.zeros(L)
    rem = detr - season
    vr = rem.var()
    out["trend_strength"] = float(max(0.0, 1 - vr / max((trend + rem).var(), 1e-12)))
    out["seasonal_strength"] = float(max(0.0, 1 - vr / max((season + rem).var(), 1e-12))) if period else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["adf_p"] = float(adfuller(z, maxlag=8, autolag=None, regression="c")[1])
        except Exception:
            out["adf_p"] = float("nan")
    d = np.diff(ctx)
    out["zero_frac"] = float((ctx == 0).mean())
    out["repeat_frac"] = float((d == 0).mean())
    sd = d.std()
    if sd > 0:
        dz = (d - d.mean()) / sd
        out["diff_kurtosis"] = float((dz**4).mean() - 3)
        out["arch_acf1"] = float(acf(dz**2, 1)[1])
        mad = 1.4826 * np.median(np.abs(d - np.median(d)))
        out["jump_ratio"] = float(np.abs(d - np.median(d)).max() / mad) if mad > 0 else float("inf")
        h = len(d) // 2
        a, b = d[:h].std(), d[h:].std()
        out["var_break"] = float(abs(math.log((a + 1e-12) / (b + 1e-12))))
    X, t = _lagmat(z, 5)
    sse_lin = _sse(X, t)
    Xn = np.column_stack([X, X**2, X[:, 0] * X[:, 1], X[:, 0] * X[:, 2]])
    out["nonlinearity"] = float(1 - _sse(Xn, t) / sse_lin) if sse_lin > 1e-12 else 0.0
    # predictability of the horizon from the context
    naive = np.abs(fut - ctx[-1]).mean()
    if naive > 1e-12:
        X10, t10 = _lagmat(ctx, 10)
        A = np.column_stack([np.ones(len(t10)), X10])
        beta, *_ = np.linalg.lstsq(A, t10, rcond=None)
        hist = list(ctx[-10:])
        preds = []
        for _ in range(len(fut)):
            nxt = beta[0] + beta[1:] @ np.array(hist[::-1][:10])
            nxt = float(np.clip(nxt, ctx.min() - 3 * s, ctx.max() + 3 * s))
            preds.append(nxt)
            hist.append(nxt)
        out["ar_rel_mae"] = float(np.abs(fut - np.array(preds)).mean() / naive)
        m = period if period else 1
        sn = ctx[-m:][np.arange(len(fut)) % m]
        out["snaive_rel_mae"] = float(np.abs(fut - sn).mean() / naive)
    return out


def _work(args) -> list[dict]:
    name, cfg_path, family, L, H, ids = args
    src = _source(cfg_path, L, H)
    rows = []
    for i in ids:
        ep = src.episode(int(i), family=family)
        v = ep.values[0]
        f = features(v, L)
        lp = ep.meta.get("latent_parameters", {})
        f.update(backend=name, sample_id=int(i), family=ep.meta.get("family"), kind=str(ep.meta.get("kind"))[:60],
                 nan_filled=float(lp.get("nan_filled_fraction", 0.0)) if isinstance(lp, dict) else 0.0)
        rows.append((f, v))
    return rows


def throughput(cfg_path: str, family: str | None, geometries, n: int = 60) -> dict:
    out = {}
    for L, H in geometries:
        src = _source(cfg_path, L, H)
        src.episode(10**6, family=family)  # warm-up (imports, caches)
        t = time.perf_counter()
        for i in range(n):
            src.episode(10**6 + 1 + i, family=family)
        out[f"{L}+{H}"] = n / (time.perf_counter() - t)
    return out


def redundancy(series: list[np.ndarray], thr: float = 0.99) -> float:
    Z = []
    for v in series:
        r = np.interp(np.linspace(0, len(v) - 1, 128), np.arange(len(v)), v)
        s = r.std()
        Z.append((r - r.mean()) / s if s > 0 else np.zeros(128))
    Z = np.array(Z) / math.sqrt(128)
    C = Z @ Z.T
    np.fill_diagonal(C, -1)
    return float((C.max(axis=1) > thr).mean())


def plots(out: Path, rows: list[dict], samples: dict[str, list[np.ndarray]], L: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "text.color": "#191919"})
    names = list(samples)
    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    for ax, feat in zip(axes.flat, FEATURES):
        vals = {n: np.array([r.get(feat, np.nan) for r in rows if r["backend"] == n], float) for n in names}
        allv = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
        if not allv.size:
            continue
        lo, hi = np.quantile(allv, [0.01, 0.99])
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 40)
        for n in names:
            v = vals[n][np.isfinite(vals[n])]
            ax.hist(np.clip(v, lo, hi), bins=bins, histtype="step", linewidth=2, color=COLORS.get(n), label=n,
                    density=True)
        ax.set_title(feat)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Feature distributions per generator (density; 1-99 % range, clipped)")
    fig.tight_layout()
    fig.savefig(out / "features.png", dpi=110)
    plt.close(fig)

    k = 8
    fig, axes = plt.subplots(k, len(names), figsize=(5 * len(names), 1.4 * k), sharex=True)
    for j, n in enumerate(names):
        for i in range(k):
            ax = axes[i, j]
            v = samples[n][i]
            ax.plot(v, color=COLORS.get(n), linewidth=1)
            ax.axvline(L, color="#999999", linewidth=0.8, linestyle="--")
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{n} (dashed: forecast origin)")
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for n in names:
        S = np.array([np.abs(np.fft.rfft((v[:L] - v[:L].mean()) / (v[:L].std() + 1e-12)))[1:] ** 2 for v in samples[n]])
        f = np.fft.rfftfreq(L)[1:]
        axes[0].loglog(f, np.exp(np.log(S + 1e-12).mean(axis=0)), color=COLORS.get(n), linewidth=2, label=n)
        R = np.array([acf((v[:L] - v[:L].mean()) / (v[:L].std() + 1e-12), 100) for v in samples[n] if v[:L].std() > 0])
        axes[1].plot(np.median(R, axis=0), color=COLORS.get(n), linewidth=2, label=n)
    axes[0].set(title="Geometric-mean periodogram of the context", xlabel="frequency (cycles / step)")
    axes[1].set(title="Median ACF of the context", xlabel="lag")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "spectrum_acf.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--backends", nargs="*", default=list(BACKENDS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    L, H = args.context, args.horizon

    tasks = []
    for name in args.backends:
        cfg_path, fam = BACKENDS[name]
        for chunk in np.array_split(np.arange(args.n), args.workers * 2):
            tasks.append((name, cfg_path, fam, L, H, chunk.tolist()))
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        results = pool.map(_work, tasks)
    rows, series = [], {n: [] for n in args.backends}
    for res in results:
        for f, v in res:
            rows.append(f)
            series[f["backend"]].append(v)
    print(f"features of {len(rows)} series in {time.perf_counter() - t0:.0f}s")

    import csv

    keys = sorted({k for r in rows for k in r})
    with open(out / "features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary: dict = {"geometry": {"context": L, "horizon": H}, "n_per_backend": args.n, "backends": {}}
    for name in args.backends:
        R = [r for r in rows if r["backend"] == name]
        nc = [r for r in R if not r["constant"]]
        med = {f: float(np.nanmedian([r.get(f, np.nan) for r in nc])) for f in FEATURES}
        q = {f: [float(x) for x in np.nanquantile([r.get(f, np.nan) for r in nc], [0.1, 0.9])] for f in FEATURES}
        frac = {
            "constant_context": float(np.mean([r["constant"] for r in R])),
            "max_over_std_gt_50": float(np.mean([r["max_over_std"] > 50 for r in R])),
            "abs_gt_1e6": float(np.mean([r["huge"] for r in R])),
            "stationary_adf_p_lt_0.05": float(np.nanmean([r.get("adf_p", np.nan) < 0.05 for r in nc])),
            "seasonal_period_found": float(np.mean([r.get("period", 0) > 0 for r in nc])),
            "intermittent_zero_frac_gt_0.3": float(np.mean([r.get("zero_frac", 0) > 0.3 for r in nc])),
            "heavy_tail_kurtosis_gt_5": float(np.nanmean([r.get("diff_kurtosis", np.nan) > 5 for r in nc])),
            "vol_clustering_arch_gt_0.2": float(np.nanmean([r.get("arch_acf1", np.nan) > 0.2 for r in nc])),
            "jump_ratio_gt_10": float(np.nanmean([r.get("jump_ratio", np.nan) > 10 for r in nc])),
            "nonlinear_gain_gt_0.1": float(np.nanmean([r.get("nonlinearity", np.nan) > 0.1 for r in nc])),
            "ar_beats_naive": float(np.nanmean([r.get("ar_rel_mae", np.nan) < 1 for r in nc])),
            "nan_filled_any": float(np.mean([r.get("nan_filled", 0) > 0 for r in R])),
            "near_duplicate_nn_corr_gt_0.99": redundancy(series[name]),
        }
        cfg_path, fam = BACKENDS[name]
        tp = throughput(cfg_path, fam, [(128, 48), (512, 192), (2048, 1024)])
        fams: dict = {}
        for r in R:
            fams[r["family"]] = fams.get(r["family"], 0) + 1
        summary["backends"][name] = {"median": med, "q10_q90": q, "fractions": frac,
                                     "throughput_series_per_s_one_process": tp,
                                     "families": {k: v / len(R) for k, v in sorted(fams.items())}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    names = args.backends
    md = [f"# Synthetic data quality — context {L}, horizon {H}, {args.n} series per backend", "",
          "Medians over non-constant series (10th-90th percentiles in brackets).", "",
          "| feature | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for f in FEATURES:
        md.append(f"| {f} | " + " | ".join(
            f"{summary['backends'][n]['median'][f]:.3f} [{summary['backends'][n]['q10_q90'][f][0]:.2f}, "
            f"{summary['backends'][n]['q10_q90'][f][1]:.2f}]" for n in names) + " |")
    md += ["", "| fraction of series | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for k in summary["backends"][names[0]]["fractions"]:
        md.append(f"| {k} | " + " | ".join(f"{summary['backends'][n]['fractions'][k]:.3f}" for n in names) + " |")
    md += ["", "| throughput (series / s, one process) | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for g in summary["backends"][names[0]]["throughput_series_per_s_one_process"]:
        md.append(f"| {g} | " + " | ".join(
            f"{summary['backends'][n]['throughput_series_per_s_one_process'][g]:.0f}" for n in names) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plots(out, rows, {n: series[n][:200] for n in names}, L)
    print("\n".join(md))


if __name__ == "__main__":
    main()
