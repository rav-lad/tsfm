"""Cycle 15, step 1b: does the auxiliary history carry predictive information the target's own
history lacks? A cheap, model-free probe on the dev split (test labels never read).

    python scripts/c15_probe.py [--per-config 40]   # -> reports/research/15_covariates/probe.{md,json}

For each covered config, up to ``--per-config`` dev instances (evenly spaced, deterministic). On each
instance, using only its context (last 4096 points, B's max context), three in-context ridge models
forecast the dev window directly (multi-output, all pl steps):

- ``own``:     the last p_y target values;
- ``aux``:     + the last p_a values of every auxiliary channel (other target channels of the same
               record and past_feat_dynamic_real), cut at the same origin;
- ``select``:  inner-holdout choice between ``own`` and ``own`` + one auxiliary channel (the 4 channels
               most correlated with the target in first differences over the window are candidates);
               a usable-information estimate that does not pay for irrelevant channels;
- ``shifted``: as ``aux`` but each auxiliary channel circularly shifted by a random offset in
               [20 %, 80 %] of the window: same marginal dynamics and feature count, alignment with the
               target broken (null control for the extra features).

Each channel is standardized on the window (observed values), missing values forward-filled.
lambda: grid, chosen on a time-ordered holdout (last 20 % of the training rows, a gap of pl rows),
then refit on all rows. Score: MAE on the dev window. Per config: geometric mean over instances of
MAE(aux) / MAE(own) and MAE(shifted) / MAE(own); MAE(own) / MAE(seasonal naive) shows the probe is a
sane forecaster. A linear in-context probe is neither an upper nor a lower bound for what a trained
network can extract; it only says whether aligned auxiliary lags add out-of-sample information.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c15_inventory import OUT, ROOT, dev_cuts, table  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from tsfm.benchmarks.gift_eval import _rows, all_configs, get_seasonality, last_value_imputation  # noqa: E402

MAXCTX, P_Y, P_A = 4096, 64, 16
LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)


def prep(x: np.ndarray) -> np.ndarray | None:
    x = last_value_imputation(x.astype(np.float64))
    s = x.std()
    return None if s < 1e-9 else (x - x.mean()) / s


def lagmat(chans: list[np.ndarray], lags: list[int], rows: np.ndarray) -> np.ndarray:
    """Features at origin t (exclusive): chans[k][t - lags[k] : t] for every row t."""
    cols = []
    for c, p in zip(chans, lags):
        idx = rows[:, None] - p + np.arange(p)[None, :]
        cols.append(c[idx])
    return np.concatenate(cols, 1)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    X1 = np.c_[X, np.ones(len(X))]
    A = X1.T @ X1
    A[np.diag_indices_from(A)] += lam * len(X)
    A[-1, -1] -= lam * len(X)  # no penalty on the intercept
    return np.linalg.solve(A, X1.T @ Y)


def ridge_predict(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.c_[X, np.ones(len(X))] @ W


def forecast(chans: list[np.ndarray], lags: list[int], pl: int, with_err: bool = False):
    """chans[0] = standardized target window; returns the standardized forecast of the next pl steps
    (and, with ``with_err``, the inner-holdout error of the chosen lambda)."""
    N, pmax = len(chans[0]), max(lags)
    rows = np.arange(pmax, N - pl + 1)
    if len(rows) < 40:
        return None
    Y = chans[0][rows[:, None] + np.arange(pl)[None, :]]
    X = lagmat(chans, lags, rows)
    n_tr = int(0.8 * len(rows)) - pl
    if n_tr >= 20:
        va = slice(int(0.8 * len(rows)), len(rows))
        err = [np.abs(ridge_predict(ridge_fit(X[:n_tr], Y[:n_tr], lam), X[va]) - Y[va]).mean() for lam in LAMBDAS]
        lam, best = LAMBDAS[int(np.argmin(err))], float(min(err))
    else:
        lam, best = 1.0, float("inf")
    W = ridge_fit(X, Y, lam)
    f = ridge_predict(W, lagmat(chans, lags, np.array([N])))[0]
    return (f, best) if with_err else f


def dcorr(a: np.ndarray, b: np.ndarray) -> float:
    da, db = np.diff(a), np.diff(b)
    s = da.std() * db.std()
    return 0.0 if s < 1e-12 else float(abs(np.mean((da - da.mean()) * (db - db.mean())) / s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-config", type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(15)
    t0 = time.time()
    res, cache = [], {}
    for cfg in all_configs():
        if cfg.name not in cache:
            t = table(cfg)
            tg = _rows(t.column("target").combine_chunks())
            pf = _rows(t.column("past_feat_dynamic_real").combine_chunks()) if "past_feat_dynamic_real" in t.schema.names else None
            cache = {cfg.name: (tg, pf, t.column("freq")[0].as_py())}  # one dataset in memory at a time
        tg, pf, freq = cache[cfg.name]
        multi = tg[0].ndim == 2
        if not multi and pf is None:
            continue
        pl, cuts = dev_cuts(cfg, [x.shape[-1] for x in tg], freq)
        m = get_seasonality(freq)
        n_ch = tg[0].shape[0] if multi else 1
        inst = [(r, d, c) for r, cs in enumerate(cuts) for c in cs for d in range(n_ch)]
        pick = np.unique(np.linspace(0, len(inst) - 1, min(a.per_config, len(inst))).round().astype(int))
        r_aux, r_shift, r_own_sn, r_sel, n_sel, used = [], [], [], [], 0, 0
        for i in pick:
            r, d, cut = inst[i]
            rec = tg[r] if multi else tg[r][None]
            lo = max(0, cut - MAXCTX)
            y_raw = rec[d, lo:cut].astype(np.float64)
            lab = rec[d, cut:cut + pl].astype(np.float64)
            aux_raw = [rec[k, lo:cut] for k in range(n_ch) if k != d] + ([] if pf is None else list(pf[r][:, lo:cut]))
            y_f = last_value_imputation(y_raw)
            mu, sd = y_f.mean(), y_f.std()
            ok = np.isfinite(lab)
            if sd < 1e-9 or not ok.any():
                continue
            y = (y_f - mu) / sd
            aux = [z for z in (prep(x) for x in aux_raw) if z is not None]
            N = len(y)
            p_y, p_a = min(P_Y, max(4, N // 8)), min(P_A, max(2, N // 16))
            fo = forecast([y], [p_y], pl, with_err=True)
            if fo is None or not aux:
                continue
            f_own, best_err = fo
            f_sel, chose = f_own, False
            for k in sorted(range(len(aux)), key=lambda k: -dcorr(y, aux[k]))[:4]:
                fk = forecast([y, aux[k]], [p_y, p_a], pl, with_err=True)
                if fk is not None and fk[1] < best_err:
                    f_sel, best_err, chose = fk[0], fk[1], True
            f_aux = forecast([y] + aux, [p_y] + [p_a] * len(aux), pl)
            sh = [np.roll(z, int(rng.integers(int(0.2 * N), int(0.8 * N) + 1))) for z in aux]
            f_sh = forecast([y] + sh, [p_y] + [p_a] * len(aux), pl)
            mae = lambda f: float(np.abs(f * sd + mu - lab)[ok].mean())  # noqa: E731
            sn_idx = np.arange(pl) % (m if m <= N else 1)
            sn = y_f[-(m if m <= N else 1):][sn_idx]
            e_own, e_aux, e_sh, e_sn = mae(f_own), mae(f_aux), mae(f_sh), float(np.abs(sn - lab)[ok].mean())
            if min(e_own, e_aux, e_sh, e_sn) <= 0:
                continue
            r_aux.append(np.log(e_aux / e_own))
            r_shift.append(np.log(e_sh / e_own))
            r_own_sn.append(np.log(e_own / e_sn))
            e_sel = mae(f_sel)
            r_sel.append(np.log(max(e_sel, 1e-12) / e_own))
            n_sel += chose
            used += 1
        if not used:
            res.append({"config": cfg.config_name, "instances": 0})
            continue
        g = lambda v: float(np.exp(np.mean(v)))  # noqa: E731
        boot = rng.integers(0, used, (2000, used))
        ra = np.array(r_aux)
        lo_hi = np.exp(np.percentile(ra[boot].mean(1), [2.5, 97.5]))
        res.append({"config": cfg.config_name, "instances": used, "n_aux": len(aux_raw), "pl": pl,
                    "aux_vs_own": g(r_aux), "aux_vs_own_ci": [float(lo_hi[0]), float(lo_hi[1])],
                    "shifted_vs_own": g(r_shift), "aux_vs_shifted": g(np.array(r_aux) - np.array(r_shift)),
                    "own_vs_snaive": g(r_own_sn), "share_better": float(np.mean(ra < 0)),
                    "select_vs_own": g(r_sel), "select_vs_own_ci": [float(x) for x in np.exp(np.percentile(np.array(r_sel)[boot].mean(1), [2.5, 97.5]))],
                    "select_share_aux": n_sel / used})
        print(f"{cfg.config_name:<36} n={used:<3} aux/own {g(r_aux):.3f} select/own {g(r_sel):.3f} shifted/own {g(r_shift):.3f} "
              f"own/sn {g(r_own_sn):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    ok = [r for r in res if r["instances"]]
    ds = {}
    for r in ok:
        ds.setdefault(r["config"].split("/")[0], []).append(r)
    agg = {"configs": len(ok),
           "gmean_aux_vs_own": float(np.exp(np.mean([np.log(r["aux_vs_own"]) for r in ok]))),
           "gmean_shifted_vs_own": float(np.exp(np.mean([np.log(r["shifted_vs_own"]) for r in ok]))),
           "gmean_aux_vs_shifted": float(np.exp(np.mean([np.log(r["aux_vs_shifted"]) for r in ok]))),
           "configs_aux_ci_below_1": sum(r["aux_vs_own_ci"][1] < 1 for r in ok),
           "configs_aux_ci_above_1": sum(r["aux_vs_own_ci"][0] > 1 for r in ok),
           "configs_aux_gain_10pct": sum(r["aux_vs_shifted"] <= 0.9 for r in ok),
           "gmean_select_vs_own": float(np.exp(np.mean([np.log(r["select_vs_own"]) for r in ok]))),
           "configs_select_ci_below_1": sum(r["select_vs_own_ci"][1] < 1 for r in ok),
           "configs_select_ci_above_1": sum(r["select_vs_own_ci"][0] > 1 for r in ok),
           "select_by_dataset": {k: float(np.exp(np.mean([np.log(r["select_vs_own"]) for r in v]))) for k, v in ds.items()},
           "by_dataset": {k: float(np.exp(np.mean([np.log(r["aux_vs_shifted"]) for r in v]))) for k, v in ds.items()},
           "seconds": time.time() - t0}
    (OUT / "probe.json").write_text(json.dumps({"summary": agg, "configs": res}, indent=1), encoding="utf-8")
    L = ["# Cycle 15 — predictive content of the auxiliary history (dev, model-free probe)", "",
         "Generated by `scripts/c15_probe.py`. In-context ridge per instance (last 4096 points), direct multi-step. "
         "Ratios are geometric means over instances of MAE on the dev window; < 1 = the first model is better. "
         "`aux / shifted` is the information effect net of the extra features (shifted = same channels, alignment "
         "broken). Not a model result and not a transfer estimate.", "",
         f"- configs probed: {agg['configs']}; geometric mean over configs: aux / own {agg['gmean_aux_vs_own']:.3f}, "
         f"shifted / own {agg['gmean_shifted_vs_own']:.3f}, **aux / shifted {agg['gmean_aux_vs_shifted']:.3f}**",
         f"- configs whose aux / own 95 % interval is below 1: {agg['configs_aux_ci_below_1']}; above 1: "
         f"{agg['configs_aux_ci_above_1']}; aux / shifted <= 0.90: {agg['configs_aux_gain_10pct']}",
         f"- **select / own {agg['gmean_select_vs_own']:.3f}** (inner-holdout choice of at most one auxiliary channel); "
         f"95 % interval below 1 in {agg['configs_select_ci_below_1']} configs, above 1 in {agg['configs_select_ci_above_1']}",
         "- by dataset (select / own): " + ", ".join(f"{k} {v:.3f}" for k, v in agg["select_by_dataset"].items()),
         "- by dataset (aux / shifted): " + ", ".join(f"{k} {v:.3f}" for k, v in agg["by_dataset"].items()), "",
         "| config | inst. | aux ch. | pl | own / snaive | aux / own [95 %] | shifted / own | aux / shifted | share better "
         "| select / own [95 %] | select used aux |",
         "|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|"]
    for r in ok:
        L.append(f"| {r['config']} | {r['instances']} | {r['n_aux']} | {r['pl']} | {r['own_vs_snaive']:.3f} | "
                 f"{r['aux_vs_own']:.3f} [{r['aux_vs_own_ci'][0]:.3f}, {r['aux_vs_own_ci'][1]:.3f}] | "
                 f"{r['shifted_vs_own']:.3f} | {r['aux_vs_shifted']:.3f} | {r['share_better']:.2f} | "
                 f"{r['select_vs_own']:.3f} [{r['select_vs_own_ci'][0]:.3f}, {r['select_vs_own_ci'][1]:.3f}] | {r['select_share_aux']:.2f} |")
    (OUT / "probe.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:11]))


if __name__ == "__main__":
    main()
