"""Cross-check our GIFT-Eval scorer against the official harness (gift-eval ``Dataset`` + GluonTS).

Runs in a separate venv with the GIFT-Eval stack (gluonts 0.15.1, numpy 1.26, the
``gift_eval`` package from github.com/SalesforceAIResearch/gift-eval)::

    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py controlled
    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py windows [--configs ...]
    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py preds <npz dir> <our csv>

- ``controlled``: small hand-built cases (NaN in context / labels, constant context, context
  shorter than the season, all-NaN label window, negative values, shuffled-looking quantiles)
  scored by both. Windows come from GluonTS ``split`` / ``generate_instances``.
- ``windows``: for every config, the official ``Dataset(...).test_data`` (same calls as the
  GIFT-Eval notebooks: ``to_univariate`` when target_dim > 1) against our ``load_task``: same
  instances, item ids, cut points, contexts and labels (NaN-aware); then a deterministic
  probabilistic forecast (Seasonal Naive median + Gaussian quantiles scaled by the seasonal
  differences) scored by both scorers on these windows.
- ``preds``: forecasts saved by ``scripts/eval_gift.py --save-preds`` re-scored by GluonTS on the
  official windows, compared with the MASE / WQL of our CSV.

GluonTS side, as in the GIFT-Eval notebooks: ``evaluate_forecasts(..., metrics=[MASE(),
MeanWeightedSumQuantileLoss(quantile_levels=0.1..0.9)], axis=None, mask_invalid_label=True,
allow_nan_forecast=False, seasonality=get_seasonality(freq))`` on ``QuantileForecast`` objects.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ours", ROOT / "src/tsfm/benchmarks/gift_eval.py")
ours = importlib.util.module_from_spec(spec)
sys.modules["ours"] = ours
spec.loader.exec_module(ours)  # numpy / pyarrow only: no torch needed

from gluonts.dataset.common import ListDataset  # noqa: E402
from gluonts.dataset.split import split  # noqa: E402
from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss  # noqa: E402
from gluonts.model.evaluation import evaluate_forecasts  # noqa: E402
from gluonts.model.forecast import QuantileForecast  # noqa: E402
from gluonts.time_feature import get_seasonality  # noqa: E402

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
METRICS = [MASE(), MeanWeightedSumQuantileLoss(quantile_levels=LEVELS)]


def gluonts_scores(test_data, quantiles: list[np.ndarray], seasonality: int) -> tuple[float, float]:
    """quantiles[i]: [pl, 9] forecast of instance i (same order as test_data)."""
    fcs = []
    for (inp, lab), q in zip(test_data, quantiles):
        start = lab["start"]
        fcs.append(QuantileForecast(np.asarray(q, np.float64).T, start_date=start,
                                    forecast_keys=[str(x) for x in LEVELS], item_id=inp.get("item_id")))
    df = evaluate_forecasts(fcs, test_data=test_data, metrics=METRICS, axis=None, mask_invalid_label=True,
                            allow_nan_forecast=False, seasonality=seasonality)
    return float(df["MASE[0.5]"].iloc[0]), float(df["mean_weighted_sum_quantile_loss"].iloc[0])


def our_scores(contexts, labels, quantiles, seasonality) -> tuple[float, float]:
    task = ours.GiftTask(None, "?", labels.shape[1], seasonality, 1, list(contexts), labels, [])
    q = np.stack(quantiles)
    s = ours.score(task, q[..., 4], q)
    return s["MASE"], s["WQL"]


def prob_snaive(context: np.ndarray, pl: int, m: int) -> np.ndarray:
    """Deterministic probabilistic forecast: seasonal naive median, Gaussian quantiles."""
    med = ours.seasonal_naive([context], pl, m)[0]
    x = ours.last_value_imputation(context)
    lag = m if m < len(x) else 1
    d = np.abs(x[lag:] - x[:-lag]) if len(x) > lag else np.array([1.0])
    s = float(np.mean(d)) or 1.0
    z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
    h = np.sqrt(1 + np.arange(pl) / max(m, 1))[:, None]
    return med[:, None] + s * h * z[None, :]


def compare(name: str, a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    dm, dw = abs(a[0] / b[0] - 1), abs(a[1] / b[1] - 1)
    print(f"{name:42s} MASE ours {a[0]:.6f} gluonts {b[0]:.6f} | WQL ours {a[1]:.6f} gluonts {b[1]:.6f}"
          f" | rel.diff {dm:.1e} / {dw:.1e}")
    return dm, dw


# ---------------------------------------------------------------------------------------------
def controlled() -> float:
    rng = np.random.default_rng(0)
    pl, m, windows = 12, 7, 2
    t = np.arange(200)
    base = 10 + np.sin(2 * np.pi * t / 7) + 0.3 * rng.standard_normal(200)
    cases = {
        "plain": [base],
        "negative values": [base - 30],
        "NaN in context": [np.where(rng.random(200) < 0.1, np.nan, base)],
        "NaN in labels": [np.r_[base[:-pl], np.where(rng.random(pl) < 0.5, np.nan, base[-pl:])]],
        "all-NaN last label window": [np.r_[base[:-pl], np.full(pl, np.nan)]],
        "constant context (zero denominator)": [np.r_[np.full(176, 5.0), base[176:]]],
        "short context (len < season)": [base[:pl * windows + 5]],
        "several series": [base, base * 3 + 1, np.where(rng.random(200) < 0.05, np.nan, base[::-1])],
    }
    worst = 0.0
    for name, series in cases.items():
        ds = ListDataset([{"start": pd.Period("2020-01-01", "D"), "target": s.astype(np.float32), "item_id": str(i)}
                          for i, s in enumerate(series)], freq="D")
        _, tmpl = split(ds, offset=-pl * windows)
        test = tmpl.generate_instances(prediction_length=pl, windows=windows, distance=pl)
        ctx = [np.asarray(i["target"], np.float64) for i in test.input]
        lab = np.stack([np.asarray(l["target"], np.float64) for l in test.label])
        # quantiles from a perturbed forecast so that every pinball term is exercised
        q = [prob_snaive(c, pl, m) + rng.normal(0, 0.5) for c in ctx]
        worst = max(worst, *compare(name, our_scores(ctx, lab, q, m), gluonts_scores(test, q, m)))
    return worst


# ---------------------------------------------------------------------------------------------
def official_task(cfg):
    from gift_eval.data import Dataset

    probe = Dataset(name=cfg.name, term=cfg.term, to_univariate=False)
    ds = Dataset(name=cfg.name, term=cfg.term, to_univariate=probe.target_dim > 1)
    return ds, ds.test_data, get_seasonality(ds.freq)


def windows(root: str, only: list[str] | None) -> None:
    worst = (0.0, 0.0)
    issues = 0
    rows = []
    for cfg in ours.all_configs():
        if only and not any(o in cfg.config_name for o in only):
            continue
        ds, test, m = official_task(cfg)
        task = ours.load_task(root, cfg, "test")
        inp = list(test.input)
        lab = list(test.label)
        n_off = len(inp)
        same_n = n_off == len(task.contexts)
        ids_off = [f"{i['item_id']}@{len(i['target'])}" for i in inp]
        same_ids = same_n and sorted(ids_off) == sorted(task.item_ids)
        order = {k: j for j, k in enumerate(task.item_ids)}
        ok_vals = same_ids
        if same_ids:
            for i, l, k in zip(inp, lab, ids_off):
                j = order[k]
                a, b = np.asarray(i["target"], np.float64), task.contexts[j].astype(np.float64)
                c, d = np.asarray(l["target"], np.float64), task.labels[j].astype(np.float64)
                if not (np.array_equal(a, b, equal_nan=True) and np.array_equal(c, d, equal_nan=True)):
                    ok_vals = False
                    break
        same_m = m == task.seasonality and ds.prediction_length == task.prediction_length
        if not (same_ids and ok_vals and same_m):
            issues += 1
            print(f"WINDOW MISMATCH {cfg.config_name}: n {n_off} vs {len(task.contexts)}, ids {same_ids}, "
                  f"values {ok_vals}, season/pl {same_m}")
            continue
        q_off = [prob_snaive(np.asarray(i["target"], np.float64), task.prediction_length, m) for i in inp]
        g = gluonts_scores(test, q_off, m)
        q_ours = [None] * len(inp)
        for k, q in zip(ids_off, q_off):
            q_ours[order[k]] = q
        o = our_scores(task.contexts, task.labels, q_ours, m)
        dm, dw = compare(cfg.config_name, o, g)
        worst = (max(worst[0], dm), max(worst[1], dw))
        rows.append({"config": cfg.config_name, "n": n_off, "ours_MASE": o[0], "gluonts_MASE": g[0],
                     "ours_WQL": o[1], "gluonts_WQL": g[1]})
    print(f"\n{len(rows)} configs compared, {issues} window mismatches; max rel. diff MASE {worst[0]:.1e}, "
          f"WQL {worst[1]:.1e}")


def preds(root: str, pred_dir: str, our_csv: str) -> None:
    with open(our_csv, encoding="utf-8") as f:
        mine = {r["dataset"]: r for r in csv.DictReader(f)}
    worst = (0.0, 0.0)
    n = 0
    for cfg in ours.all_configs():
        f = Path(pred_dir) / (cfg.config_name.replace("/", "__") + ".npz")
        if not f.exists():
            continue
        z = np.load(f)
        idx = {k: j for j, k in enumerate(z["ids"].tolist())}
        ds, test, m = official_task(cfg)
        qs = [z["quantiles"][idx[f"{i['item_id']}@{len(i['target'])}"]] for i in test.input]
        g = gluonts_scores(test, qs, m)
        o = (float(mine[cfg.config_name]["MASE"]), float(mine[cfg.config_name]["WQL"]))
        dm, dw = compare(cfg.config_name, o, g)
        worst = (max(worst[0], dm), max(worst[1], dw))
        n += 1
    print(f"\n{n} configs re-scored by GluonTS; max rel. diff MASE {worst[0]:.1e}, WQL {worst[1]:.1e}")


def _official_snaive() -> dict[str, dict[str, float]]:
    return ours.load_reference("Seasonal_Naive")


def _gluonts_snaive(test_data, m: int) -> tuple[float, float]:
    """GluonTS's own SeasonalNaivePredictor on the official windows (point forecast used as every
    quantile), to check the denominator of the leaderboard aggregate independently of our code."""
    from gluonts.model.seasonal_naive import SeasonalNaivePredictor

    inp = list(test_data.input)
    pl = len(next(iter(test_data.label))["target"])
    pred = SeasonalNaivePredictor(prediction_length=pl, season_length=m)
    qs = []
    for i in inp:
        fc = pred.predict_item(i)
        p = np.asarray(fc.mean, np.float64)
        qs.append(np.repeat(p[:, None], len(LEVELS), axis=1))
    return gluonts_scores(test_data, qs, m)


def preds_multi(root: str, sets: list[str], out_csv: str | None, only: list[str] | None = None) -> None:
    """Several saved forecast sets in one pass over the official datasets.

    ``sets``: ``name=<npz dir>=<our csv>``. For every config and set: GluonTS MASE / WQL on the
    official windows vs our CSV; saved ``point`` vs saved ``quantiles[..., 4]`` (our MASE scores the
    point, GluonTS MASE[0.5] the 0.5 quantile); share of crossing quantiles; the official
    Seasonal-Naive reference vs GluonTS's SeasonalNaivePredictor on the same windows. Then the
    97-config aggregate (geometric mean of score / Seasonal-Naive score) from our numbers and from
    GluonTS's, with the official denominator and with the recomputed one."""
    parsed = []
    for s in sets:
        name, d, c = s.split("=", 2)
        with open(c, encoding="utf-8") as f:
            parsed.append((name, Path(d), {r["dataset"]: r for r in csv.DictReader(f)}))
    ref = _official_snaive()
    rows = []
    worst = {n: [0.0, 0.0, 0.0] for n, _, _ in parsed}  # MASE, WQL, |point - q50|
    for cfg in ours.all_configs():
        if only and not any(o in cfg.config_name for o in only):
            continue
        ds, test, m = official_task(cfg)
        sn_g = _gluonts_snaive(test, m)
        r_ref = ref[cfg.config_name]
        print(f"{cfg.config_name:42s} SNaive MASE official {r_ref['MASE']:.6f} gluonts {sn_g[0]:.6f} | "
              f"WQL official {r_ref['WQL']:.6f} gluonts(point) {sn_g[1]:.6f}")
        keys = [f"{i['item_id']}@{len(i['target'])}" for i in test.input]
        for name, d, mine in parsed:
            z = np.load(d / (cfg.config_name.replace("/", "__") + ".npz"))
            idx = {k: j for j, k in enumerate(z["ids"].tolist())}
            if sorted(idx) != sorted(keys):
                raise SystemExit(f"{name} {cfg.config_name}: saved ids differ from the official windows")
            q = z["quantiles"].astype(np.float64)
            pt_gap = float(np.max(np.abs(z["point"].astype(np.float64) - q[..., 4])))
            cross = float(np.mean(np.diff(q, axis=-1) < 0))
            g = gluonts_scores(test, [q[idx[k]] for k in keys], m)
            o = (float(mine[cfg.config_name]["MASE"]), float(mine[cfg.config_name]["WQL"]))
            dm, dw = compare(f"  {name}", o, g)
            w = worst[name]
            w[0], w[1], w[2] = max(w[0], dm), max(w[1], dw), max(w[2], pt_gap)
            rows.append({"set": name, "config": cfg.config_name, "n": len(keys), "ours_MASE": o[0],
                         "gluonts_MASE": g[0], "ours_WQL": o[1], "gluonts_WQL": g[1],
                         "point_minus_q50_maxabs": pt_gap, "crossing_share": cross,
                         "snaive_official_MASE": r_ref["MASE"], "snaive_gluonts_MASE": sn_g[0],
                         "snaive_official_WQL": r_ref["WQL"], "snaive_gluonts_point_WQL": sn_g[1]})
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)

    def gm(v):
        return float(np.exp(np.mean(np.log(v))))

    print("\nPer set: max rel. diff per config, max |point - q50|, aggregate over configs")
    for name, _, _ in parsed:
        r = [x for x in rows if x["set"] == name]
        agg = {
            "ours/official": (gm([x["ours_MASE"] / x["snaive_official_MASE"] for x in r]),
                              gm([x["ours_WQL"] / x["snaive_official_WQL"] for x in r])),
            "gluonts/official": (gm([x["gluonts_MASE"] / x["snaive_official_MASE"] for x in r]),
                                 gm([x["gluonts_WQL"] / x["snaive_official_WQL"] for x in r])),
            "gluonts/gluonts-snaive": (gm([x["gluonts_MASE"] / x["snaive_gluonts_MASE"] for x in r]), float("nan")),
        }
        w = worst[name]
        print(f"{name}: {len(r)} configs | max rel. diff MASE {w[0]:.1e} WQL {w[1]:.1e} | max |point-q50| {w[2]:.1e}"
              f" | crossing quantiles {np.mean([x['crossing_share'] for x in r]):.2e}")
        for k, (a, b) in agg.items():
            print(f"    rel. MASE {a:.6f}  rel. WQL {b:.6f}   ({k})")
    sn = [x for x in rows if x["set"] == parsed[0][0]]
    d = [abs(x["snaive_gluonts_MASE"] / x["snaive_official_MASE"] - 1) for x in sn]
    print(f"\nSeasonal-Naive denominator: official vs GluonTS SeasonalNaivePredictor MASE, max rel. diff "
          f"{max(d):.1e}, configs > 1e-6: {sum(v > 1e-6 for v in d)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["controlled", "windows", "preds", "preds-multi"])
    ap.add_argument("--out-csv")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", default=str(ROOT / "data/gift_eval"))
    ap.add_argument("--configs", nargs="*")
    a = ap.parse_args()
    if a.mode == "controlled":
        print(f"\nworst relative difference: {controlled():.1e}")
    elif a.mode == "windows":
        windows(a.root, a.configs)
    elif a.mode == "preds":
        preds(a.root, *a.args)
    else:
        preds_multi(a.root, a.args, a.out_csv, a.configs)
