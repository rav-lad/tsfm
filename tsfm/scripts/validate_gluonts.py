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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["controlled", "windows", "preds"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", default=str(ROOT / "data/gift_eval"))
    ap.add_argument("--configs", nargs="*")
    a = ap.parse_args()
    if a.mode == "controlled":
        print(f"\nworst relative difference: {controlled():.1e}")
    elif a.mode == "windows":
        windows(a.root, a.configs)
    else:
        preds(a.root, *a.args)
