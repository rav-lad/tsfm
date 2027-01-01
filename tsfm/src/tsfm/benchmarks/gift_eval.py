"""GIFT-Eval benchmark (Aksu et al., 2024), re-implemented without gluonts.

The official harness (github.com/SalesforceAIResearch/gift-eval, Apache-2.0)
pins numpy 1.26 / gluonts 0.15. This module reproduces its protocol on our
stack, following ``src/gift_eval/data.py`` and ``notebooks/naive.ipynb`` at
commit 69c919e:

- 97 configurations = 55 short-term datasets + 21 datasets also in medium/long.
- ``prediction_length`` = base length of the frequency (``PRED_LENGTH_MAP``, M4
  has its own map) x 1 / 10 / 15 for short / medium / long.
- test windows: the last ``windows * prediction_length`` points, cut in
  non-overlapping rolling windows; ``windows = min(max(1, ceil(0.1 * min_len /
  pl)), 20)``, M4 uses one window.
- multivariate datasets are split into univariate series.
- MASE[0.5] (gluonts ``MASE``, ``axis=None``): mean over every valid label point
  of ``|y - yhat| / seasonal_error``; ``seasonal_error`` is the nan-mean of
  ``|y_t - y_{t-m}|`` over the whole context with ``m = get_seasonality(freq)``.
  gluonts works on masked arrays, so windows whose seasonal error is 0 or
  undefined (constant / all-missing context) are *masked out*, not infinite.
- ND[0.5] = sum |e| / sum |y|; WQL (the "CRPS" column) = mean over the
  quantiles 0.1..0.9 of 2 * sum pinball / sum |y|. A predictor returning
  ``(median, quantiles)`` gets the real WQL; for a point forecast every quantile
  equals the point, so WQL == ND (a degenerate, pessimistic CRPS).

Validated by reproducing the official Seasonal_Naive scores
(``benchmarks/gift_eval/reference/``).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

SHORT_DATASETS = (
    "m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T electricity/H "
    "electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital covid_deaths us_births/D "
    "us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W temperature_rain_with_missing "
    "kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D car_parts_with_missing restaurant "
    "hierarchical_sales/D hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
    "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W "
    "jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T bitbrains_fast_storage/H "
    "bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
).split()
MED_LONG_DATASETS = (
    "electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T "
    "LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T jena_weather/H "
    "bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application bizitobs_service bizitobs_l2c/5T "
    "bizitobs_l2c/H"
).split()
TERMS = {"short": 1, "medium": 10, "long": 15}

PRED_LENGTH_MAP = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
M4_PRED_LENGTH_MAP = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
TEST_SPLIT, MAX_WINDOW = 0.1, 20
# gluonts.time_feature.get_seasonality defaults
DEFAULT_SEASONALITIES = {"S": 3600, "T": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "B": 5, "Q": 4}
NEW_TO_OLD_FREQ = {"Y": "A", "h": "H", "min": "T", "s": "S", "us": "U"}
PRETTY_NAMES = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}
QUANTILES = np.arange(1, 10) / 10

REFERENCE_DIR = Path(__file__).parents[3] / "benchmarks" / "gift_eval" / "reference"

# contexts (list of 1D float arrays, NaN = missing), prediction_length, seasonality
#   -> point forecast [n, pl], or (median [n, pl], quantiles [n, pl, 9] at QUANTILES)
Predictor = Callable[[list[np.ndarray], int, int], "np.ndarray | tuple[np.ndarray, np.ndarray]"]


# ---------------------------------------------------------------------- frequency
def parse_freq(freq: str) -> tuple[int, str]:
    """``"15T" -> (15, "T")``, ``"W-SUN" -> (1, "W")``, ``"ME" -> (1, "M")``, ``"5min" -> (5, "T")``."""
    m = re.fullmatch(r"(\d*)([A-Za-z]+)(-.*)?", freq)
    if m is None:
        raise ValueError(f"cannot parse frequency {freq!r}")
    n = int(m.group(1) or 1)
    base = m.group(2)
    base = NEW_TO_OLD_FREQ.get(base, base)
    if len(base) >= 2 and base[-1] in "SE":  # MS / ME / QE / YE ... (gluonts norm_freq_str)
        base = base[:-1]
    return n, NEW_TO_OLD_FREQ.get(base, base)


def get_seasonality(freq: str) -> int:
    n, base = parse_freq(freq)
    season, rem = divmod(DEFAULT_SEASONALITIES.get(base, 1), n)
    return season if not rem else 1


# ---------------------------------------------------------------------- data
def _rows(arr: pa.Array) -> list[np.ndarray]:
    """Arrow list (of lists) column -> one float32 array per row, nulls as NaN."""
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    child = arr.flatten()
    if pa.types.is_list(child.type) or pa.types.is_large_list(child.type) or pa.types.is_fixed_size_list(child.type):
        inner = _rows(child)
        bounds = np.r_[0, np.cumsum(lens)]
        return [np.stack(inner[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    values = child.to_numpy(zero_copy_only=False).astype(np.float32)
    return np.split(values, np.cumsum(lens)[:-1])


@dataclass
class GiftConfig:
    name: str  # directory name, e.g. "ett1/H"
    term: str  # short / medium / long
    key: str  # pretty dataset key, e.g. "ett1"
    freq_label: str  # frequency as written in the official config names
    domain: str
    num_variates: int

    @property
    def config_name(self) -> str:  # same string as the official all_results.csv
        return f"{self.key}/{self.freq_label}/{self.term}"


def all_configs(properties: dict | None = None) -> list[GiftConfig]:
    props = properties or json.loads((REFERENCE_DIR / "dataset_properties.json").read_text())
    out = []
    for ds in dict.fromkeys(SHORT_DATASETS + MED_LONG_DATASETS):
        if "/" in ds:
            key, freq_label = ds.split("/")
            key = PRETTY_NAMES.get(key.lower(), key.lower())
        else:
            key = PRETTY_NAMES.get(ds.lower(), ds.lower())
            freq_label = props[key]["frequency"]
        terms = (["short"] if ds in SHORT_DATASETS else []) + (["medium", "long"] if ds in MED_LONG_DATASETS else [])
        for term in terms:
            out.append(GiftConfig(ds, term, key, freq_label, props[key]["domain"], props[key]["num_variates"]))
    return out


@dataclass
class GiftTask:
    config: GiftConfig
    freq: str
    prediction_length: int
    seasonality: int
    windows: int
    contexts: list[np.ndarray]
    labels: np.ndarray  # [n, pl]
    item_ids: list[str]
    starts: list | None = None


DEV_MAX_WINDOW, DEV_MIN_CONTEXT = 5, 32
SPLITS = ("test", "dev", "dev_clean")


def config_family(cfg: GiftConfig) -> str:
    """Configs of one family hold the same series at other terms or frequencies
    (ett1/15T, ett1/H, ... share item ids)."""
    return cfg.name.split("/")[0]


def _period_freq(freq: str) -> str:
    head, _, anchor = freq.partition("-")
    head = {"A": "Y", "AS": "Y", "YE": "Y", "ME": "M", "MS": "M", "QE": "Q", "QS": "Q"}.get(head, head)
    return f"{head}-{anchor}" if anchor else head


def _stamp(start, freq: str, idx: int):
    """Start of the period at position ``idx`` (fixed steps exactly, calendar steps with pandas)."""
    import pandas as pd

    n, base = parse_freq(freq)
    step = {"S": pd.Timedelta(seconds=n), "T": pd.Timedelta(minutes=n), "H": pd.Timedelta(hours=n),
            "D": pd.Timedelta(days=n)}.get(base)
    if step is not None:
        return pd.Timestamp(start) + step * idx
    return (pd.Period(pd.Timestamp(start), freq=_period_freq(freq)) + idx).to_timestamp(how="start")


def _raw_series(root: Path, cfg: GiftConfig) -> tuple[str, list[str], list, list[np.ndarray]]:
    """(freq, series ids, starts, series) in load_task's order and naming (one row per variate)."""
    files = sorted((Path(root) / cfg.name).glob("data-*.arrow"))
    if not files:
        raise FileNotFoundError(f"{Path(root) / cfg.name}: no arrow file (download Salesforce/GiftEval first)")
    table = pa.concat_tables(pa.ipc.open_stream(f).read_all() for f in files)
    freq = table.column("freq")[0].as_py()
    targets = _rows(table.column("target").combine_chunks())
    ids, starts = table.column("item_id").to_pylist(), table.column("start").to_pylist()
    series, sids, sts = [], [], []
    for item, st, t in zip(ids, starts, targets):
        rows = [(item, t)] if t.ndim == 1 else [(f"{item}_dim{d}", row) for d, row in enumerate(t)]
        for sid, row in rows:
            series.append(row)
            sids.append(sid)
            sts.append(st)
    return freq, sids, sts, series


def _test_geometry(cfg: GiftConfig, freq: str, series: list[np.ndarray]) -> tuple[int, int]:
    """(prediction_length, windows) of the official test split, as load_task computes them."""
    _, base = parse_freq(freq)
    base_len = M4_PRED_LENGTH_MAP[base] if "m4" in cfg.name else PRED_LENGTH_MAP[base]
    pl = TERMS[cfg.term] * base_len
    min_len = min(len(y) for y in series)
    windows = 1 if "m4" in cfg.name else min(max(1, math.ceil(TEST_SPLIT * min_len / pl)), MAX_WINDOW)
    return pl, windows


_CLEAN_LIMITS: dict[tuple[str, str], dict[str, dict[str, dict]]] = {}


def clean_limits(root: str | Path, family: str) -> dict[str, dict[str, dict]]:
    """Per series id of a family, per directory (one frequency; its terms share the series):
    ``index[dir]`` = the earliest test-region start over that directory's terms, as a position (exact
    within one frequency), and ``stamp[dir]`` = the start of the period just before it, as a time (one
    period of margin for comparisons across frequencies, whose timestamp convention, start or end of
    interval, is not documented). Cached per (root, family)."""
    key = (str(Path(root).resolve()), family)
    if key not in _CLEAN_LIMITS:
        limits: dict[str, dict[str, dict]] = {}
        for other in all_configs():
            if config_family(other) != family:
                continue
            freq, sids, sts, series = _raw_series(Path(root), other)
            pl, w = _test_geometry(other, freq, series)
            for sid, st, y in zip(sids, sts, series):
                d = limits.setdefault(sid, {"index": {}, "stamp": {}})
                idx = len(y) - pl * w
                if other.name not in d["index"] or idx < d["index"][other.name]:
                    d["index"][other.name] = idx
                    d["stamp"][other.name] = _stamp(st, freq, idx - 1)
        _CLEAN_LIMITS[key] = limits
    return _CLEAN_LIMITS[key]


def clean_cut(limits: dict[str, dict], own_dir: str, start, freq: str, n: int) -> int:
    """Kept length of one series: before its own directory's earliest test region (exact positions),
    and, with one period of margin, before the test regions of the family's other frequencies."""
    keep = min(n, limits["index"][own_dir])
    others = [ts for d, ts in limits["stamp"].items() if d != own_dir]
    if others:
        keep = min(keep, clean_length(start, freq, n, min(others)))
    return keep


def clean_length(start, freq: str, n: int, limit) -> int:
    """Number of leading positions idx < n whose next period still ends before ``limit``:
    period_end(idx + 1) = start of idx + 2 <= limit (one period of margin on our side too)."""
    lo, hi = 0, n  # largest k with _stamp(start, freq, k + 1) <= limit, i.e. positions 0..k-1 allowed
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _stamp(start, freq, mid + 1) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return lo


def load_task(root: str | Path, cfg: GiftConfig, split: str = "test") -> GiftTask:
    """``split="test"``: the official windows. ``split="dev"``: a development split for model /
    data decisions: each series is first cut before its test region (``windows * pl`` last
    points), then up to ``DEV_MAX_WINDOW`` windows are taken at the end of what remains, with the
    same rule (M4: one window). Series left with fewer than ``DEV_MIN_CONTEXT`` context points are
    dropped; a config may end up empty (caller skips it).

    ``dev`` only avoids the config's OWN test region: on 65 of 96 configs its labels fall in the
    test region of another term or frequency of the same series. Kept unchanged
    to reproduce earlier results. ``split="dev_clean"`` cuts each series before the earliest test
    region of its whole family (every term and frequency, matched by series id; ``clean_limits``),
    then applies the same window rule."""
    if split not in SPLITS:
        raise ValueError(split)
    path = Path(root) / cfg.name
    files = sorted(path.glob("data-*.arrow"))
    if not files:
        raise FileNotFoundError(f"{path}: no arrow file (download Salesforce/GiftEval first)")
    table = pa.concat_tables(pa.ipc.open_stream(f).read_all() for f in files)
    freq = table.column("freq")[0].as_py()
    targets = _rows(table.column("target").combine_chunks())
    ids = table.column("item_id").to_pylist()

    _, base = parse_freq(freq)
    base_len = M4_PRED_LENGTH_MAP[base] if "m4" in cfg.name else PRED_LENGTH_MAP[base]
    pl = TERMS[cfg.term] * base_len
    min_len = min(t.shape[-1] for t in targets)  # first variate == all variates
    windows = 1 if "m4" in cfg.name else min(max(1, math.ceil(TEST_SPLIT * min_len / pl)), MAX_WINDOW)

    series, series_ids, series_starts = [], [], []
    raw_starts = table.column("start").to_pylist() if "start" in table.column_names else [None] * len(targets)
    for item, st, t in zip(ids, raw_starts, targets):
        if t.ndim == 1:
            series.append(t)
            series_ids.append(item)
            series_starts.append(st)
        else:  # MultivariateToUnivariate
            for d, row in enumerate(t):
                series.append(row)
                series_ids.append(f"{item}_dim{d}")
                series_starts.append(st)

    if split == "dev_clean":
        test_cut = [len(y) - pl * windows for y in series]
        limits = clean_limits(root, config_family(cfg))
        series = [y[: clean_cut(limits[sid], cfg.name, st, freq, len(y))]
                  for y, sid, st in zip(series, series_ids, series_starts)]
        if any(len(y) > n_test for y, n_test in zip(series, test_cut)):
            raise AssertionError(f"{cfg.config_name}: clean cut past the own test region")
    if split in ("dev", "dev_clean"):
        if split == "dev":
            series = [y[: len(y) - pl * windows] for y in series]
        dev_min = min(len(y) for y in series)
        windows = 1 if "m4" in cfg.name else min(max(1, math.ceil(TEST_SPLIT * dev_min / pl)), DEV_MAX_WINDOW)
        keep = [i for i, y in enumerate(series) if len(y) - pl * windows >= DEV_MIN_CONTEXT]
        series = [series[i] for i in keep]
        series_ids = [series_ids[i] for i in keep]
        series_starts = [series_starts[i] for i in keep]

    contexts, labels, inst_ids, inst_starts = [], [], [], []
    for item, st, y in zip(series_ids, series_starts, series):
        T = len(y)
        for w in range(windows):
            cut = T - pl * (windows - w)
            contexts.append(y[:cut])
            labels.append(y[cut : cut + pl])
            inst_ids.append(f"{item}@{cut}")
            inst_starts.append(st)
    labels_arr = np.stack(labels) if labels else np.zeros((0, pl))
    starts_out = inst_starts if any(s is not None for s in inst_starts) else None
    return GiftTask(cfg, freq, pl, get_seasonality(freq), windows, contexts, labels_arr, inst_ids, starts_out)


# ---------------------------------------------------------------------- metrics
def seasonal_error(context: np.ndarray, m: int) -> float:
    lag = m if m < len(context) else 1
    d = np.abs(context[:-lag] - context[lag:])
    d = d[np.isfinite(d)]
    return float(d.mean()) if d.size else math.nan


def score(task: GiftTask, forecasts: np.ndarray, quantiles: np.ndarray | None = None) -> dict[str, float]:
    """MASE / MAE / ND of the point (median) forecast; WQL of ``quantiles`` [n, pl, 9]
    (levels ``QUANTILES``) or, without them, of the point used as every quantile."""
    y = task.labels.astype(np.float64)
    f = forecasts.astype(np.float64)
    if f.shape != y.shape:
        raise ValueError(f"forecast shape {f.shape} != labels {y.shape}")
    if not np.isfinite(f).all():
        raise ValueError(f"{task.config.config_name}: non-finite forecasts")
    valid = np.isfinite(y)
    se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
    err = np.abs(y - f)
    scalable = np.isfinite(se) & (se > 0)  # np.ma masks x / 0 and masked divisors
    with np.errstate(divide="ignore", invalid="ignore"):
        ase = err / se[:, None]
    ase_valid = valid & scalable[:, None]
    abs_y = np.abs(np.where(valid, y, 0.0)).sum()
    e = np.where(valid, err, 0.0)
    if quantiles is None:
        q = f[..., None]
    else:
        q = quantiles.astype(np.float64)
        if q.shape != y.shape + (len(QUANTILES),) or not np.isfinite(q).all():
            raise ValueError(f"{task.config.config_name}: bad quantile forecast {q.shape}")
    diff = np.where(valid[..., None], y[..., None] - q, 0.0)
    pinball = np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).sum(axis=(0, 1))
    # Commercial calibration metrics: empirical PI80 ([q0.1, q0.9]), PI60 ([q0.2, q0.8]),
    # and non-negativity violation rate on series whose visible context is non-negative.
    valid_cnt = float(valid.sum())
    if quantiles is not None and valid_cnt > 0:
        in_pi80 = valid & (y >= q[..., 0]) & (y <= q[..., -1])
        in_pi60 = valid & (y >= q[..., 1]) & (y <= q[..., -2])
        pi80_cov = float(in_pi80.sum() / valid_cnt)
        pi60_cov = float(in_pi60.sum() / valid_cnt)
    else:
        pi80_cov = math.nan
        pi60_cov = math.nan
    nonneg_series = np.array(
        [
            bool((obs := c[np.isfinite(c)]).size > 0 and float(obs.min()) >= 0.0)
            for c in task.contexts
        ],
        dtype=bool,
    )
    if nonneg_series.any():
        nn_mask = valid & nonneg_series[:, None]
        nn_tot = float(nn_mask.sum())
        nonneg_viol = float(((f < -1e-6) & nn_mask).sum() / nn_tot) if nn_tot > 0 else 0.0
    else:
        nonneg_viol = 0.0
    return {
        "MASE": float(ase[ase_valid].mean()),
        "MAE": float(e.sum() / valid.sum()),
        "ND": float(e.sum() / abs_y),
        "WQL": float(np.mean(2 * pinball / abs_y)),
        "PI80_cov": pi80_cov,
        "PI60_cov": pi60_cov,
        "nonneg_viol": nonneg_viol,
    }


# ---------------------------------------------------------------------- baselines
def last_value_imputation(x: np.ndarray) -> np.ndarray:
    """gluonts LastValueImputation: forward fill, leading NaNs -> 0."""
    x = x.astype(np.float64)
    nan = np.isnan(x)
    if not nan.any():
        return x
    if nan.all():
        return np.zeros_like(x)
    idx = np.where(~nan, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    out[: int(np.argmax(~nan))] = 0.0
    return out


def naive(contexts: list[np.ndarray], pl: int, season: int) -> np.ndarray:
    return np.stack([np.full(pl, last_value_imputation(c)[-1]) for c in contexts])


def seasonal_naive(contexts: list[np.ndarray], pl: int, season: int) -> np.ndarray:
    out = []
    for c in contexts:
        x = last_value_imputation(c)
        m = season if season <= len(x) else 1
        out.append(x[-m:][np.arange(pl) % m])
    return np.stack(out)


BASELINES: dict[str, Predictor] = {"naive": naive, "seasonal_naive": seasonal_naive}


# ---------------------------------------------------------------------- run + report
def run(root: str | Path, predictor: Predictor, configs: list[GiftConfig] | None = None,
        log: Callable[[str], None] = print, split: str = "test", save_dir: str | Path | None = None) -> Iterator[dict]:
    """On the dev split there is no official reference, so every row also carries the
    Seasonal Naive scores of the same windows (``snaive_MASE``, ``snaive_WQL``).
    ``save_dir``: also write each config's forecasts (``<config with / -> __>.npz``: instance ids
    ``item@cut``, median ``point`` [n, pl], ``quantiles`` [n, pl, 9]) for external re-scoring.
    Each row carries ``infer_s``, the wall-clock time of the predictor call."""
    import time

    for cfg in configs or all_configs():
        task = load_task(root, cfg, split)
        if not task.contexts:
            log(f"{cfg.config_name:<40} skipped: no {split} window")
            continue
        t0 = time.perf_counter()
        kw: dict = {}
        if getattr(predictor, "accepts_item_ids", False):
            kw["item_ids"] = task.item_ids
        if getattr(predictor, "accepts_calendars", False) and task.starts is not None:
            from tsfm.models.calendar import calendar_features_from_start_freq

            min_dt_s = float(getattr(predictor, "calendar_min_dt_s", 60.0))
            kw["calendars"] = [
                calendar_features_from_start_freq(
                    st, task.freq, len(ctx) + task.prediction_length, min_dt_seconds=min_dt_s
                )
                if st is not None
                else None
                for st, ctx in zip(task.starts, task.contexts)
            ]
        fc = predictor(task.contexts, task.prediction_length, task.seasonality, **kw)
        infer_s = time.perf_counter() - t0
        fc, fq = fc if isinstance(fc, tuple) else (fc, None)
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            arrays = {"ids": np.array(task.item_ids), "point": np.asarray(fc, np.float32)}
            if fq is not None:
                arrays["quantiles"] = np.asarray(fq, np.float32)
            np.savez_compressed(Path(save_dir) / (cfg.config_name.replace("/", "__") + ".npz"), **arrays)
        res = {"dataset": cfg.config_name, **score(task, fc, fq), "n_instances": len(task.contexts),
               "prediction_length": task.prediction_length, "domain": cfg.domain,
               "num_variates": cfg.num_variates, "infer_s": round(infer_s, 3)}
        if split != "test":
            sn = score(task, seasonal_naive(task.contexts, task.prediction_length, task.seasonality))
            res.update(snaive_MASE=sn["MASE"], snaive_WQL=sn["WQL"])
        log(f"{cfg.config_name:<40} n={len(task.contexts):<7} pl={task.prediction_length:<5} "
            f"MASE {res['MASE']:.3f}  ND {res['ND']:.3f}")
        yield res


def load_reference(model: str) -> dict[str, dict[str, float]]:
    """Official per-config scores from the GIFT-Eval repo (``reference/<model>.csv``)."""
    import csv

    with open(REFERENCE_DIR / f"{model}.csv", encoding="utf-8") as f:
        return {
            r["dataset"]: {"MASE": float(r["eval_metrics/MASE[0.5]"]),
                           "WQL": float(r["eval_metrics/mean_weighted_sum_quantile_loss"]),
                           "ND": float(r["eval_metrics/ND[0.5]"])}
            for r in csv.DictReader(f)
        }


def relative_gmean(scores: dict[str, float], baseline: dict[str, float]) -> float:
    """Leaderboard-style aggregate: geometric mean over configs of score / seasonal-naive score."""
    keys = [k for k in scores if k in baseline]
    return float(np.exp(np.mean([np.log(scores[k] / baseline[k]) for k in keys])))
