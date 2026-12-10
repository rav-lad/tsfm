"""Cycle 13 diagnostic, real side: periodic structure of the GIFT-Eval *dev histories* only.

For every config, the dev split (``load_task(..., "dev")``: series cut before their test region,
so no test label is read), one config at a time. Per series (up to ``--max-series`` per config,
fixed subsample), on the last dev context truncated to what the model sees (the last 4096 points):

- available history length and the visible context C = min(len, 4096);
- cycles visible: C / P for the MASE seasonality m and for the calendar periods of the frequency
  (day, week; 10S: hour = 360, day = 8640);
- autocorrelation (NaN-aware, after removing a linear fit) at lags m, day, week;
- the three strongest periodogram periods (Hann window, linear detrend, NaN filled by
  interpolation), each expressed in steps and as a multiple of the day;
- roughness (MAD of first differences / MAD of the level), level shift between the two halves
  (|mean2 - mean1| / std), share of exact zeros and of NaN.

Output: ``<out>/real_features.csv`` (one row per config, medians over series) and
``real_series.csv`` (one row per series). Runs in the GIFT-Eval venv (numpy / pyarrow only).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ge", ROOT / "src/tsfm/benchmarks/gift_eval.py")
ge = importlib.util.module_from_spec(spec)
sys.modules["ge"] = ge
spec.loader.exec_module(ge)

CTX = 4096
# calendar periods in steps for each base frequency (day / week); 10S also hour
STEPS_PER_DAY = {"S": 8640, "T": 1440, "H": 24, "D": 1}


def calendar_periods(freq: str) -> dict[str, float]:
    n, base = ge.parse_freq(freq)
    out = {}
    if base == "S":
        out["hour"] = 360 / (n / 10)
    if base in STEPS_PER_DAY:
        d = STEPS_PER_DAY[base] / n
        if d >= 2:
            out["day"] = d
        out["week"] = 7 * d
    if base == "D":
        out["year"] = 365.25 / n
    if base == "W":
        out["year"] = 52.18 / n
    if base == "M":
        out["year"] = 12 / n
    return out


def fill(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return np.nan_to_num(x)
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok])


def acf(x: np.ndarray, lag: float) -> float:
    lag = int(round(lag))
    if lag < 1 or lag >= len(x) - 8:
        return float("nan")
    a, b = x[:-lag], x[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 16:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def detrend(x: np.ndarray) -> np.ndarray:
    t = np.arange(len(x), dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return x - np.nanmean(x)
    c = np.polyfit(t[ok], x[ok], 1)
    return x - np.polyval(c, t)


def top_periods(x: np.ndarray, k: int = 3) -> list[tuple[float, float]]:
    """(period in steps, share of the detrended variance) of the k strongest periodogram peaks with
    at least two cycles in the window."""
    y = detrend(fill(x))
    n = len(y)
    if n < 16:
        return []
    w = np.hanning(n)
    p = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(n)
    keep = f >= 2.0 / n
    p, f = p[keep], f[keep]
    tot = p.sum()
    if tot <= 0:
        return []
    out = []
    pp = p.copy()
    for _ in range(k):
        j = int(np.argmax(pp))
        if pp[j] <= 0:
            break
        out.append((float(1 / f[j]), float(p[j] / tot)))
        pp[max(0, j - 2): j + 3] = 0  # suppress the neighbourhood of the peak
    return out


def mad(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/gift_eval"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-series", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows_cfg, rows_ser = [], []
    for cfg in ge.all_configs():
        task = ge.load_task(a.root, cfg, "dev")
        if not task.contexts:
            print(f"{cfg.config_name:42s} no dev window", flush=True)
            continue
        m = task.seasonality
        cal = calendar_periods(task.freq)
        # last dev window of each series = the longest context of that series
        last: dict[str, np.ndarray] = {}
        for k, c in zip(task.item_ids, task.contexts):
            item = k.rsplit("@", 1)[0]
            if item not in last or len(c) > len(last[item]):
                last[item] = c
        items = sorted(last)
        if len(items) > a.max_series:
            items = [items[i] for i in sorted(rng.choice(len(items), a.max_series, replace=False))]
        feats = []
        for it in items:
            full = last[it]
            x = full[-CTX:].astype(np.float64)
            C = len(x)
            xd = detrend(x)
            r = {"config": cfg.config_name, "item": it, "freq": task.freq, "m": m, "pl": task.prediction_length,
                 "hist_len": len(full), "C": C, "C_over_m": C / m if m > 1 else float("nan"),
                 "H_over_m": task.prediction_length / m if m > 1 else float("nan"),
                 "acf_m": acf(xd, m) if m > 1 else float("nan")}
            for name, P in cal.items():
                r[f"C_over_{name}"] = C / P
                r[f"H_over_{name}"] = task.prediction_length / P
                r[f"acf_{name}"] = acf(xd, P)
            tp = top_periods(x)
            for i, (P, share) in enumerate(tp):
                r[f"peak{i + 1}_period"] = P
                r[f"peak{i + 1}_share"] = share
                if "day" in cal:
                    r[f"peak{i + 1}_in_days"] = P / cal["day"]
            dx = np.diff(x)
            lv = mad(x)
            r["roughness"] = mad(dx) / lv if lv and np.isfinite(lv) and lv > 0 else float("nan")
            h = C // 2
            s = np.nanstd(x)
            r["level_shift"] = abs(np.nanmean(x[h:]) - np.nanmean(x[:h])) / s if s > 0 else 0.0
            r["zero_share"] = float(np.mean(x == 0))
            r["nan_share"] = float(np.mean(~np.isfinite(x)))
            feats.append(r)
        rows_ser.extend(feats)
        agg = {"config": cfg.config_name, "freq": task.freq, "m": m, "pl": task.prediction_length,
               "n_series_total": len(last), "n_series_used": len(feats)}
        for k in sorted({k for f in feats for k in f} - {"config", "item", "freq", "m", "pl"}):
            v = np.array([f.get(k, np.nan) for f in feats], np.float64)
            agg[k] = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
        agg["share_hist_gt_4096"] = float(np.mean([f["hist_len"] > CTX for f in feats]))
        agg["share_hist_gt_8192"] = float(np.mean([f["hist_len"] > 2 * CTX for f in feats]))
        rows_cfg.append(agg)
        print(f"{cfg.config_name:42s} m={m:<5} hist {agg['hist_len']:8.0f} C/m {agg.get('C_over_m', float('nan')):7.1f} "
              f"acf_m {agg.get('acf_m', float('nan')):5.2f} peak1 {agg.get('peak1_period', float('nan')):8.1f}", flush=True)
        del task, last
    for name, rows in (("real_features.csv", rows_cfg), ("real_series.csv", rows_ser)):
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("config", "item", "freq", "m", "pl"), k))
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
