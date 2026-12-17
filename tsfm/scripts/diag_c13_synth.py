"""Cycle 13 diagnostic, synthetic side: what the calendar generator really produces in the B mix.

Replays the training stream of a config exactly as the loader does (batch k: context bucket of the
batch, sample ids [64k, 64k + 64), natural family draw), processed in chunks by worker processes
that return one row of scalars per episode (no series is kept). For every episode:

- *requested* (generator latent parameters): family, calendar frequency / primary period P /
  profile / weekly modulation / yearly cycle / per-cycle amplitude AR(1) / trend kind / noise
  regime, augmentations and missingness;
- *visible* after augmentation, cut and median/MAD normalization (what the model receives):
  context C and horizon H, C/P and H/P (requested P), autocorrelation of the normalized context at
  P (linear fit removed), strongest periodogram period of the context and whether it matches P
  (or P/2, P/3: harmonics of a non-sinusoidal profile), cycle-to-cycle amplitude variation (CV of
  per-cycle ranges), level shift between the two halves, roughness (MAD of differences / MAD).
  The same visible measures are taken on every family with the strongest periodogram period P^ of
  the context in place of P, for the coverage comparison.

Writes ``<out>/synth_<name>.csv`` (one row per episode). Runs with the training venv (numpy /
scipy, no torch needed).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsfm.data.config import load_config  # noqa: E402
from tsfm.data.dataset import SyntheticEpisodeSource, batch_context_bucket  # noqa: E402
from tsfm.data.normalizers import RobustScaler  # noqa: E402

BATCH = 64
_SRC: SyntheticEpisodeSource | None = None


def _detrend(x: np.ndarray) -> np.ndarray:
    t = np.arange(len(x), dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return x - np.nanmean(x)
    return x - np.polyval(np.polyfit(t[ok], x[ok], 1), t)


def _fill(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return np.nan_to_num(x)
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok])


def _acf(x: np.ndarray, lag: float) -> float:
    lag = int(round(lag))
    if lag < 1 or lag >= len(x) - 8:
        return float("nan")
    a, b = x[:-lag], x[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 16:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def _peak(x: np.ndarray) -> tuple[float, float]:
    y = _detrend(_fill(x))
    n = len(y)
    if n < 16:
        return float("nan"), float("nan")
    p = np.abs(np.fft.rfft(y * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n)
    keep = f >= 2.0 / n
    p, f = p[keep], f[keep]
    if p.sum() <= 0:
        return float("nan"), float("nan")
    j = int(np.argmax(p))
    return float(1 / f[j]), float(p[j] / p.sum())


def _mad(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def _init(config_path: str, seed: int | None) -> None:
    global _SRC
    _SRC = SyntheticEpisodeSource(load_config(config_path), split="train", seed=seed)


def _rows(batches: range, only: str | None) -> list[dict]:
    src = _SRC
    out = []
    scaler = RobustScaler()
    for k in batches:
        bucket = batch_context_bucket(src, k)
        for i in range(k * BATCH, (k + 1) * BATCH):
            ep = src.episode(i, context_bucket=bucket)
            fam = ep.meta["family"]
            if only and fam != only:
                continue
            lat = ep.meta.get("latent_parameters", {})
            L, H = ep.context_length, ep.prediction_length
            loc, scale, _ = scaler.stats(ep)
            z = (ep.values[0].astype(np.float64) - loc[0]) / scale[0]
            ctx = np.where(ep.observed_mask[0, :L], z[:L], np.nan)
            fut = z[L:]
            P = float(lat.get("period", float("nan"))) if fam == "calendar_seasonal" else float("nan")
            Ph, share = _peak(ctx)
            Pref = P if np.isfinite(P) else Ph
            xd = _detrend(ctx)
            r = {"sample_id": i, "batch": k, "family": fam, "kind": ep.meta.get("kind", ""),
                 "C": L, "H": H, "P": P, "C_over_P": L / Pref if Pref else float("nan"),
                 "H_over_P": H / Pref if Pref else float("nan"),
                 "acf_P": _acf(xd, Pref) if np.isfinite(Pref) else float("nan"),
                 "peak_period": Ph, "peak_share": share,
                 "n_aug": len(ep.meta.get("augmentations", [])),
                 "aug_ops": "+".join(a["op"] for a in ep.meta.get("augmentations", [])),
                 "missing": (ep.meta.get("missingness") or [{}])[0].get("kind", ""),
                 "observed_share": float(ep.observed_mask[0, :L].mean())}
            if fam == "calendar_seasonal":
                rel = Ph / P if np.isfinite(Ph) and P else float("nan")
                r.update(freq=lat.get("frequency"), profile=lat.get("profile"),
                         weekly=int("weekly_factors" in lat), yearly=int("yearly_amplitude" in lat),
                         cycle_amp=int("cycle_amp_phi" in lat), cycle_amp_sigma=lat.get("cycle_amp_sigma", 0.0),
                         trend_kind=lat.get("trend_kind"), noise_regime=lat.get("noise_regime"),
                         noise_to_signal=lat.get("noise_to_signal", float("nan")),
                         peak_matches_P=int(np.isfinite(rel) and abs(rel - 1) < 0.1),
                         peak_is_harmonic=int(np.isfinite(rel) and any(abs(rel * h - 1) < 0.1 for h in (2, 3, 4))),
                         peak_longer_than_P=int(np.isfinite(rel) and rel > 1.1))
                if lat.get("frequency") in ("5T", "10T", "15T", "30T", "H"):  # week = 7 primary cycles
                    r.update(C_over_week=L / (7 * P), acf_week=_acf(xd, 7 * P),
                             week_minus_day=_acf(xd, 7 * P) - _acf(xd, P))
                # cycle-to-cycle amplitude variation of the visible context (whole cycles only)
                n_cyc = int(L // P) if P >= 2 else 0
                if n_cyc >= 2:
                    seg = ctx[L - n_cyc * int(round(P)):] if n_cyc * int(round(P)) <= L else ctx
                    m = int(round(P))
                    rng_ = [np.nanmax(seg[j * m:(j + 1) * m]) - np.nanmin(seg[j * m:(j + 1) * m])
                            for j in range(len(seg) // m) if np.isfinite(seg[j * m:(j + 1) * m]).sum() > 2]
                    r["cycle_range_cv"] = float(np.std(rng_) / np.mean(rng_)) if len(rng_) >= 2 and np.mean(rng_) > 0 else float("nan")
                    # does the last visible cycle predict the first future cycle? (copy-ability)
                    if H >= m and L >= m:
                        last, nxt = ctx[L - m:], fut[:m]
                        ok = np.isfinite(last) & np.isfinite(nxt)
                        sd = np.nanstd(ctx)
                        r["copy_rmse_over_std"] = float(np.sqrt(np.mean((last[ok] - nxt[ok]) ** 2)) / sd) if ok.sum() > 2 and sd > 0 else float("nan")
            h = L // 2
            sd = np.nanstd(ctx)
            r["level_shift"] = float(abs(np.nanmean(ctx[h:]) - np.nanmean(ctx[:h])) / sd) if sd > 0 else 0.0
            lv = _mad(ctx)
            r["roughness"] = _mad(np.diff(ctx)) / lv if lv and lv > 0 else float("nan")
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batches", type=int, default=1000, help="training batches replayed (64 episodes each)")
    ap.add_argument("--start-batch", type=int, default=0)
    ap.add_argument("--only", default=None, help="keep one family (e.g. calendar_seasonal)")
    ap.add_argument("--seed", type=int, default=None, help="data seed (default: the config's)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "reports/research/13_calendar_diagnostic/synth"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = [range(s, min(s + a.chunk, a.start_batch + a.batches))
              for s in range(a.start_batch, a.start_batch + a.batches, a.chunk)]
    path = out / f"synth_{a.name}.csv"
    n = 0
    cols: list[str] | None = None
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.config, a.seed)) as ex, \
            open(path, "w", newline="", encoding="utf-8") as f:
        w = None
        for rows in ex.map(_rows, chunks, [a.only] * len(chunks)):  # in order: deterministic file
            for r in rows:
                if w is None:
                    cols = ["sample_id", "batch", "family", "kind", "freq", "profile", "C", "H", "P", "C_over_P",
                            "H_over_P", "acf_P", "peak_period", "peak_share", "peak_matches_P", "peak_is_harmonic",
                            "peak_longer_than_P", "weekly", "yearly", "cycle_amp", "cycle_amp_sigma", "cycle_range_cv",
                            "copy_rmse_over_std", "trend_kind", "noise_regime", "noise_to_signal", "level_shift",
                            "roughness", "n_aug", "aug_ops", "missing", "observed_share",
                            "C_over_week", "acf_week", "week_minus_day"]
                    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                    w.writeheader()
                w.writerow(r)
                n += 1
    print(f"{n} episodes -> {path}")


if __name__ == "__main__":
    main()
