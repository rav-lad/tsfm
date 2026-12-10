"""Cross-check our GIFT-Eval scorer against the official harness (gift-eval ``Dataset`` + GluonTS).

Runs in a separate venv with the GIFT-Eval stack (gluonts 0.15.1, numpy 1.26, the
``gift_eval`` package from github.com/SalesforceAIResearch/gift-eval)::

    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py controlled
    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py windows [--configs ...]
    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py preds <npz dir> <our csv>
    GIFT_EVAL=data/gift_eval ~/venvs/gifteval/bin/python scripts/validate_gluonts.py stream --out-dir D \\
        [--batch-size 100] [--out-csv summary.csv] name=<npz dir>=<our csv> ...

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
- ``stream``: the same re-scoring for several forecast sets with bounded memory (one worker
  process per config, one (set, config) pair at a time, streamed forecasts, resumable JSON per pair).

GluonTS side, as in the GIFT-Eval notebooks: ``evaluate_forecasts(..., metrics=[MASE(),
MeanWeightedSumQuantileLoss(quantile_levels=0.1..0.9)], axis=None, mask_invalid_label=True,
allow_nan_forecast=False, seasonality=get_seasonality(freq))`` on ``QuantileForecast`` objects.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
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


# ---------------------------------------------------------------------------------------------
# Bounded-memory re-scoring of saved forecasts (modes ``stream`` / ``stream-worker``).
#
# Why: the one-process ``preds-multi`` pass grows across configs (see
# reports/research/13_calendar_diagnostic/gluonts_memory.md); it also builds, per set, a float64 copy
# of the whole quantile array, a transposed copy inside every ``QuantileForecast`` held in a list, and
# ``list(test_data.input)`` for Seasonal Naive. Here:
# - one worker process per config (the OS frees everything between configs), and inside it one
#   (model, config) pair at a time;
# - the compressed ``quantiles.npy`` / ``point.npy`` members of the npz are streamed in 8 MiB chunks to
#   an uncompressed temporary .npy (never the whole archive in RAM), then memory-mapped, and the
#   temporary file is deleted after the pair;
# - forecasts are a generator that builds one ``QuantileForecast`` per official instance, consumed
#   by GluonTS's own ``evaluate_forecasts`` in batches of ``--batch-size``: the metric state lives in
#   GluonTS's accumulators (``Sum`` / ``Mean`` keep running sums and counts; MASE and WQL are formed
#   from those totals in ``get()``), so nothing is averaged per batch and no forecast is kept;
# - every finished pair is written atomically to ``<out-dir>/<config>__<set>.json`` (resume skips it
#   if the npz members' CRC32 still match).
# Counts are checked: official instances seen == labels seen == forecasts consumed == saved ids, no
# duplicate key, same key set; and the official count == univariate series x windows.

def _member_crc(npz: Path) -> dict[str, int]:
    import zipfile

    with zipfile.ZipFile(npz) as z:
        return {i.filename: i.CRC for i in z.infolist()}


def _npz_member_to_npy(npz: Path, member: str, dst: Path, chunk: int = 8 << 20) -> np.ndarray:
    """Stream one (possibly deflated) .npy member of an npz to ``dst`` and memory-map it."""
    import shutil
    import zipfile

    with zipfile.ZipFile(npz) as z, z.open(member) as src, open(dst, "wb") as out:
        shutil.copyfileobj(src, out, chunk)
    return np.load(dst, mmap_mode="r")


class _Tap:
    """Wraps official ``TestData``: records the key and the input entry of every instance handed to
    GluonTS, so that the forecast generator can follow exactly the order GluonTS iterates in."""

    def __init__(self, test):
        from collections import deque

        self.test, self.q, self.n_in, self._lab = test, deque(), 0, []

    @property
    def input(self):
        for i in self.test.input:
            self.n_in += 1
            self.q.append((f"{i['item_id']}@{len(i['target'])}", i))
            yield i

    @property
    def n_lab(self) -> int:  # GluonTS also calls first(test_data.label): count the longest pass
        return max(self._lab, default=0)

    @property
    def label(self):
        self._lab.append(0)
        j = len(self._lab) - 1

        def gen():
            for lab in self.test.label:
                self._lab[j] += 1
                yield lab
        return gen()


def _stream_score(test, m: int, make_q, batch_size: int) -> dict:
    """make_q(key, input_entry) -> [pl, 9] float array. GluonTS metrics, streamed."""
    tap = _Tap(test)
    seen: set[str] = set()
    st = {"n_fc": 0, "dup": 0, "nan_labels": 0, "labels": 0}

    def forecasts():
        while True:
            if not tap.q:  # the forecast batcher asks for a full batch after the last (partial) input
                return     # batch: stop; counts are checked against the inputs afterwards
            k, inp = tap.q.popleft()
            if k in seen:
                st["dup"] += 1
            seen.add(k)
            q = np.asarray(make_q(k, inp), np.float64)
            st["n_fc"] += 1
            start = inp["start"] + len(inp["target"])
            yield QuantileForecast(q.T, start_date=start, forecast_keys=[str(x) for x in LEVELS],
                                   item_id=inp.get("item_id"))

    df = evaluate_forecasts(forecasts(), test_data=tap, metrics=METRICS, axis=None, batch_size=batch_size,
                            mask_invalid_label=True, allow_nan_forecast=False, seasonality=m)
    return {"MASE": float(df["MASE[0.5]"].iloc[0]), "WQL": float(df["mean_weighted_sum_quantile_loss"].iloc[0]),
            "n_inputs": tap.n_in, "n_labels": tap.n_lab, "n_forecasts": st["n_fc"], "dup_keys": st["dup"],
            "pending": len(tap.q), "keys": seen}


def _label_stats(test) -> dict:
    n = nan = 0
    for lab in test.label:
        t = np.asarray(lab["target"])
        n += t.size
        nan += int(np.sum(~np.isfinite(t)))
    return {"label_values": n, "label_nonfinite": nan}


def _rss_gb() -> tuple[float, float]:
    import resource

    cur = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                cur = int(line.split()[1]) / 1e6
    return cur, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _write_json(path: Path, obj: dict) -> None:
    import json
    import os

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _reuse_any_batch() -> bool:
    """TSFM_REUSE_ANY_BATCH=1: accept a finished pair computed with another --batch-size (batch-size
    invariance checked in reports/research/13_calendar_diagnostic/gluonts/batch_invariance)."""
    return os.environ.get("TSFM_REUSE_ANY_BATCH") == "1"


def _drop_cache(paths) -> None:
    """Ask the kernel to drop the page cache of files already read (WSL keeps it and does not give
    it back to the Windows host)."""
    for f in paths:
        try:
            fd = os.open(f, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


def _host_free_gb() -> float | None:
    """Free physical memory of the Windows host seen from WSL (None if not reachable)."""
    import subprocess

    try:
        o = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                           capture_output=True, text=True, timeout=60).stdout
        return int(o.strip().splitlines()[-1]) / 2**20
    except Exception:
        return None


def stream_worker(config: str, sets: list[str], out_dir: str, batch_size: int, tmp_dir: str,
                  tag: str = "") -> None:
    import gc
    import json
    import time

    out, tmp = Path(out_dir), Path(tmp_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = next(c for c in ours.all_configs() if c.config_name == config)
    stem = config.replace("/", "__")
    ds, test, m = official_task(cfg)
    n_series = len(ds.hf_dataset) * (ds.target_dim if ds.target_dim > 1 else 1)
    expected = n_series * ds.windows
    pl = ds.prediction_length
    ref = _official_snaive()[config]
    base = {"config": config, "seasonality": m, "prediction_length": pl, "windows": ds.windows,
            "n_series_univariate": n_series, "expected_instances": expected, "batch_size": batch_size}

    def done(path: Path, crc: dict | None) -> bool:
        if not path.exists():
            return False
        r = json.loads(path.read_text())
        return ((r.get("batch_size") == batch_size or _reuse_any_batch())
                and (crc is None or r.get("npz_crc") == crc))

    # 1) GluonTS SeasonalNaivePredictor on the official windows (denominator check)
    p = out / f"{stem}__{tag}snaive.json"
    if not done(p, None):
        from gluonts.model.seasonal_naive import SeasonalNaivePredictor

        pred = SeasonalNaivePredictor(prediction_length=pl, season_length=m)

        def sn(_k, inp):
            f = np.asarray(pred.predict_item(inp).mean, np.float64)
            return np.repeat(f[:, None], len(LEVELS), axis=1)

        t0 = time.time()
        r = _stream_score(test, m, sn, batch_size)
        r.pop("keys")
        r.update(_label_stats(test))
        cur, peak = _rss_gb()
        _write_json(p, {**base, "set": "snaive", **r, "snaive_official_MASE": ref["MASE"],
                        "snaive_official_WQL": ref["WQL"], "seconds": time.time() - t0,
                        "rss_after_gb": cur, "peak_rss_gb": peak})
        gc.collect()

    # 2) each saved forecast set, one at a time
    for s in sets:
        name, d, c = s.split("=", 2)
        npz = Path(d) / f"{stem}.npz"
        p = out / f"{stem}__{tag}{name}.json"
        crc = _member_crc(npz)
        if done(p, crc):
            continue
        with open(c, encoding="utf-8") as f:
            mine = next(r for r in csv.DictReader(f) if r["dataset"] == config)
        t0 = time.time()
        qf, pf = tmp / f"{stem}__{name}__q.npy", tmp / f"{stem}__{name}__p.npy"
        try:
            import zipfile

            with zipfile.ZipFile(npz) as z:
                ids = np.load(z.open("ids.npy")).tolist()  # small (strings)
            idx = {k: j for j, k in enumerate(ids)}
            if len(idx) != len(ids):
                raise SystemExit(f"{name} {config}: duplicate saved ids")
            Q = _npz_member_to_npy(npz, "quantiles.npy", qf)
            P = _npz_member_to_npy(npz, "point.npy", pf)
            if Q.shape != (len(ids), pl, len(LEVELS)):
                raise SystemExit(f"{name} {config}: saved quantiles {Q.shape}, expected {(len(ids), pl, 9)}")
            # point vs q50 and crossing quantiles, chunked
            gap, cross, tot = 0.0, 0, 0
            for a in range(0, len(ids), 512):
                q = np.asarray(Q[a:a + 512], np.float64)
                gap = max(gap, float(np.max(np.abs(np.asarray(P[a:a + 512], np.float64) - q[..., 4]))))
                cross += int(np.sum(np.diff(q, axis=-1) < 0))
                tot += q[..., 1:].size
            r = _stream_score(test, m, lambda k, _i: Q[idx[k]], batch_size)
            keys = r.pop("keys")
            missing, extra = len(set(idx) - keys), len(keys - set(idx))
            del Q, P
        finally:
            _drop_cache([npz, qf, pf])
            for f_ in (qf, pf):
                f_.unlink(missing_ok=True)
        cur, peak = _rss_gb()
        _write_json(p, {**base, "set": name, **r, "saved_ids": len(ids), "missing_from_official": missing,
                        "official_not_saved": extra, "npz_crc": crc,
                        "ours_MASE": float(mine["MASE"]), "ours_WQL": float(mine["WQL"]),
                        "ours_n_instances": int(mine["n_instances"]),
                        "point_minus_q50_maxabs": gap, "crossing_share": cross / max(tot, 1),
                        "snaive_official_MASE": ref["MASE"], "snaive_official_WQL": ref["WQL"],
                        "seconds": time.time() - t0, "rss_after_gb": cur, "peak_rss_gb": peak})
        gc.collect()
    arrow = [f["filename"] for f in getattr(ds.hf_dataset, "cache_files", [])]
    del test, ds
    gc.collect()
    _drop_cache(arrow)


def stream(sets: list[str], out_dir: str, batch_size: int, tmp_dir: str, only: list[str] | None,
           summary_csv: str | None) -> None:
    """Driver: one ``stream-worker`` subprocess per config (resumable), then the aggregate."""
    import json
    import subprocess
    import time

    if not sets or any(s.count("=") != 2 for s in sets):  # e.g. sets swallowed by --configs
        raise SystemExit(f"stream: expected name=<npz dir>=<csv> sets, got {sets!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = [c.config_name for c in ours.all_configs() if not only or any(o in c.config_name for o in only)]
    for i, c in enumerate(cfgs):
        stem = c.replace("/", "__")
        names = ["snaive"] + [s.split("=", 1)[0] for s in sets]
        if all((out / f"{stem}__{n}.json").exists() for n in names):
            ok = True
            for s in sets:  # CRC still matching?
                n, d, _ = s.split("=", 2)
                r = json.loads((out / f"{stem}__{n}.json").read_text())
                ok &= r.get("npz_crc") == _member_crc(Path(d) / f"{stem}.npz") and (
                    r.get("batch_size") == batch_size or _reuse_any_batch())
            if ok:
                continue
        lim = float(os.environ.get("HOST_MIN_FREE_GB", "0"))
        for _ in range(30):  # host-memory guard: wait (up to 15 min) rather than push the host
            free = _host_free_gb() if lim > 0 else None
            if free is None or free >= lim:
                break
            print(f"host free {free:.1f} GB < {lim} GB, waiting", flush=True)
            time.sleep(30)
        else:
            raise SystemExit(f"host free memory stayed below {lim} GB; stopped before {c} (resumable)")
        t0 = time.time()
        cmd = [sys.executable, "-u", __file__, "stream-worker", "--config", c, "--out-dir", out_dir,
               "--batch-size", str(batch_size), "--tmp-dir", tmp_dir, *sets]
        rc = subprocess.run(cmd, stderr=subprocess.DEVNULL).returncode
        print(f"[{i + 1}/{len(cfgs)}] {c:42s} rc={rc} {time.time() - t0:6.1f} s"
              + (f" host free {free:.1f} GB" if free is not None else ""), flush=True)
        if rc != 0:
            raise SystemExit(f"worker failed on {c} (rc {rc})")
    summarize_stream(sets, out_dir, cfgs, summary_csv)


def summarize_stream(sets: list[str], out_dir: str, cfgs: list[str], summary_csv: str | None) -> dict:
    import json

    out = Path(out_dir)
    names = [s.split("=", 1)[0] for s in sets]
    rows, sn = [], {}
    for c in cfgs:
        stem = c.replace("/", "__")
        sn[c] = json.loads((out / f"{stem}__snaive.json").read_text())
        for n in names:
            rows.append(json.loads((out / f"{stem}__{n}.json").read_text()))

    def gm(v):
        return float(np.exp(np.mean(np.log(v))))

    problems = []
    for r in rows + list(sn.values()):
        if not (r["n_inputs"] == r["n_labels"] == r["n_forecasts"] == r["expected_instances"]) or r["dup_keys"] \
                or r["pending"]:
            problems.append((r["config"], r["set"], "count"))
        if r["set"] != "snaive" and (r["missing_from_official"] or r["official_not_saved"]
                                     or r["saved_ids"] != r["n_inputs"] or r["ours_n_instances"] != r["n_inputs"]):
            problems.append((r["config"], r["set"], "ids"))
    res = {"configs": len(cfgs), "count_or_id_problems": problems, "sets": {}}
    print(f"\n{len(cfgs)} configs; instance / id problems: {problems or 'none'}")
    for n in names:
        r = [x for x in rows if x["set"] == n]
        dm = [abs(x["MASE"] / x["ours_MASE"] - 1) for x in r]
        dw = [abs(x["WQL"] / x["ours_WQL"] - 1) for x in r]
        agg = {
            "ours_over_official_snaive": (gm([x["ours_MASE"] / x["snaive_official_MASE"] for x in r]),
                                          gm([x["ours_WQL"] / x["snaive_official_WQL"] for x in r])),
            "gluonts_over_official_snaive": (gm([x["MASE"] / x["snaive_official_MASE"] for x in r]),
                                             gm([x["WQL"] / x["snaive_official_WQL"] for x in r])),
            "gluonts_over_gluonts_snaive_MASE": gm([x["MASE"] / sn[x["config"]]["MASE"] for x in r]),
        }
        res["sets"][n] = {"n": len(r), "max_rel_diff_MASE": max(dm), "max_rel_diff_WQL": max(dw),
                          "worst_MASE_config": r[int(np.argmax(dm))]["config"],
                          "worst_WQL_config": r[int(np.argmax(dw))]["config"],
                          "max_point_minus_q50": max(x["point_minus_q50_maxabs"] for x in r),
                          "mean_crossing_share": float(np.mean([x["crossing_share"] for x in r])),
                          "aggregate": agg}
        a = agg
        print(f"{n}: {len(r)} configs | max rel. diff MASE {max(dm):.1e} WQL {max(dw):.1e} | "
              f"rel. MASE ours {a['ours_over_official_snaive'][0]:.6f} gluonts {a['gluonts_over_official_snaive'][0]:.6f}"
              f" | rel. WQL ours {a['ours_over_official_snaive'][1]:.6f} gluonts {a['gluonts_over_official_snaive'][1]:.6f}"
              f" | MASE / GluonTS-SNaive {a['gluonts_over_gluonts_snaive_MASE']:.6f}")
    d = [abs(v["MASE"] / v["snaive_official_MASE"] - 1) for v in sn.values()]
    res["snaive_MASE_max_rel_diff"] = max(d)
    res["snaive_MASE_configs_gt_1e-6"] = [c for c, v in sn.items() if abs(v["MASE"] / v["snaive_official_MASE"] - 1) > 1e-6]
    res["peak_rss_gb"] = max(x["peak_rss_gb"] for x in rows + list(sn.values()))
    res["peak_rss_config"] = max(rows + list(sn.values()), key=lambda x: x["peak_rss_gb"])["config"]
    print(f"Seasonal-Naive MASE official vs GluonTS predictor: max rel. diff {max(d):.1e}; configs > 1e-6: "
          f"{res['snaive_MASE_configs_gt_1e-6']}; peak worker RSS {res['peak_rss_gb']:.2f} GB ({res['peak_rss_config']})")
    if summary_csv:
        keys = ["set", "config", "n_inputs", "expected_instances", "ours_MASE", "MASE", "ours_WQL", "WQL",
                "snaive_official_MASE", "snaive_official_WQL", "point_minus_q50_maxabs", "crossing_share",
                "label_nonfinite", "peak_rss_gb", "seconds"]
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys + ["snaive_gluonts_MASE"], extrasaction="ignore")
            w.writeheader()
            for x in rows:
                w.writerow({**x, "label_nonfinite": sn[x["config"]].get("label_nonfinite"),
                            "snaive_gluonts_MASE": sn[x["config"]]["MASE"]})
        with open(Path(summary_csv).with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["controlled", "windows", "preds", "preds-multi", "stream", "stream-worker"])
    ap.add_argument("--out-csv")
    ap.add_argument("--out-dir", help="stream: one JSON per finished (config, set) pair")
    ap.add_argument("--batch-size", type=int, default=100, help="stream: GluonTS evaluate_forecasts batch")
    ap.add_argument("--tmp-dir", default="/tmp/tsfm_gluonts_stream", help="stream: temporary uncompressed .npy")
    ap.add_argument("--config", help="stream-worker: one config name")
    ap.add_argument("--tag", default="", help="stream-worker: prefix of the output JSON names")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", default=str(ROOT / "data/gift_eval"))
    ap.add_argument("--configs", nargs="*")
    a = ap.parse_intermixed_args()
    if a.mode == "controlled":
        print(f"\nworst relative difference: {controlled():.1e}")
    elif a.mode == "windows":
        windows(a.root, a.configs)
    elif a.mode == "preds":
        preds(a.root, *a.args)
    elif a.mode == "preds-multi":
        preds_multi(a.root, a.args, a.out_csv, a.configs)
    elif a.mode == "stream":
        stream(a.args, a.out_dir, a.batch_size, a.tmp_dir, a.configs, a.out_csv)
    else:
        stream_worker(a.config, a.args, a.out_dir, a.batch_size, a.tmp_dir, a.tag)
