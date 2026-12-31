"""Zero-shot evaluation on Datadog BOOM (Benchmark of Observability Metrics, arXiv:2505.14766).

Reproduces Datadog's official BOOM evaluation loop (``DataDog/toto/boom/notebooks/toto.ipynb``)
directly on our lightweight Arrow + NumPy stack (no gluonts dependency required):

    # Download Datadog/BOOM + official boom_properties.json
    uv run python scripts/eval_boom.py --download

    # Evaluate a checkpoint (full benchmark, resumable)
    uv run python scripts/eval_boom.py --model runs/.../ema.pt --name v7_10m_boom \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --clip-nonnegative --safety-clamp-mult 10000 --batch-size 128

    # Quick smoke subset
    uv run python scripts/eval_boom.py --model runs/.../ema.pt --name smoke --max-datasets 20

Metrics reported:
    - Relative CRPS (9-quantile WQL / Seasonal Naive WQL) & Relative MASE, aggregated with
      BOTH the official BOOM Shifted Geometric Mean (eps=1e-5, plus eps=1e-2) and standard
      geometric mean, with zero-variability fallback for flatline telemetry series.
    - Commercial calibration: empirical PI80 ([q0.1, q0.9]), PI60 ([q0.2, q0.8]),
      non-negativity violation rate, win rate vs Seasonal Naive, and p50/p95 latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tsfm.benchmarks.gift_eval import (
    BASELINES,
    DEFAULT_SEASONALITIES,
    MAX_WINDOW,
    PRED_LENGTH_MAP,
    QUANTILES,
    TERMS,
    TEST_SPLIT,
    seasonal_error,
    seasonal_naive,
)

BOOM_HF_REPO = "Datadog/BOOM"
BOOM_PROPERTIES_URL = (
    "https://raw.githubusercontent.com/DataDog/toto/main/boom/boom_properties.json"
)

# Official BOOM reference scores from Toto 2.0 Technical Report (arXiv:2605.20119, Figure 5)
BOOM_REFERENCES = (
    ("Toto 2.0 2.5B (official)", 0.349, 0.581),
    ("Toto 2.0 22M (official)", 0.363, 0.601),
    ("Toto 1.0 151M (official)", 0.375, 0.617),
    ("Toto 2.0 4M (official)", 0.377, 0.624),
    ("TimesFM 2.5 200M (official)", 0.382, 0.632),
    ("Chronos-2 120M (official)", 0.392, 0.641),
    ("Moirai-2 11M (official)", 0.427, 0.672),
    ("Chronos-Bolt (official)", 0.451, 0.726),
)

BOOM_PRED_LENGTH_MAP = {
    **PRED_LENGTH_MAP,
    "Q": 4,
    "A": 6,
    "B": 30,
    "L": 60,
    "U": 60,
}

BOOM_FREQ_ALIAS = {
    "y": "A",
    "ye": "A",
    "ys": "A",
    "a": "A",
    "q": "Q",
    "qe": "Q",
    "qs": "Q",
    "m": "M",
    "me": "M",
    "ms": "L",  # milliseconds if lowercase 'ms'; month-start handled via case check below
    "w": "W",
    "d": "D",
    "b": "B",
    "h": "H",
    "t": "T",
    "min": "T",
    "s": "S",
    "sec": "S",
    "us": "U",
    "u": "U",
    "l": "L",
}

FIELDS = (
    "config",
    "dataset",
    "term",
    "freq",
    "domain",
    "metric_type",
    "num_variates",
    "n_instances",
    "prediction_length",
    "MASE",
    "WQL",
    "MAE",
    "ND",
    "unnorm_CRPS",
    "snaive_MASE",
    "snaive_WQL",
    "snaive_MAE",
    "snaive_unnorm_CRPS",
    "rel_MASE",
    "rel_CRPS",
    "zero_var_mase",
    "zero_var_crps",
    "PI80_cov",
    "PI60_cov",
    "nonneg_viol",
    "infer_s",
)


def parse_boom_freq(freq: str) -> tuple[int, str]:
    """Resilient frequency parser covering BOOM sub-minute/second frequencies (e.g. 10S, 30s, 5T, 1min)."""
    raw = str(freq or "T").strip()
    m = re.fullmatch(r"(\d*)([A-Za-z]+)(-.*)?", raw)
    if m is None:
        return 1, "T"
    n = int(m.group(1) or 1)
    unit = m.group(2)
    # Preserve uppercase MS/ME as monthly vs lowercase ms as milliseconds
    if unit in ("MS", "ME"):
        return n, "M"
    if unit in ("QS", "QE"):
        return n, "Q"
    if unit in ("AS", "AE", "YS", "YE"):
        return n, "A"
    low = unit.lower()
    if low in BOOM_FREQ_ALIAS:
        return n, BOOM_FREQ_ALIAS[low]
    if len(low) >= 2 and low[-1] in ("s", "e") and low[:-1] in BOOM_FREQ_ALIAS:
        return n, BOOM_FREQ_ALIAS[low[:-1]]
    return n, "T"


def boom_seasonality(freq: str) -> int:
    n, base = parse_boom_freq(freq)
    default_s = DEFAULT_SEASONALITIES.get(base, 1)
    season, rem = divmod(default_s, max(1, n))
    return season if (not rem and season >= 1) else 1


def _extract_rows(arr: pa.Array) -> list[np.ndarray]:
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    child = arr.flatten()
    if pa.types.is_list(child.type) or pa.types.is_large_list(child.type) or pa.types.is_fixed_size_list(child.type):
        inner = _extract_rows(child)
        bounds = np.r_[0, np.cumsum(lens)]
        return [np.stack(inner[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    values = child.to_numpy(zero_copy_only=False).astype(np.float32)
    return np.split(values, np.cumsum(lens)[:-1])


def _read_table(dataset_dir: Path) -> pa.Table:
    arrow_files = sorted(dataset_dir.glob("data-*.arrow"))
    if not arrow_files:
        arrow_files = sorted(dataset_dir.glob("*.arrow"))
    if arrow_files:
        tables = []
        for f in arrow_files:
            try:
                tables.append(pa.ipc.open_stream(f).read_all())
            except pa.ArrowInvalid:
                tables.append(pa.ipc.open_file(f).read_all())
        return pa.concat_tables(tables)
    pq_files = sorted(dataset_dir.glob("*.parquet"))
    if pq_files:
        return pa.concat_tables(pq.read_table(f) for f in pq_files)
    raise FileNotFoundError(f"No .arrow or .parquet files in {dataset_dir}")


@dataclass
class BoomConfig:
    dataset: str
    data_dir: Path
    term: str
    domain: str
    metric_type: str
    freq_hint: str
    num_variates_hint: int

    @property
    def config_name(self) -> str:
        return f"{self.dataset}/{self.term}"


@dataclass
class BoomTask:
    config: BoomConfig
    freq: str
    prediction_length: int
    seasonality: int
    windows: int
    num_variates: int
    contexts: list[np.ndarray]
    labels: np.ndarray  # [n, pl]
    item_ids: list[str]
    starts: list | None = None


def discover_boom_dirs(root: Path) -> dict[str, Path]:
    """Find every BOOM subset directory containing .arrow or .parquet shards."""
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    for p in sorted(root.rglob("*")):
        if not p.is_dir():
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if any(p.glob("*.arrow")) or any(p.glob("*.parquet")):
            rel = p.relative_to(root).as_posix()
            found[rel] = p
            found.setdefault(p.name, p)
    return found


def build_boom_configs(
    root: Path,
    properties_path: Path | None = None,
    terms_filter: list[str] | None = None,
    domains_filter: list[str] | None = None,
) -> list[BoomConfig]:
    """Build official BOOM (dataset, term) configs matching DataDog/toto/boom/notebooks/toto.ipynb."""
    dirs = discover_boom_dirs(root)
    props: dict[str, Any] = {}
    if properties_path is not None and properties_path.exists():
        props = json.loads(properties_path.read_text(encoding="utf-8"))

    allowed_terms = set(terms_filter) if terms_filter else {"short", "medium", "long"}
    configs: list[BoomConfig] = []

    if props:
        for ds_name, meta in props.items():
            dpath = root / ds_name
            if not dpath.is_dir():
                dpath = dirs.get(ds_name) or dirs.get(ds_name.split("/")[-1])
            if dpath is None or not dpath.is_dir():
                continue
            prop_term = str(meta.get("term", "short")).lower()
            is_med_long = prop_term in ("medium", "long")
            ds_terms = ["short", "medium", "long"] if is_med_long else ["short"]
            domain = str(meta.get("domain") or meta.get("metric_domain") or "observability")
            mtype = str(meta.get("metric_type") or meta.get("type") or "unknown")
            freq_hint = str(meta.get("frequency") or meta.get("freq") or "")
            n_var = int(meta.get("num_variates") or 1)
            if domains_filter and not any(d.lower() in domain.lower() for d in domains_filter):
                continue
            for term in ds_terms:
                if term in allowed_terms:
                    configs.append(BoomConfig(ds_name, dpath, term, domain, mtype, freq_hint, n_var))
        if configs:
            return configs

    # Fallback: auto-discover from local Arrow/Parquet directories without boom_properties.json
    seen_dirs: set[Path] = set()
    for rel, dpath in sorted(dirs.items()):
        if dpath in seen_dirs:
            continue
        seen_dirs.add(dpath)
        domain = "observability"
        mtype = "unknown"
        freq_hint = ""
        info_path = dpath / "dataset_info.json"
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                desc = info.get("description") or ""
                if desc:
                    domain = str(desc)[:40]
            except Exception:  # noqa: BLE001
                pass
        if domains_filter and not any(d.lower() in domain.lower() for d in domains_filter):
            continue
        if "short" in allowed_terms:
            configs.append(BoomConfig(rel, dpath, "short", domain, mtype, freq_hint, 1))
    return configs


def load_boom_task(cfg: BoomConfig) -> BoomTask | None:
    """Load one BOOM (dataset, term) task using GIFT-Eval / BOOM official windowing."""
    table = _read_table(cfg.data_dir)
    if table.num_rows == 0 or "target" not in table.column_names:
        return None
    if "freq" in table.column_names and table.num_rows > 0:
        freq_val = table.column("freq")[0].as_py()
        freq = str(freq_val) if freq_val else (cfg.freq_hint or "T")
    else:
        freq = cfg.freq_hint or "T"

    targets = _extract_rows(table.column("target").combine_chunks())
    if not targets:
        return None
    if "item_id" in table.column_names:
        ids = [str(x) for x in table.column("item_id").to_pylist()]
    else:
        ids = [f"item{i}" for i in range(len(targets))]

    _, base = parse_boom_freq(freq)
    base_len = BOOM_PRED_LENGTH_MAP.get(base, 48)
    pl = TERMS[cfg.term] * base_len

    min_len = min(int(t.shape[-1]) for t in targets)
    if min_len <= pl:
        return None
    windows = min(max(1, math.ceil(TEST_SPLIT * min_len / pl)), MAX_WINDOW)

    series: list[np.ndarray] = []
    series_ids: list[str] = []
    series_starts: list[Any] = []
    raw_starts = table.column("start").to_pylist() if "start" in table.column_names else [None] * len(targets)
    max_variates = 1
    for item, st, t in zip(ids, raw_starts, targets):
        if t.ndim == 1:
            series.append(t)
            series_ids.append(item)
            series_starts.append(st)
        else:
            max_variates = max(max_variates, int(t.shape[0]))
            for d, row in enumerate(t):
                series.append(row)
                series_ids.append(f"{item}_dim{d}")
                series_starts.append(st)

    contexts: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    inst_ids: list[str] = []
    inst_starts: list[Any] = []
    for sid, st, y in zip(series_ids, series_starts, series):
        T = len(y)
        if T - pl * windows < 1:
            continue
        for w in range(windows):
            cut = T - pl * (windows - w)
            if cut < 1 or cut + pl > T:
                continue
            contexts.append(y[:cut])
            labels.append(y[cut : cut + pl])
            inst_ids.append(f"{sid}@{cut}")
            inst_starts.append(st)

    if not contexts:
        return None
    return BoomTask(
        config=cfg,
        freq=freq,
        prediction_length=pl,
        seasonality=boom_seasonality(freq),
        windows=windows,
        num_variates=max(max_variates, cfg.num_variates_hint),
        contexts=contexts,
        labels=np.stack(labels),
        item_ids=inst_ids,
        starts=inst_starts if any(s is not None for s in inst_starts) else None,
    )


def score_boom_task(
    task: BoomTask,
    forecasts: np.ndarray,
    quantiles: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute BOOM metrics (MASE, WQL/CRPS, MAE, ND, unnorm CRPS, PI80/PI60, nonneg_viol)."""
    y = task.labels.astype(np.float64)
    f = forecasts.astype(np.float64)
    if f.shape != y.shape:
        raise ValueError(f"forecast shape {f.shape} != labels {y.shape}")
    if not np.isfinite(f).all():
        raise ValueError(f"{task.config.config_name}: non-finite forecasts")
    valid = np.isfinite(y)
    valid_cnt = float(valid.sum())
    if valid_cnt <= 0:
        return {
            "MASE": math.nan,
            "MAE": math.nan,
            "ND": math.nan,
            "WQL": math.nan,
            "unnorm_CRPS": math.nan,
            "PI80_cov": math.nan,
            "PI60_cov": math.nan,
            "nonneg_viol": math.nan,
        }

    se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
    err = np.abs(y - f)
    scalable = np.isfinite(se) & (se > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ase = err / se[:, None]
    ase_valid = valid & scalable[:, None]
    mase = float(ase[ase_valid].mean()) if ase_valid.any() else math.nan

    abs_y = float(np.abs(np.where(valid, y, 0.0)).sum())
    e_sum = float(np.where(valid, err, 0.0).sum())
    mae = e_sum / valid_cnt
    nd = (e_sum / abs_y) if abs_y > 0 else math.nan

    if quantiles is None:
        q = f[..., None]
        pi80_cov = math.nan
        pi60_cov = math.nan
    else:
        q = quantiles.astype(np.float64)
        if q.shape != y.shape + (len(QUANTILES),) or not np.isfinite(q).all():
            raise ValueError(f"{task.config.config_name}: bad quantile forecast {q.shape}")
        pi80_cov = float((valid & (y >= q[..., 0]) & (y <= q[..., -1])).sum() / valid_cnt)
        pi60_cov = float((valid & (y >= q[..., 1]) & (y <= q[..., -2])).sum() / valid_cnt)

    diff = np.where(valid[..., None], y[..., None] - q, 0.0)
    pinball = np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).sum(axis=(0, 1))
    unnorm_crps = float(np.mean(2.0 * pinball / valid_cnt))
    wql = float(np.mean(2.0 * pinball / abs_y)) if abs_y > 0 else math.nan

    nonneg_series = np.array(
        [bool((obs := c[np.isfinite(c)]).size > 0 and float(obs.min()) >= 0.0) for c in task.contexts],
        dtype=bool,
    )
    if nonneg_series.any():
        nn_mask = valid & nonneg_series[:, None]
        nn_tot = float(nn_mask.sum())
        nonneg_viol = float(((f < -1e-6) & nn_mask).sum() / nn_tot) if nn_tot > 0 else 0.0
    else:
        nonneg_viol = 0.0

    return {
        "MASE": mase,
        "MAE": mae,
        "ND": nd,
        "WQL": wql,
        "unnorm_CRPS": unnorm_crps,
        "PI80_cov": pi80_cov,
        "PI60_cov": pi60_cov,
        "nonneg_viol": nonneg_viol,
    }


def relative_ratio_with_fallback(
    ours: float,
    snaive: float,
    ours_fb: float,
    snaive_fb: float,
) -> tuple[float, bool]:
    """Compute ``ours / snaive`` with BOOM zero-variability fallback when denominator is 0 or NaN."""
    if math.isfinite(ours) and math.isfinite(snaive) and snaive > 0.0:
        return ours / snaive, False
    if math.isfinite(ours_fb) and math.isfinite(snaive_fb):
        if snaive_fb > 0.0:
            return ours_fb / snaive_fb, True
        if ours_fb == 0.0 and snaive_fb == 0.0:
            return 0.0, True
    return math.nan, True


def shifted_gmean(vals: list[float], shift: float = 1e-5) -> float:
    """BOOM official shifted geometric mean: ``exp(mean(log(v + shift))) - shift``."""
    clean = [v for v in vals if math.isfinite(v) and v >= 0.0]
    if not clean:
        return math.nan
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def standard_gmean(vals: list[float]) -> float:
    clean = [math.log(v) for v in vals if math.isfinite(v) and v > 0.0]
    return math.exp(sum(clean) / len(clean)) if clean else math.nan


def build_boom_report(name: str, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# Datadog BOOM Zero-Shot Evaluation — {name}",
        "",
        f"Evaluated on **{len(rows)}** BOOM `(dataset, term)` configurations "
        "(production cloud observability telemetry, strictly zero-shot).",
        "",
        "## Aggregate Metrics (lower is better)",
        "",
        "| aggregation | rel. CRPS (WQL) | rel. MASE | n_CRPS | n_MASE |",
        "|---|---:|---:|---:|---:|",
    ]
    crps_vals = [float(r["rel_CRPS"]) for r in rows if math.isfinite(float(r["rel_CRPS"]))]
    mase_vals = [float(r["rel_MASE"]) for r in rows if math.isfinite(float(r["rel_MASE"]))]
    lines.append(
        f"| **Shifted GeoMean (`eps=1e-5`, BOOM official)** | **{shifted_gmean(crps_vals, 1e-5):.4f}** "
        f"| **{shifted_gmean(mase_vals, 1e-5):.4f}** | {len(crps_vals)} | {len(mase_vals)} |"
    )
    lines.append(
        f"| Shifted GeoMean (`eps=1e-2`) | {shifted_gmean(crps_vals, 1e-2):.4f} "
        f"| {shifted_gmean(mase_vals, 1e-2):.4f} | {len(crps_vals)} | {len(mase_vals)} |"
    )
    lines.append(
        f"| Standard GeoMean (`r > 0`) | {standard_gmean(crps_vals):.4f} "
        f"| {standard_gmean(mase_vals):.4f} | {sum(v > 0 for v in crps_vals)} | {sum(v > 0 for v in mase_vals)} |"
    )

    lines += [
        "",
        "## Reference Leaderboard Context (Toto 2.0 Report Fig. 5, full BOOM)",
        "",
        "| model | CRPS | MASE |",
        "|---|---:|---:|",
        f"| **{name} (ours, SGM 1e-5, {len(rows)} cfgs)** | **{shifted_gmean(crps_vals, 1e-5):.3f}** "
        f"| **{shifted_gmean(mase_vals, 1e-5):.3f}** |",
    ]
    for ref_name, ref_crps, ref_mase in BOOM_REFERENCES:
        lines.append(f"| {ref_name} | {ref_crps:.3f} | {ref_mase:.3f} |")

    # By term
    lines += ["", "## Breakdown by Term", "", "| term | configs | SGM CRPS (1e-5) | SGM MASE (1e-5) | win vs SNaive (CRPS) |", "|---|---:|---:|---:|---:|"]
    for term in ("short", "medium", "long"):
        sub = [r for r in rows if r["term"] == term]
        if not sub:
            continue
        sc = [float(r["rel_CRPS"]) for r in sub if math.isfinite(float(r["rel_CRPS"]))]
        sm = [float(r["rel_MASE"]) for r in sub if math.isfinite(float(r["rel_MASE"]))]
        wins = [1.0 if v < 1.0 else 0.0 for v in sc]
        wr = f"{(sum(wins) / len(wins)):.1%}" if wins else "-"
        lines.append(f"| {term} | {len(sub)} | {shifted_gmean(sc, 1e-5):.4f} | {shifted_gmean(sm, 1e-5):.4f} | {wr} |")

    # Commercial calibration & reliability
    pi80 = [float(r["PI80_cov"]) for r in rows if math.isfinite(float(r["PI80_cov"]))]
    pi60 = [float(r["PI60_cov"]) for r in rows if math.isfinite(float(r["PI60_cov"]))]
    nnv = [float(r["nonneg_viol"]) for r in rows if math.isfinite(float(r["nonneg_viol"]))]
    lat = [float(r["infer_s"]) for r in rows if math.isfinite(float(r["infer_s"]))]
    zv_c = sum(1 for r in rows if str(r.get("zero_var_crps")) in ("True", "1", "true"))
    zv_m = sum(1 for r in rows if str(r.get("zero_var_mase")) in ("True", "1", "true"))
    win_crps = sum(1 for v in crps_vals if v < 1.0) / max(1, len(crps_vals))
    win_mase = sum(1 for v in mase_vals if v < 1.0) / max(1, len(mase_vals))

    lines += ["", "## Commercial Calibration & Reliability", ""]
    if pi80:
        lines.append(f"- **Mean empirical PI80 coverage (`[q0.1, q0.9]`, ideal 80.0%):** `{sum(pi80)/len(pi80):.1%}`")
    if pi60:
        lines.append(f"- **Mean empirical PI60 coverage (`[q0.2, q0.8]`, ideal 60.0%):** `{sum(pi60)/len(pi60):.1%}`")
    if nnv:
        lines.append(f"- **Mean non-negativity violation rate:** `{sum(nnv)/len(nnv):.3%}`")
    lines.append(f"- **Win rate vs Seasonal Naive:** CRPS `{win_crps:.1%}` | MASE `{win_mase:.1%}`")
    lines.append(f"- **Zero-variability fallback count:** CRPS `{zv_c}` / MASE `{zv_m}` out of `{len(rows)}` configs")
    if lat:
        arr_l = np.asarray(lat, dtype=np.float64)
        lines.append(
            f"- **Latency per config:** p50 `{np.percentile(arr_l, 50):.3f}s` | "
            f"p95 `{np.percentile(arr_l, 95):.3f}s` | total `{arr_l.sum():.1f}s`"
        )

    # Top domains
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_dom.setdefault(str(r["domain"]), []).append(r)
    if len(by_dom) > 1:
        lines += ["", "## Breakdown by Domain", "", "| domain | configs | SGM CRPS (1e-5) | SGM MASE (1e-5) |", "|---|---:|---:|---:|"]
        for dom, sub in sorted(by_dom.items(), key=lambda kv: -len(kv[1]))[:20]:
            sc = [float(r["rel_CRPS"]) for r in sub if math.isfinite(float(r["rel_CRPS"]))]
            sm = [float(r["rel_MASE"]) for r in sub if math.isfinite(float(r["rel_MASE"]))]
            lines.append(f"| {dom} | {len(sub)} | {shifted_gmean(sc, 1e-5):.4f} | {shifted_gmean(sm, 1e-5):.4f} |")

    return "\n".join(lines) + "\n"


def download_boom(root: Path, properties_path: Path) -> None:
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {BOOM_HF_REPO} -> {root} ...")
    snapshot_download(BOOM_HF_REPO, repo_type="dataset", local_dir=str(root))
    if not properties_path.exists():
        try:
            print(f"Fetching official boom_properties.json -> {properties_path} ...")
            urllib.request.urlretrieve(BOOM_PROPERTIES_URL, str(properties_path))
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not fetch boom_properties.json ({exc}); will auto-discover Arrow dirs.")
    (root / ".download_complete").write_text("ok\n", encoding="utf-8")


def _build_predictor(args: argparse.Namespace):
    if args.model in BASELINES:
        return BASELINES[args.model], args.model
    from tsfm.benchmarks.predictor import model_predictor, parse_multi_patch
    from tsfm.training.trainer import load_model, resolve_device

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    mp_specs = parse_multi_patch(args.multi_patch)
    name = args.name or (Path(args.model).parent.name + "_boom")
    print(
        f"{args.model}: {model.num_parameters():,} params on {device} | symmetric={args.symmetric} "
        f"| multi_patch={mp_specs or '-'} | max_context={args.max_context} "
        f"| clip0={args.clip_nonnegative} | safety_clamp={args.safety_clamp_mult:g} "
        f"| fft_ds={args.fft_downsample} | mv={args.multivariate_group}"
    )
    pred = model_predictor(
        model,
        device=device,
        batch_size=args.batch_size,
        max_context=args.max_context,
        symmetric=args.symmetric,
        clip_nonnegative=args.clip_nonnegative,
        multivariate_group=args.multivariate_group,
        max_group_size=args.max_group_size,
        patch_size=args.patch_size,
        multi_patch=mp_specs,
        smart_multi_patch=args.smart_multi_patch,
        safety_clamp_mult=args.safety_clamp_mult,
        fft_downsample=args.fft_downsample,
    )
    return pred, name


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot evaluation on Datadog BOOM observability benchmark.")
    ap.add_argument("--model", default="seasonal_naive", help="seasonal_naive | naive | path to checkpoint (.pt)")
    ap.add_argument("--root", default="data/boom", help="Local directory for Datadog/BOOM Arrow files")
    ap.add_argument("--properties", default=None, help="Path to boom_properties.json (default: <root>/boom_properties.json)")
    ap.add_argument("--download", action="store_true", help="Download Datadog/BOOM and boom_properties.json, then exit")
    ap.add_argument("--name", default=None, help="Run name for reports/boom/<name>.{csv,md}")
    ap.add_argument("--out-dir", default="reports/boom")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-context", type=int, default=2048, help="Context length (Toto 2.0 uses 2048 on BOOM)")
    ap.add_argument("--patch-size", type=int, default=None)
    ap.add_argument("--multi-patch", nargs="*", default=None, help="e.g. 4:4096 8:16384 16:32768")
    ap.add_argument("--smart-multi-patch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--clip-nonnegative", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--safety-clamp-mult", type=float, default=10000.0,
                    help="Toto 2.0 decode safety clamp multiplier (default 10000 for telemetry safety; 0=off)")
    ap.add_argument("--fft-downsample", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--multivariate-group", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--max-group-size", type=int, default=32)
    ap.add_argument("--terms", nargs="*", choices=["short", "medium", "long"], default=None)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--max-datasets", type=int, default=None, help="Optional cap on number of BOOM configs (smoke test)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                    help="Resume from existing <out-dir>/<name>.csv if present")
    args = ap.parse_args()

    root = Path(args.root)
    props_path = Path(args.properties) if args.properties else (root / "boom_properties.json")
    if args.download:
        download_boom(root, props_path)
        return

    configs = build_boom_configs(root, props_path, terms_filter=args.terms, domains_filter=args.domains)
    if args.max_datasets is not None:
        configs = configs[: args.max_datasets]
    if not configs:
        raise SystemExit(f"No BOOM configs found under {root}. Run with --download first.")

    predictor, name = _build_predictor(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"

    rows: list[dict[str, Any]] = []
    done_configs: set[str] = set()
    if args.resume and csv_path.exists():
        with open(csv_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_configs.add(r["config"])
        print(f"Resuming {name}: {len(done_configs)}/{len(configs)} configs already completed.")

    t_start = time.perf_counter()
    skipped = 0
    failed = 0
    for idx, cfg in enumerate(configs, 1):
        if cfg.config_name in done_configs:
            continue
        try:
            task = load_boom_task(cfg)
            if task is None:
                skipped += 1
                continue
            t0 = time.perf_counter()
            kw: dict[str, Any] = {}
            if getattr(predictor, "accepts_item_ids", False):
                kw["item_ids"] = task.item_ids
            if getattr(predictor, "accepts_calendars", False) and task.starts is not None:
                from tsfm.models.calendar import calendar_features_from_start_freq

                kw["calendars"] = [
                    calendar_features_from_start_freq(st, task.freq, len(ctx) + task.prediction_length)
                    if st is not None
                    else None
                    for st, ctx in zip(task.starts, task.contexts)
                ]
            fc = predictor(task.contexts, task.prediction_length, task.seasonality, **kw)
            infer_s = time.perf_counter() - t0
            med, quant = fc if isinstance(fc, tuple) else (fc, None)

            sc = score_boom_task(task, med, quant)
            sn_fc = seasonal_naive(task.contexts, task.prediction_length, task.seasonality)
            sn = score_boom_task(task, sn_fc, None)

            rel_mase, zv_m = relative_ratio_with_fallback(sc["MASE"], sn["MASE"], sc["MAE"], sn["MAE"])
            rel_crps, zv_c = relative_ratio_with_fallback(
                sc["WQL"], sn["WQL"], sc["unnorm_CRPS"], sn["unnorm_CRPS"]
            )

            row = {
                "config": cfg.config_name,
                "dataset": cfg.dataset,
                "term": cfg.term,
                "freq": task.freq,
                "domain": cfg.domain,
                "metric_type": cfg.metric_type,
                "num_variates": task.num_variates,
                "n_instances": len(task.contexts),
                "prediction_length": task.prediction_length,
                "MASE": sc["MASE"],
                "WQL": sc["WQL"],
                "MAE": sc["MAE"],
                "ND": sc["ND"],
                "unnorm_CRPS": sc["unnorm_CRPS"],
                "snaive_MASE": sn["MASE"],
                "snaive_WQL": sn["WQL"],
                "snaive_MAE": sn["MAE"],
                "snaive_unnorm_CRPS": sn["unnorm_CRPS"],
                "rel_MASE": rel_mase,
                "rel_CRPS": rel_crps,
                "zero_var_mase": zv_m,
                "zero_var_crps": zv_c,
                "PI80_cov": sc["PI80_cov"],
                "PI60_cov": sc["PI60_cov"],
                "nonneg_viol": sc["nonneg_viol"],
                "infer_s": round(infer_s, 4),
            }
            rows.append(row)
            done_configs.add(cfg.config_name)

            if len(rows) % 25 == 0 or idx == len(configs):
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(rows)
                cur_c = [float(r["rel_CRPS"]) for r in rows if math.isfinite(float(r["rel_CRPS"]))]
                cur_m = [float(r["rel_MASE"]) for r in rows if math.isfinite(float(r["rel_MASE"]))]
                print(
                    f"[{idx:4d}/{len(configs)}] done={len(rows)} skip={skipped} fail={failed} "
                    f"| SGM_CRPS={shifted_gmean(cur_c, 1e-5):.4f} SGM_MASE={shifted_gmean(cur_m, 1e-5):.4f} "
                    f"| elapsed={time.perf_counter()-t_start:.0f}s",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[{idx:4d}/{len(configs)}] FAILED {cfg.config_name}: {type(exc).__name__}: {exc}", flush=True)
            continue

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    report = build_boom_report(name, rows)
    md_path.write_text(report, encoding="utf-8")
    print(f"\nSaved {csv_path} and {md_path} ({len(rows)} configs, skipped={skipped}, failed={failed})")
    print("\n".join(report.splitlines()[:25]))


if __name__ == "__main__":
    main()
