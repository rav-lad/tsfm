"""Evaluate a TSFM checkpoint on fev-bench (AutoGluon / Amazon Science, 100 diverse tasks)
with automatic strict 0-overlap auditing against GiftEvalPretrain and GIFT-Eval.

Requires the lightweight ``fev`` package (does not modify uv.lock):
    uv run --with fev python scripts/eval_fev.py --model runs/.../ema.pt --name tsfm_v4_hybrid

Or with a quick smoke subset:
    uv run --with fev python scripts/eval_fev.py --model runs/.../ema.pt --max-tasks 5 --name smoke

Outputs:
    reports/fev_bench/<name>_summaries.csv   (official fev summary format, compatible with fev.leaderboard)
    reports/fev_bench/<name>_report.md       (ALL tasks + STRICT 0-OVERLAP unseen subset breakdown)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsfm.benchmarks.gift_eval import MED_LONG_DATASETS, QUANTILES, SHORT_DATASETS
from tsfm.benchmarks.predictor import model_predictor, parse_multi_patch
from tsfm.training.trainer import load_model, resolve_device

DEFAULT_FEV_BENCH_YAML = (
    "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks.yaml"
)

# Canonical tokens from Salesforce/GiftEvalPretrain (83 packed families) for overlap auditing
DEFAULT_PRETRAIN_FAMILIES = frozenset({
    "alibaba_cluster", "australian_electricity", "azure_vm", "bdg", "beijing_air",
    "beijing_subway", "bitcoin", "borealis", "borg_cluster", "buildings_900k", "bull",
    "cdc_fluview", "china_air", "cif_2016", "cmip6", "cockatoo", "covid19_energy",
    "covid_mobility", "elecdemand", "elf", "era5", "extended_web_traffic", "favorita",
    "fred_md", "gfc12", "gfc14", "gfc17", "hog", "hzmetro", "ideal", "kaggle_web_traffic",
    "kdd2022", "kdd_cup_2022", "largest", "lcl", "london_smart_meters", "los_loop", "m1_", "m3_", "m5",
    "monash_m3", "nn5", "oikolab", "pdb", "pedestrian_counts", "pems", "project_tycho",
    "q_traffic", "q-traffic", "residential_load", "residential_pv", "rideshare", "sceaux",
    "shmetro", "smart", "solar_power", "spain", "subseasonal", "sunspot", "taxi_30min",
    "tourism", "traffic_hourly", "traffic_weekly", "uber_tlc", "vehicle_trips", "weather",
    "wiki", "wind_farms", "wind_power",
})

DEFAULT_GIFTEVAL_FAMILIES = frozenset({
    ds.split("/")[0].lower().replace("_with_missing", "")
    for ds in (SHORT_DATASETS + MED_LONG_DATASETS)
} | {"saugeen", "ett", "m4", "electricity", "solar", "jena_weather", "bitbrains", "bizitobs"})


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def load_pretrain_tokens(manifest_path: str | None) -> set[str]:
    tokens = set(DEFAULT_PRETRAIN_FAMILIES)
    if manifest_path and Path(manifest_path).exists():
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for k in man.get("subset_counts", {}):
            nk = _norm(k)
            tokens.add(nk)
            if nk.startswith("chronos_"):
                tokens.add(nk[len("chronos_"):])
            if nk == "kdd2022":
                tokens.add("kdd_cup_2022")
    return tokens


def _token_matches(tok: str, hay: str) -> bool:
    nt = _norm(tok)
    if not nt:
        return False
    if len(nt) >= 3:
        return nt in hay
    if len(nt) == 2:
        # Word/underscore boundary match so short family names like "m5" match "m5_1d"
        # without false positives on substrings like "m50" or "pm5".
        return re.search(rf"(?:^|_){re.escape(nt)}(?:_|$)", hay) is not None
    return False


def classify_overlap(task_name: str, dataset_config: str, pretrain_tokens: set[str]) -> tuple[bool, bool]:
    """Return (overlaps_pretrain, overlaps_gifteval) using conservative boundary-aware matching."""
    hay = f"{_norm(task_name)}__{_norm(dataset_config)}"
    ov_pre = any(_token_matches(tok, hay) for tok in pretrain_tokens)
    ov_ge = any(_token_matches(tok, hay) for tok in DEFAULT_GIFTEVAL_FAMILIES)
    return ov_pre, ov_ge


def _extract_target_columns(task: Any) -> list[str]:
    if hasattr(task, "target_columns") and task.target_columns:
        return list(task.target_columns)
    if hasattr(task, "target_column") and task.target_column:
        return [str(task.target_column)]
    return ["target"]


_EMPTY_EVENT_TOKENS = frozenset({"", "0", "0.0", "none", "null", "nan", "noevent", "no_event", "false"})


def _to_float_array(seq: Any, cat_map: dict[Any, float] | None = None) -> tuple[np.ndarray, dict[Any, float]]:
    """Convert numeric, boolean or string/categorical sequence cleanly into float32 (NaN for None/NaN).

    String/categorical event columns (e.g. Rossmann ``StateHoliday``, M5 ``event_*``) are mapped to
    a clean binary ``{0.0, 1.0}`` event-presence indicator instead of arbitrary ordered integers
    ``1, 2, 3, ...`` so continuous scalers never invent spurious magnitude orderings!
    """
    if cat_map is None:
        cat_map = {}
    try:
        arr = np.asarray(seq, dtype=np.float32)
        return arr, cat_map
    except (ValueError, TypeError):
        out = np.empty(len(seq), dtype=np.float32)
        for idx, val in enumerate(seq):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                out[idx] = 0.0
            elif isinstance(val, (bool, np.bool_)):
                out[idx] = 1.0 if val else 0.0
            else:
                s = str(val).strip().lower()
                out[idx] = 0.0 if s in _EMPTY_EVENT_TOKENS else 1.0
        return out, cat_map


def _fast_timestamps_to_epoch_s(seq: Any) -> np.ndarray | None:
    """Fast vectorized timestamp sequence -> float64 UNIX seconds (~50x faster than pandas loop)."""
    try:
        arr = np.asarray(seq)
        if np.issubdtype(arr.dtype, np.datetime64):
            return arr.astype("datetime64[s]").astype(np.int64).astype(np.float64)
        # Fast NumPy ISO8601 parse (works on naive ISO strings in HuggingFace datasets)
        return arr.astype("datetime64[s]").astype(np.int64).astype(np.float64)
    except Exception:  # noqa: BLE001
        try:
            return pd.to_datetime(seq, utc=True).asi8.astype(np.float64) / 1e9
        except Exception:  # noqa: BLE001
            return None


def _predict_fev_window(
    predictor: Any,
    window: Any,
    target_cols: list[str],
    horizon: int,
    seasonality: int,
    multivariate_group: bool,
    past_cov_cols: list[str] | None = None,
    known_cov_cols: list[str] | None = None,
    use_covariates: bool = False,
    max_covariates: int = 16,
    require_known_future: bool = True,
) -> Any:
    """Run our TSFM predictor on one fev EvaluationWindow and return a fev-compatible Dataset/DatasetDict."""
    import datasets

    past_data, future_data = window.get_input_data()
    n_items = len(past_data)
    q_keys = [f"{q:.1f}" for q in QUANTILES]

    # Optional universal calendar features when model supports calendar_dim > 0 (TSFM V8+)
    cals: list[np.ndarray | None] | None = None
    if getattr(predictor, "accepts_calendars", False):
        from tsfm.models.calendar import MIN_REAL_EPOCH_S, calendar_features_from_epoch_s

        min_dt_s = float(getattr(predictor, "calendar_min_dt_s", 60.0))
        cals = []
        has_ts = "timestamp" in past_data.column_names
        has_fts = future_data is not None and "timestamp" in future_data.column_names
        if has_ts:
            past_ts_col = past_data["timestamp"]
            fut_ts_col = future_data["timestamp"] if has_fts else None
            for i in range(n_items):
                pts = _fast_timestamps_to_epoch_s(past_ts_col[i])
                if pts is None or pts.size == 0 or float(pts[0]) < MIN_REAL_EPOCH_S:
                    cals.append(None)
                    continue
                if fut_ts_col is not None and len(fut_ts_col[i]) >= horizon:
                    fts = _fast_timestamps_to_epoch_s(fut_ts_col[i][:horizon])
                else:
                    fts = None
                dt_est = float(np.median(np.diff(pts))) if pts.size >= 2 else 3600.0
                if not math.isfinite(dt_est) or dt_est <= 0.0:
                    dt_est = 3600.0
                if fts is not None and fts.size == horizon:
                    all_ts = np.concatenate([pts, fts])
                else:
                    all_ts = np.concatenate([pts, pts[-1] + np.arange(1, horizon + 1, dtype=np.float64) * dt_est])
                if dt_est < min_dt_s or dt_est >= 360.0 * 86400.0:
                    cals.append(None)
                else:
                    cals.append(calendar_features_from_epoch_s(all_ts, max(dt_est, 1.0)))
        else:
            cals = None

    p_cols = list(past_cov_cols or [])
    k_cols = list(known_cov_cols or [])
    has_covs = (
        use_covariates
        and (bool(k_cols) if require_known_future else bool(p_cols or k_cols))
        and hasattr(predictor, "predict_covariates")
    )

    if has_covs:
        # Prioritize known-future covariates first, then past-only, capped cleanly at max_covariates
        k_use = k_cols[:max_covariates]
        p_use = p_cols[: max(0, max_covariates - len(k_use))]
        items = []
        for i in range(n_items):
            prow = past_data[i]
            frow = future_data[i] if future_data is not None else {}
            t_list = [np.asarray(prow[col], dtype=np.float32) for col in target_cols]
            p_list = []
            for col in p_use:
                if col in prow:
                    arr, _ = _to_float_array(prow[col])
                    p_list.append(arr)
            k_list = []
            for col in k_use:
                if col in prow and col in frow:
                    ap, cmap = _to_float_array(prow[col])
                    af, _ = _to_float_array(frow[col], cat_map=cmap)
                    k_list.append((ap, af))
            items.append((t_list, p_list, k_list))
        cov_kw = {"calendars": cals} if cals is not None else {}
        res = predictor.predict_covariates(items, horizon, seasonality, **cov_kw)
        med, quant = res if isinstance(res, tuple) else (res, None)  # [N, D, H], [N, D, H, 9]
        if len(target_cols) == 1:
            records: dict[str, list[Any]] = {"predictions": med[:, 0].tolist()}
            for qi, qk in enumerate(q_keys):
                records[qk] = quant[:, 0, :, qi].tolist() if quant is not None else med[:, 0].tolist()
            return datasets.Dataset.from_dict(records)
        out_dict: dict[str, datasets.Dataset] = {}
        for d, col in enumerate(target_cols):
            records = {"predictions": med[:, d].tolist()}
            for qi, qk in enumerate(q_keys):
                records[qk] = quant[:, d, :, qi].tolist() if quant is not None else med[:, d].tolist()
            out_dict[col] = datasets.Dataset.from_dict(records)
        return datasets.DatasetDict(out_dict)

    if len(target_cols) == 1:
        col = target_cols[0]
        ctxs = [np.asarray(row[col], dtype=np.float32) for row in past_data]
        uni_kw = {"calendars": cals} if cals is not None else {}
        res = predictor(ctxs, horizon, seasonality, **uni_kw)
        med, quant = res if isinstance(res, tuple) else (res, None)
        records: dict[str, list[Any]] = {"predictions": med.tolist()}
        for qi, qk in enumerate(q_keys):
            records[qk] = quant[:, :, qi].tolist() if quant is not None else med.tolist()
        return datasets.Dataset.from_dict(records)

    # Multivariate fev task: group aligned variates per item so GroupAttention works if enabled
    ctxs: list[np.ndarray] = []
    item_ids: list[str] = []
    mv_cals: list[np.ndarray | None] = []
    for i, row in enumerate(past_data):
        for d, col in enumerate(target_cols):
            arr = np.asarray(row[col], dtype=np.float32)
            ctxs.append(arr)
            item_ids.append(f"item{i}_dim{d}@{len(arr)}")
            if cals is not None:
                mv_cals.append(cals[i])

    mv_kw: dict[str, Any] = {}
    if multivariate_group and getattr(predictor, "accepts_item_ids", False):
        mv_kw["item_ids"] = item_ids
    if cals is not None:
        mv_kw["calendars"] = mv_cals
    res = predictor(ctxs, horizon, seasonality, **mv_kw)
    med, quant = res if isinstance(res, tuple) else (res, None)

    D = len(target_cols)
    out_dict: dict[str, datasets.Dataset] = {}
    for d, col in enumerate(target_cols):
        idxs = list(range(d, n_items * D, D))
        records = {"predictions": med[idxs].tolist()}
        for qi, qk in enumerate(q_keys):
            records[qk] = quant[idxs, :, qi].tolist() if quant is not None else med[idxs].tolist()
        out_dict[col] = datasets.Dataset.from_dict(records)
    return datasets.DatasetDict(out_dict)


def _gmean(vals: list[float]) -> float:
    clean = [math.log(v) for v in vals if math.isfinite(v) and v > 0]
    return math.exp(sum(clean) / len(clean)) if clean else float("nan")


def build_markdown_report(name: str, df: pd.DataFrame) -> str:
    lines = [
        f"# fev-bench Evaluation — {name}",
        "",
        "Independent external generalization benchmark (Amazon / AutoGluon `fev-bench`).",
        "Strict 0-overlap subset excludes any task matching `GiftEvalPretrain` OR `GIFT-Eval` names.",
        "",
    ]

    def section(title: str, sub: pd.DataFrame) -> list[str]:
        if sub.empty:
            return [f"### {title} (0 tasks)", ""]
        out = [f"### {title} ({len(sub)} tasks)", ""]
        m_col = "test_error" if "test_error" in sub.columns else None
        out.append("| metric | value |")
        out.append("|---|---:|")
        if m_col:
            out.append(f"| mean `{m_col}` (primary task metric) | {sub[m_col].mean():.4f} |")
            out.append(f"| gmean `{m_col}` | {_gmean(sub[m_col].tolist()):.4f} |")
        if "rel_vs_snaive" in sub.columns and sub["rel_vs_snaive"].notna().any():
            g_rel = _gmean(sub["rel_vs_snaive"].dropna().tolist())
            out.append(f"| **gmean `rel_vs_snaive` (primary metric / Seasonal Naive)** | **{g_rel:.4f}** |")
            out.append(f"| **Skill score (`1 - gmean rel_vs_snaive`, higher=better)** | **{(1.0 - g_rel)*100:+.2f}%** |")
        for col in ("rel_MASE_vs_snaive", "rel_SQL_vs_snaive", "MASE", "SQL", "WQL"):
            if col in sub.columns and sub[col].notna().any():
                out.append(f"| gmean `{col}` | {_gmean(sub[col].dropna().tolist()):.4f} |")
        if "win_vs_snaive" in sub.columns and sub["win_vs_snaive"].notna().any():
            out.append(f"| win rate vs Seasonal Naive | {sub['win_vs_snaive'].mean():.1%} |")
        out.append("")
        return out

    lines += section("ALL fev-bench tasks", df)
    lines += section("STRICT 0-OVERLAP unseen tasks (no GiftEvalPretrain, no GIFT-Eval)", df[df["strict_unseen"]])
    lines += section("Unseen vs GIFT-Eval only (may overlap GiftEvalPretrain)", df[~df["overlap_gifteval"]])

    lines += [
        "## Per-task summary",
        "",
        "| task | config | horizon | mv | unseen | test_error | rel_vs_snaive | infer_s |",
        "|---|---|---:|:---:|:---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        rel = f"{r['rel_vs_snaive']:.3f}" if pd.notna(r.get("rel_vs_snaive")) else "-"
        te = f"{r['test_error']:.4f}" if pd.notna(r.get("test_error")) else "-"
        lines.append(
            f"| {r['task_name']} | {r['dataset_config']} | {int(r['horizon'])} | "
            f"{'Y' if r['is_multivariate'] else 'N'} | {'Y' if r['strict_unseen'] else 'N'} | "
            f"{te} | {rel} | {r['inference_time_s']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a TSFM checkpoint on fev-bench.")
    ap.add_argument("--model", required=True, help="Path to checkpoint (.pt)")
    ap.add_argument("--name", required=True, help="Model name for reports/fev_bench/<name>_*")
    ap.add_argument("--tasks-yaml", default=DEFAULT_FEV_BENCH_YAML, help="Path or URL to fev tasks.yaml")
    ap.add_argument("--pretrain-manifest", default=None, help="Optional GiftEvalPretrain manifest.json for overlap check")
    ap.add_argument("--out-dir", default="reports/fev_bench")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--clip-nonnegative", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--safety-clamp-mult", type=float, default=0.0,
                    help="Toto 2.0 decode safety clamp multiplier (e.g. 10000 -> [min-1e4*s, max+1e4*s]; 0=off)")
    ap.add_argument("--fft-downsample", action=argparse.BooleanOptionalAction, default=False,
                    help="Reverso Alg. 5 FFT auto-downsampling when dominant period exceeds effective context")
    ap.add_argument("--multivariate-group", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--patch-size", type=int, default=None, help="explicit patch size override for ForecasterV6")
    ap.add_argument("--multi-patch", nargs="*", default=None,
                    help="native multi-patch pro averaging as PATCH:MAX_CTX pairs (e.g. 4:2048 8:8192 16:32768)")
    ap.add_argument("--smart-multi-patch", action=argparse.BooleanOptionalAction, default=True,
                    help="filter multi-patch scales to >=4 patches and <=4x context ratio (default True)")
    ap.add_argument("--use-covariates", action=argparse.BooleanOptionalAction, default=False,
                    help="pass past_dynamic (PAST_ONLY) and known_dynamic (KNOWN_FUTURE) covariates to V6/V8")
    ap.add_argument("--covariate-require-known-future", action=argparse.BooleanOptionalAction, default=True,
                    help="only invoke covariate adapter when >=1 known_dynamic covariate exists (default True)")
    ap.add_argument("--max-covariates", type=int, default=16)
    ap.add_argument("--calendar", action=argparse.BooleanOptionalAction, default=True,
                    help="enable universal calendar features on V8+ models (default True)")
    ap.add_argument("--calendar-min-dt-seconds", type=float, default=60.0,
                    help="minimum sampling interval (seconds) for calendar features (default 60s)")
    ap.add_argument("--ratein", action=argparse.BooleanOptionalAction, default=False,
                    help="enable parameter-free per-series multi-rate + multi-context causal backtest blending")
    ap.add_argument("--ratein-tau", type=float, default=0.08)
    ap.add_argument("--ratein-base-bonus", type=float, default=0.05)
    ap.add_argument("--ratein-windows", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=None, help="Optional cap on number of tasks (for smoke tests)")
    ap.add_argument("--datasets", nargs="*", default=None, help="Optional substring filter on task/config names")
    ap.add_argument("--score-snaive", action=argparse.BooleanOptionalAction, default=True,
                    help="Also compute Seasonal Naive on each task to report exact relative ratios")
    args = ap.parse_args()

    try:
        import fev
    except ImportError as exc:
        raise SystemExit(
            "fev is not installed. Run with: uv run --with fev python scripts/eval_fev.py ..."
        ) from exc

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    mp_specs = parse_multi_patch(args.multi_patch)
    predictor = model_predictor(
        model,
        device=device,
        batch_size=args.batch_size,
        max_context=args.max_context,
        symmetric=args.symmetric,
        clip_nonnegative=args.clip_nonnegative,
        multivariate_group=args.multivariate_group,
        patch_size=args.patch_size,
        multi_patch=mp_specs,
        smart_multi_patch=args.smart_multi_patch,
        safety_clamp_mult=args.safety_clamp_mult,
        fft_downsample=args.fft_downsample,
        use_calendar=args.calendar,
        calendar_min_dt_s=args.calendar_min_dt_seconds,
    )
    if args.ratein:
        from tsfm.benchmarks.ratein import ratein_predictor
        predictor = ratein_predictor(
            predictor, max_context=args.max_context, tau=args.ratein_tau,
            base_bonus=args.ratein_base_bonus, n_bt_windows=args.ratein_windows,
            clip_nonnegative=args.clip_nonnegative,
        )
    print(
        f"Loaded {args.model} ({model.num_parameters():,} params) on {device} "
        f"| multi_patch={mp_specs or '-'} | use_covariates={args.use_covariates} | ratein={args.ratein}"
    )

    benchmark = fev.Benchmark.from_yaml(args.tasks_yaml)
    tasks = list(benchmark.tasks)
    if args.datasets:
        tasks = [
            t for t in tasks
            if any(d.lower() in f"{t.task_name} {t.dataset_config}".lower() for d in args.datasets)
        ]
    if args.max_tasks is not None:
        tasks = tasks[: args.max_tasks]
    print(f"Running {len(tasks)} fev tasks from {args.tasks_yaml}")

    pretrain_tokens = load_pretrain_tokens(args.pretrain_manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.name}_summaries.csv"

    summaries: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, 1):
        t0 = time.perf_counter()
        target_cols = _extract_target_columns(task)
        past_cov_cols = list(getattr(task, "past_dynamic_columns", None) or [])
        known_cov_cols = list(getattr(task, "known_dynamic_columns", None) or [])
        seas = int(getattr(task, "seasonality", 1) or 1)
        try:
            preds_per_win = []
            snaive_per_win = []
            for window in task.iter_windows():
                preds_per_win.append(
                    _predict_fev_window(
                        predictor, window, target_cols, int(task.horizon), seas, args.multivariate_group,
                        past_cov_cols=past_cov_cols, known_cov_cols=known_cov_cols,
                        use_covariates=args.use_covariates, max_covariates=args.max_covariates,
                        require_known_future=args.covariate_require_known_future,
                    )
                )
                if args.score_snaive:
                    from tsfm.benchmarks.gift_eval import BASELINES
                    snaive_per_win.append(
                        _predict_fev_window(
                            BASELINES["seasonal_naive"], window, target_cols, int(task.horizon), seas, False
                        )
                    )
            dt = time.perf_counter() - t0
            summary = dict(task.evaluation_summary(preds_per_win, model_name=args.name))
            summary["inference_time_s"] = round(dt, 2)
            summary["is_multivariate"] = len(target_cols) > 1
            ov_pre, ov_ge = classify_overlap(str(task.task_name), str(task.dataset_config), pretrain_tokens)
            summary["overlap_pretrain"] = ov_pre
            summary["overlap_gifteval"] = ov_ge
            summary["strict_unseen"] = (not ov_pre) and (not ov_ge)

            if args.score_snaive:
                sn_sum = dict(task.evaluation_summary(snaive_per_win, model_name="seasonal_naive"))
                sn_err = sn_sum.get("test_error")
                my_err = summary.get("test_error")
                if sn_err and my_err is not None and math.isfinite(sn_err) and sn_err > 0 and math.isfinite(my_err):
                    summary["snaive_test_error"] = sn_err
                    summary["rel_vs_snaive"] = my_err / sn_err
                    summary["win_vs_snaive"] = float(my_err < sn_err)
                else:
                    summary["snaive_test_error"] = math.nan
                    summary["rel_vs_snaive"] = math.nan
                    summary["win_vs_snaive"] = math.nan
                for mk in ("MASE", "SQL"):
                    sv, mv = sn_sum.get(mk), summary.get(mk)
                    if sv and mv is not None and math.isfinite(sv) and sv > 0 and math.isfinite(mv):
                        summary[f"rel_{mk}_vs_snaive"] = mv / sv
                    else:
                        summary[f"rel_{mk}_vs_snaive"] = math.nan

            summaries.append(summary)
            rel_str = f"{summary['rel_vs_snaive']:.3f}" if pd.notna(summary.get("rel_vs_snaive")) else "-"
            tag = "UNSEEN" if summary["strict_unseen"] else "overlap"
            print(
                f"[{idx:3d}/{len(tasks)}] {task.task_name:<36} ({tag:<7}) "
                f"err={summary.get('test_error', float('nan')):.4f} rel={rel_str} ({dt:.1f}s)"
            )
            pd.DataFrame(summaries).to_csv(csv_path, index=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[{idx:3d}/{len(tasks)}] FAILED {task.task_name}: {type(exc).__name__}: {exc}")
            continue

    df = pd.DataFrame(summaries)
    df.to_csv(csv_path, index=False)
    md_path = out_dir / f"{args.name}_report.md"
    report = build_markdown_report(args.name, df)
    md_path.write_text(report, encoding="utf-8")
    print(f"\nSaved {csv_path} and {md_path}")
    print("\n".join(report.splitlines()[:25]))


if __name__ == "__main__":
    main()
