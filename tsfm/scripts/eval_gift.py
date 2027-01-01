"""Zero-shot evaluation on GIFT-Eval (97 configs), comparable to the official leaderboard.

    # once: download the benchmark (1.6 GB) to data/gift_eval
    uv run python scripts/eval_gift.py --download
    uv run python scripts/eval_gift.py --model seasonal_naive         # protocol check vs official scores
    uv run python scripts/eval_gift.py --model runs/seed0/finetune/last.pt --max-context 4096 --full-horizon   # reported setting
    uv run python scripts/eval_gift.py --model <ckpt> --datasets m4 ett1 --terms short   # quick subset
    uv run python scripts/eval_gift.py --model <ckpt> --no-symmetric   # single pass, no x / -x averaging

Writes reports/gift_eval/<name>.csv (one row per config) and <name>.md
(leaderboard-style aggregate: geometric mean of MASE / Seasonal-Naive MASE,
next to the official scores of reference models on the same configs).

Checkpoints are scored with symmetric averaging (forecast x and -x, average the
reflected forecast; report name suffixed ``_sym``) unless ``--no-symmetric``.
The WQL column is the 9-quantile CRPS of the official leaderboard; rel. WQL is
computed by ``scripts/analyze_gift.py --summary``.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from tsfm.benchmarks.gift_eval import BASELINES, all_configs, load_reference, relative_gmean, run

REFERENCES = ("Seasonal_Naive", "Naive", "chronos_bolt_small", "Timestral-5M", "Timestral-28M")
FIELDS = ("dataset", "MASE", "ND", "WQL", "MAE", "PI80_cov", "PI60_cov", "nonneg_viol",
          "n_instances", "prediction_length", "domain", "num_variates",
          "snaive_MASE", "snaive_WQL", "infer_s")


def _predictor(args):
    if args.model in BASELINES:
        return BASELINES[args.model], args.model
    from tsfm.benchmarks.predictor import model_predictor, parse_multi_patch
    from tsfm.training.trainer import load_model, resolve_device

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    mp_specs = parse_multi_patch(args.multi_patch)
    name = args.name or ("_".join(Path(args.model).with_suffix("").parts[-2:]) + ("_sym" if args.symmetric else "")
                         + ("_ctx" + "-".join(map(str, args.context_ensemble)) if args.context_ensemble else "")
                         + ("_mp" + "-".join(str(p) for p, _ in mp_specs) if mp_specs else "")
                         + (f"_p{args.patch_size}" if args.patch_size else "")
                         + ("_fh" if args.full_horizon else "")
                         + ("_clip0" if args.clip_nonnegative else "")
                         + ("_mv" if args.multivariate_group else "")
                         + (f"_clamp{int(args.safety_clamp_mult)}" if args.safety_clamp_mult > 0 else "")
                         + ("_fftds" if args.fft_downsample else ""))
    print(f"{args.model}: {model.num_parameters():,} params on {device} | symmetric averaging {args.symmetric}"
          f" | context ensemble {args.context_ensemble or '-'} | multi-patch {mp_specs or '-'}"
          f" | patch override {args.patch_size or '-'} | full horizon {args.full_horizon}"
          f" | clip nonnegative {args.clip_nonnegative} | multivariate group {args.multivariate_group}"
          f" | safety_clamp {args.safety_clamp_mult:g} | fft_downsample {args.fft_downsample}"
          f" | calendar {args.calendar} (min_dt={args.calendar_min_dt_seconds:g}s)"
          f" | ratein {args.ratein}")
    pred = model_predictor(model, device, args.batch_size, args.max_context, symmetric=args.symmetric,
                           context_ensemble=tuple(args.context_ensemble or ()), full_horizon=args.full_horizon,
                           clip_nonnegative=args.clip_nonnegative,
                           multivariate_group=args.multivariate_group,
                           max_group_size=args.max_group_size,
                           patch_size=args.patch_size,
                           multi_patch=mp_specs,
                           smart_multi_patch=args.smart_multi_patch,
                           safety_clamp_mult=args.safety_clamp_mult,
                           fft_downsample=args.fft_downsample,
                           use_calendar=args.calendar,
                           calendar_min_dt_s=args.calendar_min_dt_seconds)
    if args.ratein:
        from tsfm.benchmarks.ratein import ratein_predictor
        pred = ratein_predictor(
            pred, max_context=args.max_context, tau=args.ratein_tau,
            base_bonus=args.ratein_base_bonus, n_bt_windows=args.ratein_windows,
            clip_nonnegative=args.clip_nonnegative,
        )
        if not args.name:
            name += "_ratein"
    return pred, name


def _report(name: str, rows: list[dict], partial: bool) -> str:
    ours = {r["dataset"]: r["MASE"] for r in rows}
    refs = {m: load_reference(m) for m in REFERENCES}
    snaive = {k: v["MASE"] for k, v in refs["Seasonal_Naive"].items()}
    lines = [f"# GIFT-Eval — {name}", ""]
    if partial:
        lines += [f"**Subset: {len(rows)} / 97 configs.** Not comparable to the leaderboard aggregate.", ""]
    lines += ["Geometric mean over configs of MASE / Seasonal-Naive MASE (lower is better; < 1 beats seasonal naive).", "",
              "| model | all | short | medium | long |", "|---|---:|---:|---:|---:|"]

    def agg(scores: dict[str, float]) -> list[str]:
        cells = []
        for term in (None, "short", "medium", "long"):
            sub = {k: v for k, v in scores.items() if k in ours and (term is None or k.endswith("/" + term))}
            cells.append(f"{relative_gmean(sub, snaive):.3f}" if sub else "-")
        return cells

    lines.append(f"| **{name}** | " + " | ".join(agg(ours)) + " |")
    for m, ref in refs.items():
        lines.append(f"| {m} (official) | " + " | ".join(agg({k: v['MASE'] for k, v in ref.items()})) + " |")
    # Also summarize rel. WQL (CRPS) & commercial calibration metrics
    import math
    snaive_wql = {k: v["WQL"] for k, v in refs["Seasonal_Naive"].items()}
    ours_wql = {r["dataset"]: r["WQL"] for r in rows}
    pi80 = [r["PI80_cov"] for r in rows if "PI80_cov" in r and math.isfinite(r["PI80_cov"])]
    pi60 = [r["PI60_cov"] for r in rows if "PI60_cov" in r and math.isfinite(r["PI60_cov"])]
    nnv = [r["nonneg_viol"] for r in rows if "nonneg_viol" in r and math.isfinite(r["nonneg_viol"])]
    lines += ["", "## Summary & Commercial Calibration", ""]
    lines.append(f"- **rel. MASE (all {len(rows)} configs):** `{relative_gmean(ours, snaive):.5f}`")
    lines.append(f"- **rel. WQL / CRPS (all {len(rows)} configs):** `{relative_gmean(ours_wql, snaive_wql):.5f}`")
    if pi80:
        lines.append(f"- **Mean empirical PI80 coverage (`[q0.1, q0.9]`, ideal 80.0%):** `{sum(pi80)/len(pi80):.1%}`")
    if pi60:
        lines.append(f"- **Mean empirical PI60 coverage (`[q0.2, q0.8]`, ideal 60.0%):** `{sum(pi60)/len(pi60):.1%}`")
    if nnv:
        lines.append(f"- **Mean non-negativity violation rate (non-negative series):** `{sum(nnv)/len(nnv):.3%}`")
    lines += ["", "| config | pl | MASE ours | Seasonal Naive | Timestral-5M | chronos_bolt_small |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        k = r["dataset"]
        lines.append(f"| {k} | {r['prediction_length']} | {r['MASE']:.3f} | {snaive[k]:.3f} | "
                     f"{refs['Timestral-5M'][k]['MASE']:.3f} | {refs['chronos_bolt_small'][k]['MASE']:.3f} |")
    return "\n".join(lines) + "\n"


def _dev_report(name: str, rows: list[dict]) -> str:
    """Dev split: geometric mean over configs of MASE (WQL) / Seasonal Naive MASE (WQL) on the
    same dev windows. Configs where Seasonal Naive scores 0 or NaN are left out."""
    import math

    def agg(metric: str, term: str | None) -> str:
        r = [math.log(x[metric] / x[f"snaive_{metric}"]) for x in rows
             if (term is None or x["dataset"].endswith("/" + term))
             and x[f"snaive_{metric}"] > 0 and math.isfinite(x[f"snaive_{metric}"]) and math.isfinite(x[metric])]
        return f"{math.exp(sum(r) / len(r)):.3f} ({len(r)})" if r else "-"

    lines = [f"# GIFT-Eval dev split — {name}", "",
             "Windows just before each config's test region (no test label is used). Geometric mean of",
             "metric / Seasonal-Naive metric on the same windows (number of configs in brackets).", "",
             "| metric | all | short | medium | long |", "|---|---:|---:|---:|---:|"]
    for metric in ("MASE", "WQL"):
        lines.append(f"| rel. {metric} | " + " | ".join(agg(metric, t) for t in (None, "short", "medium", "long")) + " |")
    pi80 = [r["PI80_cov"] for r in rows if "PI80_cov" in r and math.isfinite(r["PI80_cov"])]
    pi60 = [r["PI60_cov"] for r in rows if "PI60_cov" in r and math.isfinite(r["PI60_cov"])]
    nnv = [r["nonneg_viol"] for r in rows if "nonneg_viol" in r and math.isfinite(r["nonneg_viol"])]
    if pi80:
        lines += [
            "",
            f"- **Commercial calibration:** mean PI80 coverage = `{sum(pi80)/len(pi80):.1%}` (ideal `80.0%`), "
            f"mean PI60 coverage = `{sum(pi60)/len(pi60):.1%}` (ideal `60.0%`), "
            f"mean non-negativity violation = `{sum(nnv)/len(nnv):.3%}`.",
        ]
    lines += ["", "| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['dataset']} | {r['prediction_length']} | {r['n_instances']} | {r['MASE']:.3f} | {r['snaive_MASE']:.3f} "
              f"| {r['WQL']:.3f} | {r['snaive_WQL']:.3f} |" for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seasonal_naive", help="seasonal_naive | naive | path to a checkpoint")
    ap.add_argument("--root", default="data/gift_eval")
    ap.add_argument("--download", action="store_true", help="download Salesforce/GiftEval to --root and exit")
    ap.add_argument("--datasets", nargs="*", help="keep configs whose name contains one of these strings")
    ap.add_argument("--terms", nargs="*", choices=["short", "medium", "long"])
    ap.add_argument("--split", choices=["test", "dev", "dev_clean"], default="test",
                    help="dev: windows just before the config's own test region (report suffixed _dev); "
                         "dev_clean: before the earliest test region of every term and frequency of the "
                         "same series (report suffixed _devclean)")
    ap.add_argument("--name")
    ap.add_argument("--out-dir", default="reports/gift_eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--context-ensemble", type=int, nargs="*",
                    help="average the forecasts made with these context lengths (replaces --max-context)")
    ap.add_argument("--patch-size", type=int, default=None,
                    help="explicit patch size override for ForecasterV6 multi-patch models (e.g. 4, 8, 16)")
    ap.add_argument("--multi-patch", nargs="*", default=None,
                    help="native multi-patch pro averaging as PATCH:MAX_CTX pairs (e.g. 4:2048 8:8192 16:32768)")
    ap.add_argument("--smart-multi-patch", action=argparse.BooleanOptionalAction, default=True,
                    help="filter multi-patch scales to >=4 patches and <=4x context ratio (default True)")
    ap.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True,
                    help="also forecast -x and average the reflected forecast (2x inference cost)")
    ap.add_argument("--full-horizon", action="store_true",
                    help="always ask the model for max_horizon steps and keep the first prediction_length "
                         "(the number of future queries seen in training; report suffixed _fh)")
    ap.add_argument("--clip-nonnegative", action=argparse.BooleanOptionalAction, default=False,
                    help="clip forecasts to >= 0 for series whose visible history is entirely non-negative")
    ap.add_argument("--safety-clamp-mult", type=float, default=0.0,
                    help="Toto 2.0 decode safety clamp multiplier (e.g. 10000 -> [min-1e4*s, max+1e4*s]; 0=off)")
    ap.add_argument("--fft-downsample", action=argparse.BooleanOptionalAction, default=False,
                    help="Reverso Alg. 5 FFT auto-downsampling when dominant period exceeds effective context")
    ap.add_argument("--calendar", action=argparse.BooleanOptionalAction, default=True,
                    help="enable universal calendar features on V8+ models (default True)")
    ap.add_argument("--calendar-min-dt-seconds", type=float, default=60.0,
                    help="minimum sampling interval (seconds) for calendar features (default 60s skips 10S telemetry)")
    ap.add_argument("--multivariate-group", action=argparse.BooleanOptionalAction, default=False,
                    help="group aligned variates of multivariate GIFT-Eval items for cross-channel inference")
    ap.add_argument("--max-group-size", type=int, default=32,
                    help="maximum variates per multivariate group (default 32 covers all GIFT-Eval datasets)")
    ap.add_argument("--ratein", action=argparse.BooleanOptionalAction, default=False,
                    help="enable parameter-free per-series multi-rate + multi-context causal backtest blending")
    ap.add_argument("--ratein-tau", type=float, default=0.08, help="softmax temperature for RateIN backtest weights")
    ap.add_argument("--ratein-base-bonus", type=float, default=0.05, help="relative prior bonus for native base view")
    ap.add_argument("--ratein-windows", type=int, default=2, help="number of non-overlapping causal backtest windows")
    ap.add_argument("--save-preds", help="directory for each config's forecasts (.npz), for external re-scoring")
    args = ap.parse_args()

    if args.download:
        from huggingface_hub import snapshot_download

        print(snapshot_download("Salesforce/GiftEval", repo_type="dataset", local_dir=args.root))
        return

    configs = [c for c in all_configs()
               if (not args.datasets or any(d in c.config_name for d in args.datasets))
               and (not args.terms or c.term in args.terms)]
    predictor, name = _predictor(args)
    t0 = time.perf_counter()
    name += {"dev": "_dev", "dev_clean": "_devclean"}.get(args.split, "")
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:  # pragma: no cover
        torch = None
    rows = list(run(args.root, predictor, configs, split=args.split, save_dir=args.save_preds))
    total = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch is not None and torch.cuda.is_available() else float("nan")
    print(f"{len(rows)} configs in {total:.0f}s | predictor time {sum(r['infer_s'] for r in rows):.0f}s"
          f" | peak GPU memory {peak:.0f} MiB")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    report = _dev_report(name, rows) if args.split != "test" else _report(name, rows, partial=len(rows) < 97)
    (out / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n".join(report.splitlines()[:12]))
    print(f"-> {out / (name + '.csv')}, {out / (name + '.md')}")


if __name__ == "__main__":
    main()
