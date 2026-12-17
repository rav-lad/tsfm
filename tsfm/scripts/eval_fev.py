"""Zero-shot evaluation on fev-bench (Shchur et al., autogluon/fev), univariate protocol.

    pip install fev            # (not a project dependency; installed on the evaluation VM)
    python scripts/eval_fev.py --model runs/r08/e0/last.pt --name e0 --out-dir reports/research/08_synthetic_generators/fev
    python scripts/eval_fev.py --model seasonal_naive        # protocol check vs the official CSV

Protocol (ours, stated in every report): the model sees the target history only. Covariates
(known / past dynamic, static) are ignored, and each column of a multivariate target is
forecast independently (as GIFT-Eval's MultivariateToUnivariate). Scores are therefore not
comparable to covariate-aware entries of the official leaderboard. Missing values in the history
are passed as NaN (our predictor masks them). Same inference as GIFT: symmetric averaging,
full horizon, context 2048.

Writes ``<name>.csv`` (one fev summary per task: SQL, MASE, WQL, WAPE ...) and ``<name>.md``:
geometric mean over tasks of SQL and MASE relative to the Seasonal Naive summaries of the same
run (``--baseline-csv``, default: computed in the same run), plus ``fev.leaderboard`` if available.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

TASKS = "https://raw.githubusercontent.com/autogluon/fev/refs/heads/main/benchmarks/fev_bench/tasks.yaml"


def _predictor(args):
    from tsfm.benchmarks.gift_eval import BASELINES
    if args.model in BASELINES:
        return BASELINES[args.model]
    from tsfm.benchmarks.predictor import model_predictor
    from tsfm.training.trainer import load_model, resolve_device

    device = resolve_device(args.device)
    model = load_model(args.model, device)
    return model_predictor(model, device, args.batch_size, args.max_context, symmetric=True, full_horizon=True)


def forecast_window(window, predict, season: int, levels) -> dict:
    import datasets

    past, _ = window.get_input_data()
    cols = list(window.target_columns)
    out = {}
    for col in cols:
        contexts = [np.asarray(ts[col], dtype=np.float64) for ts in past]
        # leading NaNs / all-NaN histories: our predictor needs at least one observed point
        contexts = [c if np.isfinite(c).any() else np.zeros(max(len(c), 1)) for c in contexts]
        res = predict(contexts, window.horizon, season)
        med, q = res if isinstance(res, tuple) else (res, None)
        rows = []
        for i in range(len(contexts)):
            row = {"predictions": np.asarray(med[i], dtype=np.float64)}
            for j, lev in enumerate(levels):
                row[str(lev)] = np.asarray(q[i, :, j] if q is not None else med[i], dtype=np.float64)
            rows.append(row)
        out[col] = datasets.Dataset.from_list(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seasonal_naive")
    ap.add_argument("--name")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--out-dir", default="reports/research/08_synthetic_generators/fev")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--limit", type=int, help="first N tasks only (smoke test)")
    ap.add_argument("--only", nargs="+", help="task names to run (smoke test)")
    args = ap.parse_args()

    import datasets
    import fev

    name = args.name or Path(args.model).parent.name or args.model
    bench = fev.Benchmark.from_yaml(args.tasks)
    tasks = bench.tasks[: args.limit] if args.limit else bench.tasks
    if args.only:
        tasks = [t for t in tasks if t.task_name in set(args.only)]
    predict = _predictor(args)
    summaries = []
    t0 = time.perf_counter()
    for task in tasks:
        t = time.perf_counter()
        preds = []
        for window in task.iter_windows():
            per_col = forecast_window(window, predict, int(task.seasonality or 1), list(task.quantile_levels or []))
            if isinstance(task.target, (list, tuple)):
                dd = datasets.DatasetDict({c: d for c, d in per_col.items()})
                preds.append(dd)
            else:
                preds.append(next(iter(per_col.values())))
        try:
            preds = [p.cast(task.predictions_schema) if hasattr(p, "cast") and not isinstance(p, datasets.DatasetDict)
                     else p for p in preds]
        except Exception:  # schema casting differs across fev versions; evaluation_summary validates anyway
            pass
        s = task.evaluation_summary(preds, model_name=name, inference_time_s=time.perf_counter() - t)
        summaries.append(dict(s))
        print(f"{task.task_name if hasattr(task, 'task_name') else s.get('dataset_config')}: "
              f"SQL {s.get('SQL', float('nan')):.3f} MASE {s.get('MASE', float('nan')):.3f}", flush=True)
    print(f"{len(summaries)} tasks in {time.perf_counter() - t0:.0f}s")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for s in summaries for k in s})
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (str(v) if isinstance(v, (list, dict)) else v) for k, v in s.items()} for s in summaries)
    lines = [f"# fev-bench (univariate protocol: no covariates) — {name}", "", f"{len(summaries)} tasks."]
    sn = out / "seasonal_naive.csv"
    if sn.exists() and name != "seasonal_naive":
        with open(sn, encoding="utf-8") as f:
            base = {r.get("task_name") or r.get("dataset_config"): r for r in csv.DictReader(f)}
        for metric in ("SQL", "MASE", "WQL"):
            r = []
            for s in summaries:
                b = base.get(s.get("task_name") or s.get("dataset_config"))
                if b and b.get(metric) not in (None, "") and float(b[metric]) > 0 and math.isfinite(float(s.get(metric, math.nan))):
                    r.append(math.log(float(s[metric]) / float(b[metric])))
            if r:
                lines.append(f"- rel. {metric} (geometric mean vs seasonal naive, same protocol): "
                             f"**{math.exp(sum(r) / len(r)):.3f}** over {len(r)} tasks")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
