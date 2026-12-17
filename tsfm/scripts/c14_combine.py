"""Cycle 14 (reports/research/14_inference_context/PLAN.md): score the inference-context rules of one B
checkpoint from its saved GIFT-Eval forecasts, on CPU, one config at a time (bounded memory).

    python scripts/c14_combine.py --seed 0 --split dev --rules c1024 c8192 a1024_4096 a1024_4096_8192 c4096

Inputs: <pred root>/B<seed>_<split>_c<n>/<config>.npz, written by scripts/eval_gift.py --save-preds with
--max-context n --full-horizon and symmetric averaging (the protocol of every reported B score). Each
pass carries its own normalization (the model normalizes each history it is given; forecasts are saved
denormalized, in the original scale).

Rules: c<n> = the single pass at max context n; a<n1>_<n2>[_<n3>] = equal-weight average, level by level,
of the nine quantiles of the passes, taken in the original scale. The point forecast scored by MASE is
the averaged median (each pass's point forecast is its median, checked here). This is an average of
quantiles, not the quantiles of a mixture: its WQL and calibration are measured directly.

Checks per config: identical instance ids (series @ origin) and shapes in every pass and equal to the
task's; point == median in every pass; finite values. Evaluation denominators (seasonal error of the
full history, Seasonal Naive on the same windows for dev) come from the task, independent of the
context given to the model.

Writes <out>/c14_<rule>_s<seed>[_dev].csv (eval_gift columns + calibration columns) and
<out>/c14_calib_s<seed>[_dev].json (per rule: mean over configs of the empirical P(y <= q_tau) for the
nine levels and of the 10-90 % coverage).
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.benchmarks.gift_eval import QUANTILES, all_configs, load_task, score, seasonal_naive  # noqa: E402

FIELDS = ("dataset", "MASE", "ND", "WQL", "MAE", "n_instances", "prediction_length", "domain", "num_variates",
          "snaive_MASE", "snaive_WQL", "passes", "infer_s", "cov_10_90") + tuple(f"pit_{int(q * 10)}" for q in QUANTILES)


def contexts(rule: str) -> list[int]:
    return [int(x) for x in rule[1:].split("_")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--rules", nargs="+", required=True)
    ap.add_argument("--pred-root", default="runs/c14preds")
    ap.add_argument("--root", default="data/gift_eval")
    ap.add_argument("--out", default="reports/research/14_inference_context/gift")
    ap.add_argument("--datasets", nargs="*", help="subset (cost probe only)")
    a = ap.parse_args()
    sfx = "_dev" if a.split == "dev" else ""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    need = sorted({n for r in a.rules for n in contexts(r)})
    pdir = {n: ROOT / a.pred_root / f"B{a.seed}_{a.split}_c{n}" for n in need}
    # per-config inference time of each pass, from that pass's eval_gift csv (same directory layout)
    t_pass = {}
    for n in need:
        f = out / f"c14_B{a.seed}_c{n}{sfx}.csv"
        t_pass[n] = {r["dataset"]: float(r["infer_s"]) for r in csv.DictReader(open(f, encoding="utf-8"))} if f.exists() else {}
    rows = {r: [] for r in a.rules}
    t0 = time.time()
    cfgs = [c for c in all_configs() if not a.datasets or any(d in c.config_name for d in a.datasets)]
    for cfg in cfgs:
        task = load_task(a.root, cfg, a.split)
        if not task.contexts:
            continue
        name = cfg.config_name.replace("/", "__") + ".npz"
        ids = np.array(task.item_ids)
        q = {}
        for n in need:
            z = np.load(pdir[n] / name)
            if not np.array_equal(z["ids"], ids):
                raise SystemExit(f"{cfg.config_name} c{n}: instance ids (series @ origin) differ from the task")
            qq, pt = z["quantiles"].astype(np.float64), z["point"].astype(np.float64)
            if qq.shape != task.labels.shape + (len(QUANTILES),) or not np.isfinite(qq).all():
                raise SystemExit(f"{cfg.config_name} c{n}: bad quantiles {qq.shape}")
            if not np.array_equal(pt, qq[..., 4]):
                raise SystemExit(f"{cfg.config_name} c{n}: point forecast is not the median")
            q[n] = qq
        y = task.labels.astype(np.float64)
        valid = np.isfinite(y)
        sn = score(task, seasonal_naive(task.contexts, task.prediction_length, task.seasonality)) if a.split == "dev" else {}
        for r in a.rules:
            qm = np.mean([q[n] for n in contexts(r)], axis=0)  # level by level, original scale
            res = score(task, qm[..., 4], qm)
            pit = [float((y[valid] <= qm[..., i][valid]).mean()) for i in range(len(QUANTILES))]
            cov = float(((y >= qm[..., 0]) & (y <= qm[..., 8]))[valid].mean())
            rows[r].append({"dataset": cfg.config_name, **res, "n_instances": len(task.contexts),
                            "prediction_length": task.prediction_length, "domain": cfg.domain,
                            "num_variates": cfg.num_variates, "snaive_MASE": sn.get("MASE", ""),
                            "snaive_WQL": sn.get("WQL", ""), "passes": 2 * len(contexts(r)),
                            "infer_s": round(sum(t_pass[n].get(cfg.config_name, float("nan")) for n in contexts(r)), 3),
                            "cov_10_90": cov, **{f"pit_{i + 1}": p for i, p in enumerate(pit)}})
        del q, task
    calib = {}
    for r, rs in rows.items():
        with open(out / f"c14_{r}_s{a.seed}{sfx}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rs)
        calib[r] = {"cov_10_90": float(np.mean([x["cov_10_90"] for x in rs])),
                    "pit": [float(np.mean([x[f"pit_{i + 1}"] for x in rs])) for i in range(len(QUANTILES))],
                    "n_configs": len(rs)}
    (out / f"c14_calib_s{a.seed}{sfx}.json").write_text(json.dumps(calib, indent=1), encoding="utf-8")
    print(f"{len(cfgs)} configs, rules {a.rules}: {time.time() - t0:.0f} s, "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")


if __name__ == "__main__":
    main()
