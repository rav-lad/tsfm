"""Cycle 15: GIFT-Eval of B + auxiliary fusion (``tsfm.models.aux_fusion``), same tasks, instances,
labels and denominators as ``scripts/eval_gift.py`` (``gift_eval.load_task`` / ``score``).

    python scripts/eval_gift_aux.py --model runs/c11/c11_B_s0/last.pt --fusion runs/c15/F_s0/fusion.pt \
        --split dev --max-context 4096 --full-horizon --name c15_F0 --out-dir reports/research/15_covariates/gift
    ... --aux off        # B's own path for every config (the fusion is never called)
    ... --aux shifted    # control: auxiliary channels rolled inside their history (alignment broken)

Without ``--fusion`` the fusion keeps its zero initialization (delta = 0): used to check that the
auxiliary path reproduces B. CSV columns: those of eval_gift plus ``aux_channels`` (mean number of
auxiliary channels per instance, before the model's ``max_aux`` limit).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from tsfm.benchmarks.aux_eval import aux_predictor, load_aux, shift_control
from tsfm.benchmarks.gift_eval import all_configs, load_task, score, seasonal_naive
from tsfm.models.aux_fusion import AuxConfig, AuxForecaster
from tsfm.training.trainer import load_model, resolve_device

FIELDS = ("dataset", "MASE", "ND", "WQL", "MAE", "n_instances", "prediction_length", "domain", "num_variates",
          "snaive_MASE", "snaive_WQL", "infer_s", "aux_channels")


def build(model_path: str, fusion: str | None, device) -> AuxForecaster:
    base = load_model(model_path, device)
    if fusion:
        ck = torch.load(fusion, map_location=device, weights_only=False)
        m = AuxForecaster(base, AuxConfig(**ck["aux_config"]))
        m.fusion.load_state_dict(ck["fusion"])
    else:
        m = AuxForecaster(base)
    return m.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fusion")
    ap.add_argument("--aux", choices=["on", "off", "shifted"], default="on")
    ap.add_argument("--root", default="data/gift_eval")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--terms", nargs="*", choices=["short", "medium", "long"])
    ap.add_argument("--split", choices=["test", "dev"], default="dev")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default="reports/research/15_covariates/gift")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--full-horizon", action="store_true")
    ap.add_argument("--save-preds")
    a = ap.parse_args()
    device = resolve_device(a.device)
    model = build(a.model, a.fusion, device)
    print(f"{a.model} + fusion {a.fusion or '(zero init)'}: {model.num_parameters()} on {device} | aux {a.aux} "
          f"| {model.cfg}")
    predict = aux_predictor(model, device, a.batch_size, a.max_context, symmetric=True, full_horizon=a.full_horizon)
    configs = [c for c in all_configs() if (not a.datasets or any(d in c.config_name for d in a.datasets))
               and (not a.terms or c.term in a.terms)]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name + ("_dev" if a.split == "dev" else "")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows, t0 = [], time.perf_counter()
    for cfg in configs:
        task = load_task(a.root, cfg, a.split)
        if not task.contexts:
            print(f"{cfg.config_name:<40} skipped: no {a.split} window")
            continue
        auxes = load_aux(a.root, cfg, task)
        if a.aux == "off":
            auxes = [x[:0] for x in auxes]
        elif a.aux == "shifted":
            auxes = [shift_control(x, model.cfg.aux_length, iid) for x, iid in zip(auxes, task.item_ids)]
        t1 = time.perf_counter()
        fc, fq = predict(task.contexts, auxes, task.prediction_length)
        infer_s = time.perf_counter() - t1
        if a.save_preds:
            Path(a.save_preds).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(a.save_preds) / (cfg.config_name.replace("/", "__") + ".npz"),
                                ids=np.array(task.item_ids), point=fc, quantiles=fq)
        res = {"dataset": cfg.config_name, **score(task, fc, fq), "n_instances": len(task.contexts),
               "prediction_length": task.prediction_length, "domain": cfg.domain, "num_variates": cfg.num_variates,
               "infer_s": round(infer_s, 3), "aux_channels": float(np.mean([x.shape[0] for x in auxes]))}
        if a.split == "dev":
            sn = score(task, seasonal_naive(task.contexts, task.prediction_length, task.seasonality))
            res.update(snaive_MASE=sn["MASE"], snaive_WQL=sn["WQL"])
        rows.append(res)
        print(f"{cfg.config_name:<40} n={len(task.contexts):<7} aux {res['aux_channels']:<5.1f} MASE {res['MASE']:.4f} "
              f"WQL {res['WQL']:.4f} ({infer_s:.1f}s)", flush=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else float("nan")
    print(f"{len(rows)} configs in {time.perf_counter() - t0:.0f}s | predictor time {sum(r['infer_s'] for r in rows):.0f}s"
          f" | peak GPU memory {peak:.0f} MiB")


if __name__ == "__main__":
    main()
