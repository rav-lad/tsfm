"""Cycle 16, step 4: the two CPU probes of probe_tsfm_b.py on frozen B (PLAN.md section 5).

For one seed run (B0 or B1): per clean-dev config, in batches of at most --rows series, x = the last
<= 4096 context points (NaN left padding), q = B's saved quantiles (original units, after symmetric
averaging). Variants: B, clip, round, support (probe(x, q)) and seasonal (probe(x, q, calendar_lags(freq),
predict_median=fn)). fn reruns B unchanged on each prefix alone (its own normalization, 64-query
full-horizon forward, symmetric averaging, fp32) and returns the medians. fn removes only each row's
left padding: missing values inside the real context are kept, as in the reference run.

Checks before any use: saved ids == task ids; the B variant rescored == the reference CSV; fn on the full
x reproduces the saved medians (first batch of every config).

Outputs in reports/research/16_diagnostic/probe/: probe_<run>.csv (per config and variant) and
probe_<run>.json (aggregates, gate inputs).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
from probe_tsfm_b import calendar_lags, probe  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task, score  # noqa: E402

OUT = ROOT / "reports" / "research" / "16_diagnostic"
CKPT = {"B0": "runs/c11/c11_B_s0/last.pt", "B1": "runs/c11/c11_B_s1/last.pt"}
VARIANTS = ("B", "clip", "round", "support", "seasonal")
MAX_CONTEXT = 4096


def make_fn(run: str, device: str = "cpu"):
    import torch

    from tsfm.benchmarks.predictor import model_predictor
    from tsfm.training.trainer import load_model

    torch.set_grad_enabled(False)
    model = load_model(str(ROOT / CKPT[run]), device)
    pred = model_predictor(model, device, 256, MAX_CONTEXT, symmetric=True, full_horizon=True)
    calls = {"n": 0, "rows": 0, "s": 0.0}

    batch = {"x": None, "pad": None}

    def fn(z: np.ndarray, h: int) -> np.ndarray:
        """z [n, L] = rows of the current batch x, cut at column L (probe passes x[ids, :L]) -> B's medians
        [n, h]. Each row is matched exactly to its batch row and loses only that row's left padding, so
        missing values inside the real context stay (masked by B, as in the reference run)."""
        t0 = time.perf_counter()
        z = np.asarray(z, np.float64)
        width = z.shape[1]
        index = {}
        for i, row in enumerate(batch["x"][:, :width]):
            index.setdefault(row.tobytes(), i)
        contexts = []
        for row in z:
            i = index[row.tobytes()]
            contexts.append(row[min(batch["pad"][i], width - 1):].astype(np.float32))
        med, _ = pred(contexts, h, 1)
        calls["n"] += 1
        calls["rows"] += len(contexts)
        calls["s"] += time.perf_counter() - t0
        return np.asarray(med, np.float64)

    return fn, calls, batch


def left_pad(contexts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Last <= 4096 points of each context, NaN left padding; returns (x, padding width per row)."""
    width = min(max(len(c) for c in contexts), MAX_CONTEXT)
    x = np.full((len(contexts), width), np.nan)
    pad = np.zeros(len(contexts), np.int64)
    for i, c in enumerate(contexts):
        tail = np.asarray(c, np.float64)[-width:]
        x[i, width - len(tail):] = tail
        pad[i] = width - len(tail)
    return x, pad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(CKPT), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run = a.run
    ref = {r["dataset"]: r for r in csv.DictReader(open(OUT / "gift" / f"c16_{run}_devclean.csv"))}
    fn, calls, batch = make_fn(run, a.device)
    rows, worst_fn, worst_ref = [], 0.0, 0.0
    t_all = time.perf_counter()
    for cfg in all_configs():
        name = cfg.config_name
        if name not in ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        t0 = time.perf_counter()
        task = load_task(a.root, cfg, "dev_clean")
        z = np.load(ROOT / "runs" / "c16" / "preds" / run / (name.replace("/", "__") + ".npz"))
        if list(z["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: saved ids differ from the task")
        q_all = z["quantiles"].astype(np.float64)
        if not np.allclose(q_all[..., 4], z["point"], rtol=0, atol=1e-6 * (1 + np.abs(z["point"]).max())):
            raise AssertionError(f"{name}: saved point is not the 0.5 quantile")
        lags = tuple(int(p) for p in calendar_lags(task.freq))
        out = {v: np.empty_like(q_all) for v in VARIANTS}
        lag_all = np.zeros(len(task.contexts), np.int64)
        elig_all = np.zeros(len(task.contexts), bool)
        nonneg = np.zeros(len(task.contexts), bool)
        integer = np.zeros(len(task.contexts), bool)
        for s in range(0, len(task.contexts), a.rows):
            sl = slice(s, s + a.rows)
            x, pad = left_pad(task.contexts[sl])
            batch["x"], batch["pad"] = x, pad
            q = q_all[sl]
            if s == 0:  # fn reproduces B on the full context
                k = min(len(x), 64)
                got = fn(x[:k], task.prediction_length)
                rel = np.abs(got - q[:k, :, 4]).max() / (1 + np.abs(q[:k, :, 4]).max())
                worst_fn = max(worst_fn, float(rel))
                if rel > 1e-4:
                    raise AssertionError(f"{name}: fn does not reproduce B ({rel:.2e})")
            res, audit = probe(x, q, lags, predict_median=fn) if lags else probe(x, q)
            if "seasonal" not in res:
                res["seasonal"] = q
                audit.update(lag=np.zeros(len(x), np.int64), eligible=np.zeros(len(x), bool))
            for v in VARIANTS:
                out[v][sl] = res[v]
            lag_all[sl], elig_all[sl] = audit["lag"], audit["eligible"]
            nonneg[sl], integer[sl] = audit["nonnegative"], audit["integer"]
        y = task.labels.astype(np.float64)
        valid = np.isfinite(y)
        base = None
        for v in VARIANTS:
            qq = out[v]
            sc = score(task, qq[..., 4], qq)
            if v == "B":
                base = sc
                worst_ref = max(worst_ref, abs(sc["MASE"] - float(ref[name]["MASE"])) / float(ref[name]["MASE"]))
            inside = valid & (y >= qq[..., 0]) & (y <= qq[..., 8])
            changed = np.any(qq != out["B"], axis=(1, 2))
            rows.append({"config": name, "freq": name.rsplit("/", 2)[1], "term": cfg.term, "variant": v,
                         "MASE": sc["MASE"], "WQL": sc["WQL"], "snaive_MASE": float(ref[name]["snaive_MASE"]),
                         "snaive_WQL": float(ref[name]["snaive_WQL"]),
                         "coverage_10_90": float(inside.sum() / valid.sum()),
                         "share_windows_modified": float(changed.mean()), "n_instances": len(task.contexts),
                         "lags": " ".join(map(str, lags)), "share_eligible": float(elig_all.mean()),
                         "share_nonnegative": float(nonneg.mean()), "share_integer": float(integer.mean()),
                         "seconds": time.perf_counter() - t0 if v == "seasonal" else ""})
        sea = next(r for r in rows[::-1] if r["config"] == name and r["variant"] == "seasonal")
        print(f"{name:<40} B {base['MASE']:.4f} seasonal {sea['MASE']:.4f} modified "
              f"{sea['share_windows_modified']:.3f} {time.perf_counter() - t0:.0f}s", flush=True)

    def agg(v: str, metric: str, sel=lambda r: True) -> float:
        rs = [r for r in rows if r["variant"] == v and sel(r)]
        return math.exp(np.mean([math.log(r[metric] / r[f"snaive_{metric}"]) for r in rs]))

    def paired(v: str, sel=lambda r: True) -> float:
        b = {r["config"]: r["MASE"] for r in rows if r["variant"] == "B" and sel(r)}
        return math.exp(np.mean([math.log(r["MASE"] / b[r["config"]]) for r in rows if r["variant"] == v and sel(r)]))

    N = len({r["config"] for r in rows})
    summary = {"run": run, "configs": N, "seconds_total": time.perf_counter() - t_all,
               "fn_calls": calls, "max_fn_vs_saved_rel": worst_fn, "max_B_rescore_vs_csv_rel": worst_ref}
    not10 = lambda r: r["freq"] != "10S"  # noqa: E731
    for v in VARIANTS:
        logs = {r["config"]: math.log(r["MASE"]) for r in rows if r["variant"] == v}
        blogs = {r["config"]: math.log(r["MASE"]) for r in rows if r["variant"] == "B"}
        gain = {k: blogs[k] - logs[k] for k in logs}
        tot = sum(gain.values())
        g10 = sum(g for k, g in gain.items() if k.split("/")[1] == "10S")
        summary[v] = {
            "rel_MASE": agg(v, "MASE"), "rel_WQL": agg(v, "WQL"), "paired_MASE_ratio": paired(v),
            "rel_MASE_without_10S": agg(v, "MASE", not10), "paired_without_10S": paired(v, not10),
            "coverage_10_90_mean": float(np.mean([r["coverage_10_90"] for r in rows if r["variant"] == v])),
            "share_windows_modified_mean": float(np.mean([r["share_windows_modified"] for r in rows
                                                          if r["variant"] == v])),
            "configs_better": sum(g > 0 for g in gain.values()), "configs_worse": sum(g < 0 for g in gain.values()),
            "share_of_log_gain_from_10S": g10 / tot if tot else math.nan,
            "worst_regressions": sorted(((k, -g) for k, g in gain.items() if g < 0), key=lambda t: -t[1])[:10],
        }
    (OUT / "probe").mkdir(parents=True, exist_ok=True)
    tag = run + ("_" + "_".join(a.datasets).replace("/", "-") if a.datasets else "")
    with open(OUT / "probe" / f"probe_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "probe" / f"probe_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({v: {k: summary[v][k] for k in ("rel_MASE", "rel_WQL", "paired_MASE_ratio")}
                      for v in VARIANTS}, indent=1))


if __name__ == "__main__":
    main()
