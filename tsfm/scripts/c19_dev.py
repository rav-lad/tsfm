"""Cycle 19 clean-dev evaluation of B, A, M and B+C16, A+C16, M+C16 (local CPU, per-config outputs).

Per config: one B pass (x and -x) per batch gives B, A and M (c19_common.predict_systems, symmetrized,
context <= 4096, full 1024-step horizon then crop). B must reproduce runs/c16/preds/<run>. Then, in
batches of <= 512 series as c16_probe.py, the local C16 selector (probe_tsfm_b.probe, unchanged) runs
once per system with that system's OWN historical medians; the prefix passes are shared (one B pass per
prefix, cached for the three systems). Prefixes lose only their left padding (as c16_probe.make_fn).
Scores with gift_eval.score; lead parts (1-16, 17-96, 97-384, 385+) sum to each config's MASE.
Writes runs/c19/dev/<run>/<config>.json (resume: existing configs are skipped).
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
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))
import c19_common as cc  # noqa: E402
from c16_probe import left_pad  # noqa: E402
from probe_tsfm_b import calendar_lags, probe  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task, score, seasonal_error  # noqa: E402

BUCKETS = ((0, 16), (16, 96), (96, 384), (384, 10**9))
SYSTEMS = ("B", "A", "M")


def lead_parts(task, f):
    y = task.labels.astype(np.float64)
    se = np.array([seasonal_error(c.astype(np.float64), task.seasonality) for c in task.contexts])
    ok = np.isfinite(y) & (np.isfinite(se) & (se > 0))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(ok, np.abs(y - f.astype(np.float64)) / se[:, None], 0.0)
    cnt = ok.sum()
    return [float(a[:, lo:hi].sum() / cnt) for lo, hi in BUCKETS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    print(f"device {cc.DEVICE}", flush=True)
    run = a.run
    th = np.load(ROOT / "runs" / "c19" / f"theta_{run}.npz")
    thetas = {"B": None, "A": th["A"], "M": th["M"]}
    model = cc.load_b(run)
    h0 = cc.state_hash(model)
    probe_ref = {r["config"]: r for r in csv.DictReader(open(ROOT / "reports/research/16_diagnostic/probe"
                                                              / f"probe_{run}.csv")) if r["variant"] == "seasonal"}
    out = ROOT / "runs" / "c19" / "dev" / run
    out.mkdir(parents=True, exist_ok=True)
    t_all, c_all = time.perf_counter(), time.process_time()
    for cfg in all_configs():
        name = cfg.config_name
        if name not in probe_ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        key = name.replace("/", "__")
        if (out / f"{key}.json").exists():
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        task = load_task(a.root, cfg, "dev_clean")
        saved = np.load(ROOT / "runs" / "c16" / "preds" / run / f"{key}.npz")
        if list(saved["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: ids differ")
        pl = task.prediction_length
        full = cc.predict_systems(model, task.contexts, pl, thetas, check=True)
        sq = saved["quantiles"]
        dev_b = float(np.abs(full["B"][1] - sq).max() / (1 + np.abs(sq).max()))
        if dev_b > 1e-4:
            raise AssertionError(f"{name}: B does not reproduce the saved forecasts ({dev_b:.1e})")
        n = len(task.contexts)
        lags = tuple(int(p) for p in calendar_lags(task.freq))
        c16 = {s: full[s][1].astype(np.float64).copy() for s in SYSTEMS}
        lag = {s: np.zeros(n, np.int64) for s in SYSTEMS}
        prefix_rows = 0
        if lags:
            for s0 in range(0, n, a.rows):
                sl = slice(s0, s0 + a.rows)
                x, pad = left_pad(task.contexts[sl])
                cache, by_width, counter = {}, {}, [0]

                def fn_for(sysname):
                    def fn(zp, h):
                        k = (zp.shape[1], len(zp), h)
                        if k not in cache:
                            w = zp.shape[1]
                            if w not in by_width:  # first batch row whose first w columns match
                                d = {}
                                for i in range(len(x)):
                                    d.setdefault(x[i, :w].tobytes(), i)
                                by_width[w] = d
                            ctxs = []
                            for row in zp:
                                i = by_width[w][np.ascontiguousarray(row).tobytes()]
                                ctxs.append(row[min(pad[i], w - 1):].astype(np.float32))
                            res = cc.predict_systems(model, ctxs, h, thetas)
                            cache[k] = {s: res[s][0].astype(np.float64) for s in SYSTEMS}
                            counter[0] += len(ctxs)
                        return cache[k][sysname]
                    return fn

                for s in SYSTEMS:
                    q = full[s][1][sl].astype(np.float64)
                    res, audit = probe(x, q, lags, predict_median=fn_for(s))
                    c16[s][sl] = res["seasonal"]
                    lag[s][sl] = audit["lag"]
                prefix_rows += counter[0]
        rows = {}
        for s in SYSTEMS:
            for v, f in ((s, full[s][1]), (s + "+C16", c16[s])):
                sc = score(task, f[..., 4], f)
                rows[v] = {"MASE": sc["MASE"], "WQL": sc["WQL"], "parts": lead_parts(task, f[..., 4])}
                if abs(sum(rows[v]["parts"]) / sc["MASE"] - 1) > 1e-9:
                    raise AssertionError(f"{name}: lead parts do not sum to MASE")
        info = {"config": name, "n": n, "H": pl, "lags": " ".join(map(str, lags)), "systems": rows,
                "B_vs_saved_rel": dev_b,
                "BC16_vs_probe_rel": abs(rows["B+C16"]["MASE"] / float(probe_ref[name]["MASE"]) - 1),
                "active": {s: float((lag[s] > 0).mean()) for s in SYSTEMS},
                "lag_changed_vs_B": {s: float((lag[s] != lag["B"]).mean()) for s in ("A", "M")},
                "prefix_rows": prefix_rows, "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        (out / f"{key}.json").write_text(json.dumps(info))
        print(f"{name:<40} B {rows['B']['MASE']:.5f} A {rows['A']['MASE']:.5f} M {rows['M']['MASE']:.5f} | "
              f"B+C16 {rows['B+C16']['MASE']:.5f} M+C16 {rows['M+C16']['MASE']:.5f} | "
              f"{info['wall_s']:.0f}s rss {info['peak_rss_mib']:.0f} MiB", flush=True)
    if cc.state_hash(model) != h0:
        raise AssertionError("B parameters changed")
    print(json.dumps({"run": run, "wall_s": time.perf_counter() - t_all, "cpu_s": time.process_time() - c_all,
                      "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}), flush=True)


if __name__ == "__main__":
    main()
