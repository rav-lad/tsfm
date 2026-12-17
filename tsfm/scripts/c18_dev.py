"""Cycle 18, step 1: freeze the C18 forecast inputs on clean dev (local CPU; no label is read).

Per config, streamed in batches of <= --rows series (same batching as c16_probe.py / c17_dev.py):
x = last <= 4096 context points (NaN left padding), q = B's saved quantiles (runs/c16/preds/<run>).
The local selector probe_tsfm_b.probe runs unchanged with c16_probe.make_fn; its callback is only
recorded (c17_dev.recording) to keep the two historical B medians it already computes. For each
accepted row (selected period p), per past block k (oldest first, end_k = c-2H, c-H):
  b_past = recorded B median on x[:end_k], s_past = _template(x[:end_k], H, p), y_past = x[end_k:end_k+H].
alpha = cycle18.past_weights(...); s_now = _template(x, H, p) (NaN for rejected rows).
Checks per batch: forecast(q, s_now, 0.25*active) == probe seasonal output; rejected rows of
forecast(q, s_now, alpha) == q exactly. Saved to runs/c18/dev/<run>/<config>.npz: ids, template, alpha,
active, lag. One config (--invariance) is rebuilt with every label replaced: alpha and template must match.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))
import cycle18 as c18  # noqa: E402
from c16_probe import left_pad, make_fn  # noqa: E402
from c17_dev import recording  # noqa: E402
from probe_tsfm_b import _template, calendar_lags, probe  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task  # noqa: E402

OUT = ROOT / "runs" / "c18" / "dev"


def past_blocks(x, h, lag, eligible, log):
    """[n,2,H] b_past, s_past, y_past for the selected period (placeholders on rejected rows)."""
    n, c = x.shape
    b = np.zeros((n, 2, h))
    s = np.full((n, 2, h), np.nan)
    y = np.full((n, 2, h), np.nan)
    if not (lag > 0).any():
        return b, s, y
    ids = np.flatnonzero(eligible)
    ends = (c - 2 * h, c - h)
    if len(log) != 2 or [w for w, _ in log] != list(ends) or any(m.shape != (len(ids), h) for _, m in log):
        raise AssertionError(f"unexpected selector calls {[(w, m.shape) for w, m in log]}")
    pos = np.full(n, -1)
    pos[ids] = np.arange(len(ids))
    for p in np.unique(lag[lag > 0]):
        rows = np.flatnonzero(lag == p)
        if (pos[rows] < 0).any():
            raise AssertionError("selected row not eligible")
        for k, (end, (_, med)) in enumerate(zip(ends, log)):
            b[rows, k] = med[pos[rows]]
            s[rows, k] = _template(x[rows, :end], h, int(p))
            y[rows, k] = x[rows, end:end + h]
    return b, s, y


def build(task, q_all, fn, batch, rows):
    n, h = q_all.shape[:2]
    lags = tuple(int(p) for p in calendar_lags(task.freq))
    S = np.full((n, h), np.nan)
    alpha = np.zeros(n)
    lag_all = np.zeros(n, np.int64)
    worst = 0.0
    if not lags:
        return S, alpha, lag_all, worst
    for s0 in range(0, n, rows):
        sl = slice(s0, s0 + rows)
        x, pad = left_pad(task.contexts[sl])
        batch["x"], batch["pad"] = x, pad
        q = q_all[sl]
        rec, log = recording(fn)
        res, audit = probe(x, q, lags, predict_median=rec)
        lag, el = audit["lag"], audit["eligible"]
        active = lag > 0
        sn = np.full(q.shape[:2], np.nan)
        for p in np.unique(lag[active]):
            ids = np.flatnonzero(lag == p)
            sn[ids] = _template(x[ids], h, int(p))
        bp, sp, yp = past_blocks(x, h, lag, el, log)
        a = c18.past_weights(bp, sp, yp, active)
        q16 = c18.forecast(q, sn, 0.25 * active)
        dev = float(np.abs(q16 - res["seasonal"]).max())
        worst = max(worst, dev / (1 + np.abs(q).max()))
        if dev > 1e-9 * (1 + np.abs(q).max()):
            raise AssertionError(f"forecast(0.25) != probe seasonal ({dev:.2e})")
        q18 = c18.forecast(q, sn, a)
        if not np.array_equal(q18[~active], q[~active]):
            raise AssertionError("rejected row changed")
        S[sl], alpha[sl], lag_all[sl] = sn, a, lag
    return S, alpha, lag_all, worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--invariance", default="m4_hourly/H/short")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run = a.run
    probe_ref = {(r["config"], r["variant"]): r for r in
                 csv.DictReader(open(ROOT / "reports/research/16_diagnostic/probe" / f"probe_{run}.csv"))}
    fn, calls, batch = make_fn(run, a.device)
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)
    t_all, c_all = time.perf_counter(), time.process_time()
    for cfg in all_configs():
        name = cfg.config_name
        if (name, "B") not in probe_ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        key = name.replace("/", "__")
        if (out / f"{key}.npz").exists():
            print(f"{name:<40} cached", flush=True)
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        task = load_task(a.root, cfg, "dev_clean")
        z = np.load(ROOT / "runs" / "c16" / "preds" / run / f"{key}.npz")
        if list(z["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: saved ids differ from the task")
        q_all = z["quantiles"].astype(np.float64)
        S, alpha, lag, worst = build(task, q_all, fn, batch, a.rows)
        info = {"config": name, "n": len(q_all), "H": q_all.shape[1], "share_active": float((lag > 0).mean()),
                "max_rel_q16_vs_probe": worst, "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0}
        if name == a.invariance:
            noisy = replace(task, labels=np.random.default_rng(18).normal(size=task.labels.shape) * 1e6)
            S2, alpha2, lag2, _ = build(noisy, q_all, fn, batch, a.rows)
            ok = (np.array_equal(alpha, alpha2) and np.array_equal(lag, lag2)
                  and np.array_equal(np.isnan(S), np.isnan(S2)) and np.array_equal(S[~np.isnan(S)], S2[~np.isnan(S2)]))
            if not ok:
                raise AssertionError(f"{name}: forecast inputs depend on the current labels")
            info["invariance_labels_replaced"] = True
        np.savez_compressed(out / f"{key}.npz", ids=np.array(task.item_ids), template=S, alpha=alpha,
                            active=lag > 0, lag=lag)
        (out / f"{key}.json").write_text(json.dumps(info))
        print(f"{name:<40} active {info['share_active']:.3f} q16 {worst:.1e} {info['wall_s']:.0f}s "
              f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB", flush=True)
    summary = {"run": run, "wall_s": time.perf_counter() - t_all, "cpu_s": time.process_time() - c_all,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "fn_calls": calls}
    (out / "SUMMARY.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
