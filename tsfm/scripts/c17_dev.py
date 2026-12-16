"""Cycle 17, step 1a: rebuild the cycle-16 seasonal correction (C16) on clean dev, on CPU, and export
the per-window inputs of cycle17.py (no labels are read here except for scoring the checks).

For one seed run (B0 / B1), per clean-dev config and in batches of <= --rows series (same batching as
c16_probe.py): x = last <= 4096 context points (NaN left padding), q = B's saved quantiles. The LOCAL
corrected selector (probe_tsfm_b.probe with c16_probe.make_fn) runs unchanged; the callback is wrapped
only to record the two historical medians it already computes, so no extra B forward pass is made.

Exported per config to runs/c17/dev/<run>/<config>.npz:
  ids         instance ids item@cut (checked == task ids == saved preds ids)
  template    S [n, H] float64: _template(x, H, lag) of the local code, NaN where the correction is
              inactive (lag 0) or where a phase is unavailable
  lag [n], eligible [n], span [n] = context points available (width - left padding)
  gains [n, 2] on the selected period, oldest window first: (SAE_B - SAE_C16) / (SAE_B + SAE_C16);
              0 for rejected rows
Checks: ids; predict(q, S, None) of cycle17.py == probe's seasonal output; recomputed historical C16
errors < B errors for every selected row (the selector's own condition); C16 scored == probe CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))
import cycle17  # noqa: E402
from c16_probe import left_pad, make_fn  # noqa: E402
from probe_tsfm_b import _template, calendar_lags, probe  # noqa: E402
from tsfm.benchmarks.gift_eval import all_configs, load_task, score  # noqa: E402

OUT = ROOT / "runs" / "c17" / "dev"
REP = ROOT / "reports" / "research" / "17_seasonal_weight"


def recording(fn):
    """Same callback; keeps (width of the prefix, medians) of every call, in call order."""
    log: list[tuple[int, np.ndarray]] = []

    def rec(z, h):
        out = fn(z, h)
        log.append((z.shape[1], np.asarray(out, np.float64).copy()))
        return out

    return rec, log


def historical_gains(x, h, lag, eligible, log):
    """Recompute, for the selected period of each row, the SAE of B and of C16 on the two earlier
    holdouts (oldest first) from the medians the selector already used. Returns gains [n, 2]."""
    n, c = x.shape
    g = np.zeros((n, 2))
    if not (lag > 0).any():
        return g
    ids = np.flatnonzero(eligible)
    ends = (c - 2 * h, c - h)
    if len(log) != 2 or [w for w, _ in log] != list(ends) or any(b.shape != (len(ids), h) for _, b in log):
        raise AssertionError(f"unexpected selector calls {[(w, b.shape) for w, b in log]}")
    pos = {int(i): k for k, i in enumerate(ids)}
    for p in np.unique(lag[lag > 0]):
        rows = np.flatnonzero(lag == p)
        k = np.array([pos[int(i)] for i in rows])
        for j, (end, (_, base_all)) in enumerate(zip(ends, log)):
            base = base_all[k]
            earlier = x[rows, :end]
            actual = x[rows, end:end + h]
            valid = np.isfinite(actual)
            t = _template(earlier, h, int(p))
            use = np.isfinite(t)
            amended = np.where(use, base + 0.25 * (t - base), base)
            eb = np.where(valid, np.abs(actual - base), 0).sum(axis=1)
            ec = np.where(valid, np.abs(actual - amended), 0).sum(axis=1)
            if not (ec < eb).all():
                raise AssertionError("recomputed C16 error not below B on a selected row")
            g[rows, j] = (eb - ec) / (eb + ec)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "gift_eval"))
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run = a.run
    probe_ref = {(r["config"], r["variant"]): r for r in
                 csv.DictReader(open(ROOT / "reports/research/16_diagnostic/probe" / f"probe_{run}.csv"))}
    fn, calls, batch = make_fn(run, a.device)
    out_dir = OUT / run
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t_all, c_all = [], time.perf_counter(), time.process_time()
    for cfg in all_configs():
        name = cfg.config_name
        if (name, "B") not in probe_ref or (a.datasets and not any(d in name for d in a.datasets)):
            continue
        dest = out_dir / (name.replace("/", "__") + ".npz")
        if dest.exists():
            print(f"{name:<40} cached", flush=True)
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        task = load_task(a.root, cfg, "dev_clean")
        z = np.load(ROOT / "runs" / "c16" / "preds" / run / (name.replace("/", "__") + ".npz"))
        if list(z["ids"]) != task.item_ids:
            raise AssertionError(f"{name}: saved ids differ from the task")
        q_all = z["quantiles"].astype(np.float64)
        n, h = q_all.shape[:2]
        lags = tuple(int(p) for p in calendar_lags(task.freq))
        S = np.full((n, h), np.nan)
        lag_all = np.zeros(n, np.int64)
        elig = np.zeros(n, bool)
        span = np.zeros(n, np.int64)
        gains = np.zeros((n, 2))
        c16 = q_all.copy()
        for s in range(0, n, a.rows):
            sl = slice(s, s + a.rows)
            x, pad = left_pad(task.contexts[sl])
            batch["x"], batch["pad"] = x, pad
            q = q_all[sl]
            span[sl] = x.shape[1] - pad
            if not lags:
                continue
            rec, log = recording(fn)
            res, audit = probe(x, q, lags, predict_median=rec)
            lag, el = audit["lag"], audit["eligible"]
            lag_all[sl], elig[sl] = lag, el
            c16[sl] = res["seasonal"]
            tb = np.full(q.shape[:2], np.nan)
            for p in np.unique(lag[lag > 0]):
                ids = np.flatnonzero(lag == p)
                tb[ids] = _template(x[ids], h, int(p))
            S[sl] = tb
            gains[sl] = historical_gains(x, h, lag, el, log)
        # cycle17.predict without weights must give C16 exactly
        zf = cycle17.features(q_all, S, gains, lag_all, span)
        rep = cycle17.predict(q_all, S, zf)
        max_dev = float(np.abs(rep - c16).max())
        if not np.allclose(rep, c16, rtol=0, atol=1e-9 * (1 + np.abs(c16).max())):
            raise AssertionError(f"{name}: predict(q, S) != C16 ({max_dev:.2e})")
        sc = score(task, c16[..., 4], c16)
        ref = probe_ref[(name, "seasonal")]
        d_ref = abs(sc["MASE"] - float(ref["MASE"])) / float(ref["MASE"])
        np.savez_compressed(dest, ids=np.array(task.item_ids), template=S, lag=lag_all, eligible=elig,
                            span=span, gains=gains)
        r = {"config": name, "n": n, "H": h, "lags": " ".join(map(str, lags)), "MASE_C16": sc["MASE"],
             "WQL_C16": sc["WQL"], "MASE_C16_probe_csv": float(ref["MASE"]), "rel_dev_vs_probe": d_ref,
             "max_abs_predict_vs_probe": max_dev, "share_active": float((lag_all > 0).mean()),
             "share_missing_phase_active": float(np.isnan(S[lag_all > 0]).mean()) if (lag_all > 0).any() else 0.0,
             "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0}
        (out_dir / (name.replace("/", "__") + ".json")).write_text(json.dumps(r))
        rows.append(r)
        print(f"{name:<40} C16 {sc['MASE']:.6f} probe {float(ref['MASE']):.6f} rel {d_ref:.1e} "
              f"active {r['share_active']:.3f} {r['wall_s']:.0f}s", flush=True)
    print(json.dumps({"run": run, "configs_done": len(rows), "wall_s": time.perf_counter() - t_all,
                      "cpu_s": time.process_time() - c_all, "fn_calls": calls}), flush=True)


if __name__ == "__main__":
    main()
