"""Cycle 16, step 1: audit of the 96 GIFT dev configs behind dev_per_config_B_vs_T.csv.

CPU only, no model call. Reads the four source CSVs written by eval_gift.py --split dev
(full precision), the merged CSV, and the GIFT arrow files (for windows and dates).

Outputs (reports/research/16_diagnostic/):
  audit_aggregates.json     aggregates per run, counts above Seasonal Naive
  audit_contrib.csv         signed contribution of each config to log(T/B)
  audit_leave_one_out.csv   B/T ratio without each dataset in turn
  audit_windows.csv         dev windows per config: ids, cuts, dates, overlap with test regions
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.benchmarks.gift_eval import all_configs, load_task, parse_freq  # noqa: E402

RES = ROOT / "reports" / "research"
OUT = RES / "16_diagnostic"
SOURCES = {
    "B0": RES / "11_calendar25/gift/c11_B_s0_dev.csv",
    "B1": RES / "11_calendar25/gift/c11_B_s1_dev.csv",
    "T0": RES / "10_cycle_ctx2/gift/c10_T_s0_dev.csv",
    "T1": RES / "10_cycle_ctx2/gift/c10_T_s1_dev.csv",
}
MERGED = RES / "11_calendar25/dev_per_config_B_vs_T.csv"
PUBLISHED = {"B0": 0.7564, "B1": 0.7567, "T0": 0.7639, "T1": 0.7620}


def read_sources() -> dict[str, dict[str, dict]]:
    out = {}
    for run, path in SOURCES.items():
        with open(path, encoding="utf-8") as f:
            out[run] = {r["dataset"]: r for r in csv.DictReader(f)}
    return out


def check_merged(src: dict) -> list[str]:
    """The merged CSV must equal the sources row by row (full key dataset/freq/term)."""
    notes = []
    with open(MERGED, encoding="utf-8") as f:
        merged = {r["config"]: r for r in csv.DictReader(f)}
    keys = set(src["B0"])
    assert set(merged) == keys, "merged CSV and sources hold different configs"
    for run in SOURCES:
        assert set(src[run]) == keys, f"{run}: config set differs"
    worst = 0.0
    for k in keys:
        for run in SOURCES:
            a = float(merged[k][f"MASE_{run}"])
            b = float(src[run][k]["MASE"])
            worst = max(worst, abs(a - b) / b)
        for col in ("n_instances", "prediction_length", "snaive_MASE", "snaive_WQL"):
            vals = {src[run][k][col] for run in SOURCES}
            assert len(vals) == 1, (k, col, vals)
    notes.append(f"merged CSV equals the 4 sources (max relative MASE difference {worst:.1e}); "
                 "n_instances, prediction_length, snaive_MASE and snaive_WQL identical across runs")
    return notes


def aggregates(src: dict) -> dict:
    keys = sorted(src["B0"])
    rel = {run: np.array([float(src[run][k]["MASE"]) / float(src[run][k]["snaive_MASE"]) for k in keys])
           for run in SOURCES}
    relw = {run: np.array([float(src[run][k]["WQL"]) / float(src[run][k]["snaive_WQL"]) for k in keys])
            for run in SOURCES}
    agg = {run: float(np.exp(np.log(v).mean())) for run, v in rel.items()}
    aggw = {run: float(np.exp(np.log(v).mean())) for run, v in relw.items()}
    b_mean = np.sqrt(rel["B0"] * rel["B1"])
    t_mean = np.sqrt(rel["T0"] * rel["T1"])
    above = {}
    for name, sel in {
        "B0": rel["B0"] > 1, "B1": rel["B1"] > 1,
        "B_any_seed": (rel["B0"] > 1) | (rel["B1"] > 1),
        "B_both_seeds": (rel["B0"] > 1) & (rel["B1"] > 1),
        "B_geomean_seeds": b_mean > 1,
        "T0": rel["T0"] > 1, "T1": rel["T1"] > 1,
        "T_any_seed": (rel["T0"] > 1) | (rel["T1"] > 1),
        "T_both_seeds": (rel["T0"] > 1) & (rel["T1"] > 1),
        "T_geomean_seeds": t_mean > 1,
    }.items():
        above[name] = {"count": int(sel.sum()), "configs": [k for k, s in zip(keys, sel) if s]}
    return {
        "configs": len(keys),
        "rel_MASE": agg, "rel_WQL": aggw,
        "published_rel_MASE": PUBLISHED,
        "abs_diff_vs_published": {r: abs(agg[r] - PUBLISHED[r]) for r in agg},
        "rel_MASE_seed_geomean": {"B": float(np.exp(np.log(b_mean).mean())),
                                  "T": float(np.exp(np.log(t_mean).mean()))},
        "above_seasonal_naive": above,
        "per_config": {"keys": keys, **{f"rel_{r}": v.tolist() for r, v in rel.items()}},
    }


def contributions(src: dict) -> tuple[list[dict], list[dict], dict]:
    keys = sorted(src["B0"])
    N = len(keys)
    rows = []
    for k in keys:
        ds, freq, term = k.rsplit("/", 2)
        lt = [math.log(float(src[f"T{s}"][k]["MASE"]) / float(src[f"B{s}"][k]["MASE"])) for s in (0, 1)]
        rows.append({"config": k, "dataset": ds, "freq": freq, "term": term,
                     "log_T_over_B_s0": lt[0], "log_T_over_B_s1": lt[1],
                     "contribution": (lt[0] + lt[1]) / 2 / N})
    total = sum(r["contribution"] for r in rows)
    ten = [r for r in rows if r["freq"] == "10S"]
    rest = [r for r in rows if r["freq"] != "10S"]
    summary = {
        "N": N,
        "log_T_over_B_total": total,
        "T_over_B_aggregate": math.exp(total),
        "B_over_T_aggregate": math.exp(-total),
        "10S_configs": len(ten),
        "10S_contribution": sum(r["contribution"] for r in ten),
        "10S_share_of_total": sum(r["contribution"] for r in ten) / total,
        "B_over_T_on_other_90": math.exp(-sum(r["contribution"] for r in rest) * N / len(rest)),
        "B_over_T_on_10S": math.exp(-sum(r["contribution"] for r in ten) * N / len(ten)),
        "positive_contributions": sum(r["contribution"] > 0 for r in rows),
        "negative_contributions": sum(r["contribution"] < 0 for r in rows),
    }
    loo = []
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for ds, rs in sorted(by_ds.items()):
        kept = [r for r in rows if r["dataset"] != ds]
        m = sum(r["contribution"] for r in kept) * N / len(kept)
        loo.append({"dataset_left_out": ds, "configs_left_out": len(rs),
                    "dataset_contribution": sum(r["contribution"] for r in rs),
                    "share_of_total": sum(r["contribution"] for r in rs) / total,
                    "B_over_T_without": math.exp(-m), "configs_kept": len(kept)})
    return rows, loo, summary


# ---------------------------------------------------------------------------- windows
def period_freq(freq: str) -> str:
    """Old pandas aliases in the GIFT files -> pandas 3 period aliases (A-DEC -> Y-DEC, ...)."""
    head, _, anchor = freq.partition("-")
    head = {"A": "Y", "AS": "Y", "YE": "Y", "ME": "M", "MS": "M", "QE": "Q", "QS": "Q"}.get(head, head)
    return f"{head}-{anchor}" if anchor else head


def offset(freq: str):
    n, base = parse_freq(freq)
    fixed = {"S": pd.Timedelta(seconds=n), "T": pd.Timedelta(minutes=n), "H": pd.Timedelta(hours=n),
             "D": pd.Timedelta(days=n)}.get(base)
    return fixed if fixed is not None else period_freq(freq)


def stamp(start, freq: str, idx: int) -> pd.Timestamp:
    """Timestamp of position idx. Fixed steps use exact arithmetic; calendar frequencies use pandas."""
    off = offset(freq)
    s = pd.Timestamp(start)
    if isinstance(off, pd.Timedelta):
        return s + off * idx
    p = pd.Period(s, freq=off)
    return (p + idx).to_timestamp(how="start")


def period_end(start, freq: str, idx: int) -> pd.Timestamp:
    """End (exclusive) of the period that position idx covers."""
    off = offset(freq)
    s = pd.Timestamp(start)
    if isinstance(off, pd.Timedelta):
        return s + off * (idx + 1)
    p = pd.Period(s, freq=off)
    return (p + idx + 1).to_timestamp(how="start")


def raw_series(root: Path, cfg) -> tuple[str, list[tuple[str, object, int]]]:
    """(freq, [(series id, start, length)]) in the same order and naming as load_task."""
    import pyarrow as pa
    import pyarrow.compute as pc

    files = sorted((root / cfg.name).glob("data-*.arrow"))
    t = pa.concat_tables(pa.ipc.open_stream(f).read_all() for f in files)
    freq = t.column("freq")[0].as_py()
    ids = t.column("item_id").to_pylist()
    starts = t.column("start").to_pylist()
    tgt = t.column("target").combine_chunks()
    lens = pc.list_value_length(tgt).to_numpy(zero_copy_only=False)
    child = tgt.flatten()
    nested = pa.types.is_list(child.type) or pa.types.is_large_list(child.type)
    out = []
    if nested:
        inner = pc.list_value_length(child).to_numpy(zero_copy_only=False)
        pos = 0
        for item, st, nv in zip(ids, starts, lens):
            for d in range(int(nv)):
                out.append((f"{item}_dim{d}", st, int(inner[pos + d])))
            pos += int(nv)
    else:
        out = [(item, st, int(n)) for item, st, n in zip(ids, starts, lens)]
    return freq, out


def windows_audit(root: Path, csv_n: dict[str, int], split: str = "dev") -> list[dict]:
    """For every series and config: the test region [start, end) in time, then for each dev config
    whether its dev labels reach into the test region of any config (same or other term / frequency)
    of the same dataset family and the same series id."""
    configs = all_configs()
    family = lambda cfg: cfg.name.split("/")[0]  # noqa: E731  e.g. ett1, electricity, LOOP_SEATTLE
    test_start: dict[tuple[str, str], list[tuple[pd.Timestamp, str]]] = defaultdict(list)
    meta = {}
    for cfg in configs:
        task_t = load_task(root, cfg, "test")
        freq, series = raw_series(root, cfg)
        pl, w = task_t.prediction_length, task_t.windows
        for sid, st, n in series:
            test_start[(family(cfg), sid)].append((stamp(st, freq, n - pl * w), cfg.config_name))
        meta[cfg.config_name] = (cfg, freq, series, pl, w)

    rows = []
    for cfg in configs:
        name = cfg.config_name
        task = load_task(root, cfg, split)
        if not task.contexts:
            rows.append({"config": name, "dev_instances": 0, "note": "no dev window"})
            continue
        _, freq, series, pl, w_test = meta[name]
        lookup = {sid: (st, n) for sid, st, n in series}
        n_inst = len(task.item_ids)
        h = hashlib.sha256("\n".join(task.item_ids).encode()).hexdigest()[:16]
        last_end, first_cut = None, None
        pts_total = pts_same_term = pts_other_freq = 0
        inst_same_term = inst_other_freq = 0
        series_ok = 0
        own_ok = True
        def inside(st, cut: int, limit) -> int:
            """Number of label positions cut..cut+pl-1 whose period ends after `limit` (monotone)."""
            if limit is None or period_end(st, freq, cut + pl - 1) <= limit:
                return 0
            lo, hi = 0, pl - 1  # first j with period_end > limit
            while lo < hi:
                mid = (lo + hi) // 2
                if period_end(st, freq, cut + mid) > limit:
                    hi = mid
                else:
                    lo = mid + 1
            return pl - lo

        limits = {}
        for sid in {i.rsplit("@", 1)[0] for i in task.item_ids}:
            same = [ts for ts, other in test_start[(family(cfg), sid)]
                    if other != name and other.rsplit("/", 2)[1] == cfg.freq_label]
            other = [ts for ts, o in test_start[(family(cfg), sid)] if o.rsplit("/", 2)[1] != cfg.freq_label]
            limits[sid] = (min(same) if same else None, min(other) if other else None)
        for iid in task.item_ids:
            sid, cut = iid.rsplit("@", 1)
            cut = int(cut)
            st, n = lookup[sid]
            own_ok &= cut + pl <= n - pl * w_test
            first = stamp(st, freq, cut)
            end = period_end(st, freq, cut + pl - 1)
            first_cut = min(first_cut, first) if first_cut is not None else first
            last_end = max(last_end, end) if last_end is not None else end
            s_min, o_min = limits[sid]
            in_same = inside(st, cut, s_min)
            in_other = inside(st, cut, o_min)
            pts_total += pl
            pts_same_term += in_same
            pts_other_freq += in_other
            inst_same_term += in_same > 0
            inst_other_freq += in_other > 0
        rows.append({
            "config": name, "freq": freq, "prediction_length": pl, "test_windows": w_test,
            "dev_windows": task.windows, "dev_instances": n_inst, "csv_n_instances": csv_n.get(name),
            "instances_match_csv": csv_n.get(name) == n_inst, "ids_sha256_16": h,
            "dev_labels_first": str(first_cut), "dev_labels_last_end": str(last_end),
            "dev_before_own_test_region": bool(own_ok),
            "inst_in_test_of_other_term_same_freq": inst_same_term,
            "inst_in_own_test_region": sum(int(i.rsplit("@", 1)[1]) + pl > lookup[i.rsplit("@", 1)[0]][1] - pl * w_test
                                           for i in task.item_ids),
            "label_share_in_test_of_other_term_same_freq": pts_same_term / pts_total,
            "inst_in_test_of_other_freq": inst_other_freq,
            "label_share_in_test_of_other_freq": pts_other_freq / pts_total,
        })
        print(f"{name:<40} n={n_inst:<7} own_ok={own_ok} same_term={pts_same_term / pts_total:.3f} "
              f"other_freq={pts_other_freq / pts_total:.3f}", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = read_sources()
    notes = check_merged(src)
    agg = aggregates(src)
    rows, loo, summary = contributions(src)
    agg["notes"] = notes
    agg["contribution_summary"] = summary
    (OUT / "audit_aggregates.json").write_text(json.dumps(agg, indent=1))
    write_csv(OUT / "audit_contrib.csv", rows)
    write_csv(OUT / "audit_leave_one_out.csv", loo)
    print(json.dumps({k: agg[k] for k in ("rel_MASE", "rel_WQL", "rel_MASE_seed_geomean")}, indent=1))
    print({k: v["count"] for k, v in agg["above_seasonal_naive"].items()})
    print(json.dumps(summary, indent=1))
    csv_n = {k: int(r["n_instances"]) for k, r in src["B0"].items()}
    if "--windows" in sys.argv:
        write_csv(OUT / "audit_windows.csv", windows_audit(ROOT / "data" / "gift_eval", csv_n))
    if "--windows-clean" in sys.argv:
        write_csv(OUT / "audit_windows_clean.csv", windows_audit(ROOT / "data" / "gift_eval", csv_n, "dev_clean"))


if __name__ == "__main__":
    main()
