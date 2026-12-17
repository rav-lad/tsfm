"""Cycle 19 aggregation of runs/c19/dev/<run>/*.json -> reports/research/19_median_readout/dev_<run>.{csv,json}.

rel. MASE / WQL = geometric mean over configs of metric / Seasonal-Naive metric (c16 reference CSV).
Decision rules of PLAN.md. log_attribution (cycle19) on raw per-config lead parts: M vs B, M vs A (raw)
and M+C16 vs B+C16; each row sums to the config's MASE, total = log(GM candidate / GM baseline).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
import cycle19 as c19  # noqa: E402

REP = ROOT / "reports" / "research" / "19_median_readout"
SYS = ("B", "A", "M", "B+C16", "A+C16", "M+C16")
LEADS = ("1-16", "17-96", "97-384", "385+")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    a = ap.parse_args()
    ref = {r["dataset"]: r for r in csv.DictReader(open(ROOT / "reports/research/16_diagnostic/gift"
                                                        / f"c16_{a.run}_devclean.csv"))}
    items = [json.loads(p.read_text()) for p in sorted((ROOT / "runs" / "c19" / "dev" / a.run).glob("*.json"))]
    items.sort(key=lambda d: list(ref).index(d["config"]))
    if len(items) != 96 or sum(d["n"] for d in items) != 247343:
        raise SystemExit(f"incomplete: {len(items)} configs, {sum(d['n'] for d in items)} instances")
    rows = []
    for d in items:
        r = {"config": d["config"], "freq": d["config"].rsplit("/", 2)[1], "n": d["n"], "H": d["H"],
             "snaive_MASE": float(ref[d["config"]]["snaive_MASE"]), "snaive_WQL": float(ref[d["config"]]["snaive_WQL"])}
        for s in SYS:
            r[f"MASE_{s}"] = d["systems"][s]["MASE"]
            r[f"WQL_{s}"] = d["systems"][s]["WQL"]
        for s in ("B", "A", "M"):
            r[f"active_{s}"] = d["active"][s]
        r["lag_changed_A"], r["lag_changed_M"] = d["lag_changed_vs_B"]["A"], d["lag_changed_vs_B"]["M"]
        rows.append(r)

    def rel(s, metric="MASE", sel=lambda r: True):
        rs = [r for r in rows if sel(r)]
        return math.exp(np.mean([math.log(r[f"{metric}_{s}"] / r[f"snaive_{metric}"]) for r in rs]))

    not10 = lambda r: r["freq"] != "10S"  # noqa: E731
    out = {"run": a.run, "configs": len(rows), "instances": sum(r["n"] for r in rows),
           "systems": {s: {"rel_MASE": rel(s), "rel_MASE_wo10S": rel(s, sel=not10), "rel_WQL": rel(s, "WQL")}
                       for s in SYS}}
    S = out["systems"]

    def wl(c, b):
        g = [math.log(r[f"MASE_{b}"] / r[f"MASE_{c}"]) for r in rows]
        return {"better": sum(x > 0 for x in g), "worse": sum(x < 0 for x in g), "equal": sum(x == 0 for x in g)}

    out["wins_losses"] = {f"{c} vs {b}": wl(c, b) for c, b in
                          (("M", "B"), ("M", "A"), ("A", "B"), ("M+C16", "B+C16"), ("M+C16", "A+C16"), ("A+C16", "B+C16"))}
    parts = {s: np.array([d["systems"][s]["parts"] for d in items]) for s in SYS}
    att = {}
    for c, b in (("M", "B"), ("M", "A"), ("A", "B"), ("M+C16", "B+C16")):
        m = c19.log_attribution(parts[b], parts[c])
        tot = math.log(rel(c) / rel(b))
        if abs(m.sum() - tot) > 1e-9:
            raise AssertionError(f"log_attribution {c} vs {b}: {m.sum()} != {tot}")
        att[f"{c} vs {b}"] = {"total_log": float(m.sum()), "by_lead": dict(zip(LEADS, m.sum(0).tolist())),
                              "by_lead_without_10S": dict(zip(LEADS, m[[not10(r) for r in rows]].sum(0).tolist()))}
    out["log_attribution"] = att
    w = np.array([r["n"] for r in rows], float)
    out["selection"] = {
        "active_share_mean_over_instances": {s: float((np.array([r[f"active_{s}"] for r in rows]) * w).sum() / w.sum())
                                             for s in ("B", "A", "M")},
        "lag_changed_vs_B_share": {s: float((np.array([r[f"lag_changed_{s}"] for r in rows]) * w).sum() / w.sum())
                                   for s in ("A", "M")}}
    hyp = S["M"]["rel_MASE"] < S["B"]["rel_MASE"] and S["M"]["rel_MASE"] < S["A"]["rel_MASE"]
    gate = {"mase": S["M+C16"]["rel_MASE"] <= S["B+C16"]["rel_MASE"] - 0.003,
            "wql": S["M+C16"]["rel_WQL"] <= S["B+C16"]["rel_WQL"],
            "gain_wo10S": S["M+C16"]["rel_MASE_wo10S"] < S["B+C16"]["rel_MASE_wo10S"]}
    out["decision"] = {"hypothesis_M_beats_B_and_A_raw": hyp, "threshold": S["B+C16"]["rel_MASE"] - 0.003,
                       "gate": gate, "candidate_pass": hyp and all(gate.values())}
    out["costs"] = {"cpu_s_sum": sum(d["cpu_s"] for d in items), "wall_s_sum": sum(d["wall_s"] for d in items),
                    "peak_rss_mib_max": max(d["peak_rss_mib"] for d in items),
                    "prefix_rows": sum(d["prefix_rows"] for d in items),
                    "max_B_vs_saved_rel": max(d["B_vs_saved_rel"] for d in items),
                    "max_BC16_vs_probe_rel": max(d["BC16_vs_probe_rel"] for d in items)}
    with open(REP / f"dev_{a.run}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (REP / f"dev_{a.run}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
