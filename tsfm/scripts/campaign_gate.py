"""Decision gates of docs/campagne-timestral-5m.md, applied to a paired.json of scripts/compare_paired.py.

    python scripts/campaign_gate.py reports/research/x/paired.json --arm mo10 --gate pilot --seeds 0
    python scripts/campaign_gate.py reports/research/x/paired.json --arm mo10 --gate finalist --seeds 0 1

R = geometric mean over suites of median MASE candidate / control (same seed), T = the same over
the --targeted suites of compare_paired.py.
- pilot (second seed): R <= 0.99, or T <= 0.97 with R <= 1.00 (a targeted gain, aggregate stable);
- finalist (GIFT-Eval): R < 1.00 on every seed and mean R <= 0.99.
--guard suites must not regress (ratio <= 1.02 on every seed) for either gate to pass.
--targeted-finalist adds a second finalist route: T <= 0.97 and R <= 1.00 on every seed (a targeted gain
that holdout_v2 cannot show, with an aggregate that does not degrade).
--t-paired takes T from another paired.json instead (its all-suite median MASE ratio), e.g. a
targeted suite kept out of R.
Prints the verdict as JSON (with the regression flags: suites whose ratio exceeds 1.02) and exits
0 when the gate passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paired")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--gate", choices=["pilot", "finalist"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--guard", nargs="*", default=[],
                    help="suites whose ratio must stay <= 1.02 on every seed for the gate to pass")
    ap.add_argument("--t-paired", help="paired.json whose all-suite median MASE ratio is T")
    ap.add_argument("--targeted-finalist", action="store_true",
                    help="finalist also passes with T <= 0.97 and R <= 1.00 on every seed")
    args = ap.parse_args()

    comps = json.load(open(args.paired, encoding="utf-8"))["comparisons"]
    t_comps = json.load(open(args.t_paired, encoding="utf-8"))["comparisons"] if args.t_paired else None
    rows = {}
    for s in args.seeds:
        c = comps[f"{args.arm}_s{s}"]
        t = (t_comps[f"{args.arm}_s{s}"]["median_mase"] if t_comps
             else c.get("targeted_median_mase", {}))
        rows[s] = {"R": c["median_mase"]["geomean_ratio"], "R_ci95": c["median_mase"]["ci95"],
                   "T": t.get("geomean_ratio"),
                   "regressions": {k: v for k, v in c["median_mase"]["per_suite"].items() if v > 1.02}}
    if args.gate == "pilot":
        r = rows[args.seeds[0]]
        passed = r["R"] <= 0.99 or (r["T"] is not None and r["T"] <= 0.97 and r["R"] <= 1.00)
    else:
        rs = [r["R"] for r in rows.values()]
        passed = all(x < 1.00 for x in rs) and sum(rs) / len(rs) <= 0.99
        if args.targeted_finalist and not passed:
            passed = all(r["T"] is not None and r["T"] <= 0.97 and r["R"] <= 1.00 for r in rows.values())
    guarded = [s for s in args.guard if any(s in r["regressions"] for r in rows.values())]
    passed = passed and not guarded
    print(json.dumps({"arm": args.arm, "gate": args.gate, "passed": passed, "guard_failed": guarded,
                      "seeds": rows}, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
