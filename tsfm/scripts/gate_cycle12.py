"""Cycle 12 gates (reports/research/12_substitutions/PLAN.md §5), fixed before any cycle-12 result.
The reference to beat is B (cycle 11); cycle-10 / cycle-11 rules and the 0.003 margin are kept.

    python scripts/gate_cycle12.py pilot     # D0, E0 vs B0 (dev) -> prints "D", "E" or "none"
    python scripts/gate_cycle12.py confirm V # V1 vs B1 (dev)     -> prints "pass" or "stop"
    python scripts/gate_cycle12.py retain V  # V test seed mean vs B test seed mean -> "retained" / "rejected"

Pilot: a variant is promising if its seed-0 dev rel. MASE <= B0 - 0.003 and dev rel. WQL <= B0's.
Selection among promising variants: lowest seed-0 dev rel. MASE; if the two differ by less than
0.0005, lowest seed-0 dev rel. WQL; if that also differs by less than 0.0005, lowest paired dev
MASE ratio to B0 (geometric mean over the 96 dev configs). Only the selected variant runs seed 1.
Confirmation: V1 dev rel. MASE <= B1 - 0.003. Retention: test of both seeds of V, retained if its
test seed-mean rel. MASE is below B's (0.7671). Details go to stderr.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import gmean, load, ratios  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/research"
B_DIR, V_DIR = R / "11_calendar25/gift", R / "12_substitutions/gift"
MARGIN, TIE = 0.003, 0.0005


def path(arm: str, s: int, split: str) -> Path:
    d, pre = (B_DIR, "c11") if arm == "B" else (V_DIR, "c12")
    return d / f"{pre}_{arm}_s{s}{'_dev' if split == 'dev' else ''}.csv"


def rel(arm: str, s: int, split: str) -> tuple[float, float, dict[str, float]]:
    rows = load(path(arm, s, split))
    m = ratios(rows, split, "MASE")
    return gmean(m.values()), gmean(ratios(rows, split, "WQL").values()), m


def paired(a: dict[str, float], b: dict[str, float]) -> float:
    k = sorted(set(a) & set(b))
    return math.exp(sum(math.log(a[x] / b[x]) for x in k) / len(k))


def main() -> None:
    step = sys.argv[1]
    if step == "pilot":
        b = rel("B", 0, "dev")
        cand = []
        for v in "DE":
            if not path(v, 0, "dev").exists():
                print(f"pilot: {v}0 dev missing", file=sys.stderr)
                continue
            m, w, r = rel(v, 0, "dev")
            ok = m <= b[0] - MARGIN and w <= b[1]
            pr = paired(r, b[2])
            print(f"pilot: {v}0 dev MASE {m:.4f} WQL {w:.4f} paired/B0 {pr:.4f} vs B0 {b[0]:.4f} / {b[1]:.4f} "
                  f"(rule MASE <= {b[0] - MARGIN:.4f} and WQL <= {b[1]:.4f}) -> {'promising' if ok else 'not promising'}",
                  file=sys.stderr)
            if ok:
                cand.append((m, w, pr, v))
        if not cand:
            print("pilot: no promising variant -> keep B, end of cycle", file=sys.stderr)
            print("none")
            return
        cand.sort()
        pick = cand[0]
        if len(cand) == 2 and abs(cand[0][0] - cand[1][0]) < TIE:
            c = sorted(cand, key=lambda x: x[1])
            pick = c[0] if abs(c[0][1] - c[1][1]) >= TIE else min(cand, key=lambda x: x[2])
            print(f"pilot: MASE tie (< {TIE}) -> tie-break by WQL, then paired ratio", file=sys.stderr)
        print(f"pilot: selected {pick[3]} for seed 1", file=sys.stderr)
        print(pick[3])
    elif step == "confirm":
        v = sys.argv[2]
        b, x = rel("B", 1, "dev"), rel(v, 1, "dev")
        ok = x[0] <= b[0] - MARGIN
        print(f"confirm: {v}1 dev MASE {x[0]:.4f} WQL {x[1]:.4f} paired/B1 {paired(x[2], b[2]):.4f} vs B1 "
              f"{b[0]:.4f} / {b[1]:.4f} (rule MASE <= {b[0] - MARGIN:.4f}) -> {'pass' if ok else 'stop'}", file=sys.stderr)
        print("pass" if ok else "stop")
    elif step == "retain":
        v = sys.argv[2]
        bm = [rel("B", s, "test")[0] for s in (0, 1)]
        vm = [rel(v, s, "test")[0] for s in (0, 1)]
        ok = sum(vm) / 2 < sum(bm) / 2
        print(f"retain: {v} test {vm[0]:.4f} / {vm[1]:.4f} (mean {sum(vm) / 2:.4f}) vs B {bm[0]:.4f} / {bm[1]:.4f} "
              f"(mean {sum(bm) / 2:.4f}) -> {'retained' if ok else 'rejected'}", file=sys.stderr)
        print("retained" if ok else "rejected")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
