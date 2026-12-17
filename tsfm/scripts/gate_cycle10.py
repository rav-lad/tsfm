"""Cycle 10 pilot gate (reports/research/10_cycle_ctx2/PLAN.md): prints the arm to confirm on seed 1.

    python scripts/gate_cycle10.py C A        # candidates; reads gift/c10_{T,C,A}_s0_dev.csv

A variant is promising if its dev rel. MASE <= T0 - 0.003 and its dev rel. WQL <= T0's; the best
promising one (lowest dev rel. MASE) is printed, or ``none``. Details go to stderr.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import gmean, load, ratios  # noqa: E402

G = Path(__file__).resolve().parents[1] / "reports/research/10_cycle_ctx2/gift"


def dev(arm: str) -> tuple[float, float] | None:
    p = G / f"c10_{arm}_s0_dev.csv"
    if not p.exists():
        return None
    rows = load(p)
    return gmean(ratios(rows, "dev", "MASE").values()), gmean(ratios(rows, "dev", "WQL").values())


def main() -> None:
    t = dev("T")
    if t is None:
        print("none")
        print("gate: control T0 missing", file=sys.stderr)
        return
    best = None
    for arm in sys.argv[1:]:
        v = dev(arm)
        ok = v is not None and v[0] <= t[0] - 0.003 and v[1] <= t[1]
        print(f"gate: {arm} {v} vs T0 {t} -> {'promising' if ok else 'not promising'}", file=sys.stderr)
        if ok and (best is None or v[0] < best[1][0]):
            best = (arm, v)
    print(best[0] if best else "none")


if __name__ == "__main__":
    main()
