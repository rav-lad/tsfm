"""Cycle 11 gates (reports/research/11_calendar25/PLAN.md), rules of cycle 10 applied mechanically.

    python scripts/gate_cycle11.py pilot     # B0 vs T0 (dev) -> prints "pass" or "stop"
    python scripts/gate_cycle11.py confirm   # B1 vs T1 (dev) -> prints "pass" or "stop"
    python scripts/gate_cycle11.py retain    # B test seed mean vs T test seed mean -> "retained" / "rejected"

Controls T0 / T1 come from cycle 10 (``10_cycle_ctx2/gift/c10_T_s{s}[_dev].csv``), the variant from
``11_calendar25/gift/c11_B_s{s}[_dev].csv``. Details go to stderr.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import gmean, load, ratios  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/research"
T_DIR, B_DIR = R / "10_cycle_ctx2/gift", R / "11_calendar25/gift"
MARGIN = 0.003


def rel(path: Path, split: str) -> tuple[float, float]:
    rows = load(path)
    return gmean(ratios(rows, split, "MASE").values()), gmean(ratios(rows, split, "WQL").values())


def csv(d: Path, name: str, split: str) -> Path:
    return d / f"{name}{'_dev' if split == 'dev' else ''}.csv"


def main() -> None:
    step = sys.argv[1]
    if step in ("pilot", "confirm"):
        s = 0 if step == "pilot" else 1
        t = rel(csv(T_DIR, f"c10_T_s{s}", "dev"), "dev")
        b = rel(csv(B_DIR, f"c11_B_s{s}", "dev"), "dev")
        ok = b[0] <= t[0] - MARGIN and (step == "confirm" or b[1] <= t[1])
        rule = f"MASE <= {t[0] - MARGIN:.4f}" + (f" and WQL <= {t[1]:.4f}" if step == "pilot" else "")
        print(f"{step}: B{s} dev MASE {b[0]:.4f} WQL {b[1]:.4f} vs T{s} {t[0]:.4f} / {t[1]:.4f} "
              f"(rule {rule}) -> {'pass' if ok else 'stop'}", file=sys.stderr)
        print("pass" if ok else "stop")
    elif step == "retain":
        tm = [rel(csv(T_DIR, f"c10_T_s{s}", "test"), "test")[0] for s in (0, 1)]
        bm = [rel(csv(B_DIR, f"c11_B_s{s}", "test"), "test")[0] for s in (0, 1)]
        ok = sum(bm) / 2 < sum(tm) / 2
        print(f"retain: B test {bm[0]:.4f} / {bm[1]:.4f} (mean {sum(bm) / 2:.4f}) vs T {tm[0]:.4f} / {tm[1]:.4f} "
              f"(mean {sum(tm) / 2:.4f}) -> {'retained' if ok else 'rejected'}", file=sys.stderr)
        print("retained" if ok else "rejected")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
