"""Cycle 14 gates (reports/research/14_inference_context/PLAN.md), fixed before any cycle-14 evaluation.

    python scripts/gate_c14.py pilot     # 4 rules on B0 dev vs B0 at 4096 -> prints the selected rule or "stop"
    python scripts/gate_c14.py confirm   # selected rule on B1 dev          -> prints "test" or "keep"
    python scripts/gate_c14.py retain    # selected rule, test, both seeds  -> prints "retained" or "rejected"

Reference: B at max context 4096, recorded scores (11_calendar25/gift/c11_B_s{s}[_dev].csv), recomputed
here at full precision (B0 dev 0.756375 / 0.601883, B1 dev 0.756739 / 0.604219, test mean 0.767116 /
0.536648 rounded). Rule scores: c14_<rule>_s<s>[_dev].csv from scripts/c14_combine.py; rel. MASE / WQL =
geometric mean over configs of metric / Seasonal Naive (dev: same windows; test: official), as for B.
- pilot: a rule passes if MASE <= B0 - 0.003 and WQL <= B0. Among passing rules: lowest MASE; ties
  (equal to 6 decimals) broken by lower WQL, then fewer forward passes, then lower total inference
  time. No pass -> "stop" (B kept, experiment ends).
- confirm: the selected rule, unchanged, on B1: MASE <= B1 - 0.003 and WQL <= B1.
- retain: mean over seeds of test MASE < B's mean and mean test WQL <= B's mean.
Details go to stderr (the queue appends them to runs/c14/gate.log); the rule to runs/c14/selected.txt.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import gmean, load, ratios  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B_DIR = ROOT / "reports/research/11_calendar25/gift"
OUT = Path(os.environ.get("GATE14_DIR", ROOT / "reports/research/14_inference_context/gift"))
SEL = Path(os.environ.get("GATE14_RUNS", ROOT / "runs/c14")) / "selected.txt"
RULES = ("c1024", "c8192", "a1024_4096", "a1024_4096_8192")
MARGIN = 0.003


def say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def rel(path: Path, split: str) -> tuple[float, float, int, float]:
    rows = load(path)
    m, w = ratios(rows, split, "MASE"), ratios(rows, split, "WQL")
    passes = int(next(iter(rows.values())).get("passes") or 2)
    t = sum(float(r.get("infer_s") or "nan") for r in rows.values())
    return gmean(m.values()), gmean(w.values()), passes, t


def b(s: int, split: str) -> tuple[float, float]:
    m, w, _, _ = rel(B_DIR / f"c11_B_s{s}{'_dev' if split == 'dev' else ''}.csv", split)
    return m, w


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "pilot":
        bm, bw = b(0, "dev")
        ref = OUT / "c14_c4096_s0_dev.csv"
        if ref.exists():
            rm, rw, _, _ = rel(ref, "dev")
            say(f"pilot: B0 at 4096 rerun {rm:.6f} / {rw:.6f} vs recorded {bm:.6f} / {bw:.6f} (reproducibility check)")
        res = {}
        for r in RULES:
            m, w, p, t = rel(OUT / f"c14_{r}_s0_dev.csv", "dev")
            ok = m <= bm - MARGIN and w <= bw
            res[r] = (m, w, p, t, ok)
            say(f"pilot: {r:<16} MASE {m:.6f} WQL {w:.6f} passes {p} infer {t:.0f} s -> {'pass' if ok else 'fail'}")
        ok = [r for r in RULES if res[r][4]]
        say(f"pilot: rule MASE <= {bm - MARGIN:.6f} and WQL <= {bw:.6f} (B0 at 4096, exact {bm!r} / {bw!r})")
        if not ok:
            say("pilot: no rule passes -> stop, B kept")
            SEL.parent.mkdir(parents=True, exist_ok=True)
            SEL.write_text("none\n")
            print("stop")
            return
        sel = min(ok, key=lambda r: (round(res[r][0], 6), res[r][1], res[r][2], res[r][3]))
        say(f"pilot: passing {ok}; selected {sel}")
        SEL.parent.mkdir(parents=True, exist_ok=True)
        SEL.write_text(sel + "\n")
        print(sel)
    elif step == "confirm":
        sel = SEL.read_text().strip()
        bm, bw = b(1, "dev")
        m, w, p, t = rel(OUT / f"c14_{sel}_s1_dev.csv", "dev")
        ok = m <= bm - MARGIN and w <= bw
        say(f"confirm: {sel} on B1 dev MASE {m:.6f} WQL {w:.6f} vs <= {bm - MARGIN:.6f} / <= {bw:.6f} "
            f"-> {'pass, test next' if ok else 'fail, B kept'}")
        print("test" if ok else "keep")
    elif step == "retain":
        sel = SEL.read_text().strip()
        v = [rel(OUT / f"c14_{sel}_s{s}.csv", "test")[:2] for s in (0, 1)]
        r = [b(s, "test") for s in (0, 1)]
        mm, mw = (v[0][0] + v[1][0]) / 2, (v[0][1] + v[1][1]) / 2
        bm, bw = (r[0][0] + r[1][0]) / 2, (r[0][1] + r[1][1]) / 2
        ok = mm < bm and mw <= bw
        say(f"retain: {sel} test MASE {v[0][0]:.6f} / {v[1][0]:.6f} (mean {mm:.6f}) vs B mean {bm:.6f}; "
            f"WQL {v[0][1]:.6f} / {v[1][1]:.6f} (mean {mw:.6f}) vs B mean {bw:.6f} -> {'retained' if ok else 'rejected'}")
        print("retained" if ok else "rejected")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
