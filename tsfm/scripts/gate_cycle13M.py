"""Cycle 13, arm M gates (reports/research/13_calendar_diagnostic/PLAN_M.md §5), fixed before any M result.

Arm M = B + slow drift of the shape of the primary cycle in the calendar generator
(configs/train_c13_M.yaml). Control, reused: B (cycle 11; same init per seed, same 1M-episode budget,
procedure, evaluation; B's training stream is bit-identical with the current code, compat_M.log).

    python scripts/gate_cycle13M.py pilot     # M0 vs B0 (dev) -> prints "seed1" or "stop"
    python scripts/gate_cycle13M.py confirm   # M0 + M1 (dev)  -> prints "replace" or "keep"
    python scripts/gate_cycle13M.py retain    # M test seed mean vs B (0.7671) -> "retained" / "rejected"

Rules (selection on dev only; test only for a confirmed candidate):
- pilot (seed 0): seed 1 only if M0 dev rel. MASE <= B0 dev rel. MASE - 0.003 and M0 dev rel. WQL <=
  B0 dev rel. WQL (B0 scores exact, recomputed from its dev csv, not rounded); otherwise "stop": the
  campaign ends and B is kept (amendment of 2026-12-10, before any M result: the pilot must meet the
  same per-seed condition as the confirmation);
- confirmation (both seeds): "replace" if M_s dev rel. MASE <= B_s - 0.003 and dev rel. WQL <= B_s
  on both seeds (same rule as cycles 10-13), else "keep";
- retain: test of M0 and M1, retained if the seed-mean test rel. MASE is strictly below B's exact
  seed mean (from B's test csv files, 0.7671 rounded) and the seed-mean test rel. WQL is not above B's.
Reported, not decisive (mechanism check): paired dev MASE ratio M/B on the DRIFT group (datasets whose
dev histories mostly show a decaying daily-cycle correlation, DIAGNOSTIC.md §7: ett1, ett2,
jena_weather, kdd_cup_2018, sz_taxi, bitbrains_fast_storage, bitbrains_rnd; their intraday configs only), on 10S (generator
unchanged there) and on the other configs, with bootstrap 95 % intervals over configs.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_cycle13 as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARM = os.environ.get("GATE13_ARM", "M")  # "V" for arm V (PLAN_V.md): same rules, files c13_V_s{s}*.csv
G.DIRS[ARM] = (Path(os.environ.get("GATE13M_DIR", G.R / "13_calendar_diagnostic/gift")), "c13")  # env: dry runs
DRIFT = ("ett1/", "ett2/", "jena_weather/", "kdd_cup_2018/", "sz_taxi/", "bitbrains_fast_storage/", "bitbrains_rnd/")
MARGIN = 0.003


def drift(c: str) -> bool:
    return c.startswith(DRIFT) and c.split("/")[1] in ("5T", "10T", "15T", "30T", "H")


def groups(s: int) -> tuple[dict, list[str]]:
    m, b = G.scores(ARM, s), G.scores("B", s)
    out, lines = {"M": m[:2], "B": b[:2]}, []
    for name, keep in (("drift group", drift), ("10S", G.is10s), ("others", lambda c: not drift(c) and not G.is10s(c))):
        r, logs = G.paired(m[2], b[2], keep)
        lo, hi = G.boot(logs)
        out[name] = (r, logs)
        lines.append(f"{name} ({len(logs)} configs) {ARM}{s}/B{s} {r:.4f} [{lo:.4f}, {hi:.4f}]")
    return out, lines


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "pilot":
        st, lines = groups(0)
        G.say(f"pilot {ARM}: {ARM}0 dev MASE {st['M'][0]:.4f} WQL {st['M'][1]:.4f} | B0 {st['B'][0]:.4f} / {st['B'][1]:.4f}")
        G.say(f"pilot {ARM}: " + "; ".join(lines))
        go = st["M"][0] <= st["B"][0] - MARGIN and st["M"][1] <= st["B"][1]
        G.say(f"pilot {ARM}: rule MASE <= B0 - {MARGIN} ({st['B'][0] - MARGIN:.6f}) and WQL <= B0 ({st['B'][1]:.6f}): "
              f"{ARM}0 {st['M'][0]:.6f} / {st['M'][1]:.6f} -> {'seed 1 next' if go else 'stop, B kept'}")
        print("seed1" if go else "stop")
    elif step == "confirm":
        s0, l0 = groups(0)
        s1, l1 = groups(1)
        G.say(f"confirm {ARM}: seed 0: " + "; ".join(l0))
        G.say(f"confirm {ARM}: seed 1: " + "; ".join(l1))
        for name in ("drift group", "10S", "others"):
            logs = [(a + b) / 2 for a, b in zip(s0[name][1], s1[name][1])]
            lo, hi = G.boot(logs)
            G.say(f"confirm {ARM}: {name} M/B two-seed mean {math.exp(sum(logs) / len(logs)):.4f} [{lo:.4f}, {hi:.4f}]")
        rep = all(s["M"][0] <= s["B"][0] - MARGIN and s["M"][1] <= s["B"][1] for s in (s0, s1))
        G.say(f"confirm {ARM}: replacement rule (both seeds MASE <= B - {MARGIN}, WQL <= B): M {s0['M'][0]:.4f} / "
              f"{s1['M'][0]:.4f} (WQL {s0['M'][1]:.4f} / {s1['M'][1]:.4f}) vs B {s0['B'][0]:.4f} / {s1['B'][0]:.4f} "
              f"(WQL {s0['B'][1]:.4f} / {s1['B'][1]:.4f}) -> {'test M' if rep else 'keep B'}")
        print("replace" if rep else "keep")
    elif step == "retain":
        m = [G.scores(ARM, s, "test")[:2] for s in (0, 1)]
        b = [G.scores("B", s, "test")[:2] for s in (0, 1)]
        mm, mw = (m[0][0] + m[1][0]) / 2, (m[0][1] + m[1][1]) / 2
        bm, bw = (b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2
        ok = mm < bm and mw <= bw
        G.say(f"retain {ARM}: test MASE {m[0][0]:.6f} / {m[1][0]:.6f} (mean {mm:.6f}) vs B {b[0][0]:.6f} / {b[1][0]:.6f} "
              f"(mean {bm:.6f}); WQL {m[0][1]:.6f} / {m[1][1]:.6f} (mean {mw:.6f}) vs B {b[0][1]:.6f} / {b[1][1]:.6f} "
              f"(mean {bw:.6f}) -> {'retained' if ok else 'rejected'}")
        print("retained" if ok else "rejected")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
