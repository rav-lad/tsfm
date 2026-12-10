"""Cycle 13 gates (reports/research/13_calendar_diagnostic/PLAN.md §5), fixed before any cycle-13 result.

Arm N = the reference B without the 10S frequency of the calendar generator (configs/train_c13_N.yaml).
Controls, reused (same init per seed, same 1M-episode budget, procedure, code and evaluation): B (cycle
11) and T (cycle 10, calendar 10 %). N is a discriminating ablation, not a candidate recipe; it would
replace B only through the usual rules (margin 0.003 on dev for both seeds, then test).

    python scripts/gate_cycle13.py pilot     # N0 vs B0 / T0 (dev)  -> prints "seed1" or "stop"
    python scripts/gate_cycle13.py confirm   # N0 + N1 (dev)        -> prints "replace" or "keep"
    python scripts/gate_cycle13.py retain    # N test seed mean vs B (0.7671) -> "retained" / "rejected"

Classification of the hypothesis "the calendar gain of B is carried by its 10S component":
- r10_s = paired dev MASE ratio N_s / B_s over the 6 dev 10S configs (geometric mean), g_s = the same
  ratio T_s / B_s (s0 1.1394, s1 1.0402: what dropping calendar from 25 % to 10 % cost on 10S);
- ro_s = paired N_s / B_s over the 90 other dev configs (T_s / B_s there: 1.0019 / 1.0048).
- Pilot (seed 0, indicative only: 10S scores differ by up to 13 % between seeds of one recipe):
  "10S-carried" if r10_0 >= 1 + 0.5 (g_0 - 1) = 1.0697; "not 10S-carried" if r10_0 <= 1 + 0.25 (g_0 - 1)
  = 1.0348; otherwise "undecided". Seed 1 runs in every case (the classification needs two seeds), as
  long as the budget allows; the pilot can only stop the cycle for a broken run (N0 dev rel. MASE
  above T0's by more than 0.003, i.e. worse than the 10 % calendar recipe overall).
- Confirmation (two seeds): R10 = geometric mean over seeds of r10_s, G = geometric mean of g_s
  (1.0887). "10S-carried" if R10 >= 1 + 0.5 (G - 1) = 1.0443 and r10_s > 1 on both seeds;
  "not 10S-carried" if R10 <= 1 + 0.25 (G - 1) = 1.0222; otherwise "undecided".
  Ro = geometric mean over seeds of ro_s is reported with a bootstrap 95 % interval over configs.
- Replacement of B (independent of the classification): N_s dev rel. MASE <= B_s - 0.003 on both
  seeds and dev rel. WQL <= B_s's -> test of N0 and N1 -> retained if the test seed mean < 0.7671.
Details go to stderr; the classification is written to runs/c13/classification.txt.
"""

from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_research08 import gmean, load, ratios  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports/research"
DIRS = {"B": (R / "11_calendar25/gift", "c11"), "T": (R / "10_cycle_ctx2/gift", "c10"),
        "N": (Path(os.environ.get("GATE13_N_DIR", R / "13_calendar_diagnostic/gift")), "c13")}  # env: dry runs
MARGIN = 0.003
B_TEST_MEAN = 0.7671


def path(arm: str, s: int, split: str) -> Path:
    d, pre = DIRS[arm]
    return d / f"{pre}_{arm}_s{s}{'_dev' if split == 'dev' else ''}.csv"


def scores(arm: str, s: int, split: str = "dev"):
    rows = load(path(arm, s, split))
    raw = {k: float(v["MASE"]) for k, v in rows.items()}
    return gmean(ratios(rows, split, "MASE").values()), gmean(ratios(rows, split, "WQL").values()), raw


def paired(a: dict, b: dict, keep) -> tuple[float, list[float]]:
    k = sorted(x for x in set(a) & set(b) if keep(x))
    logs = [math.log(a[x] / b[x]) for x in k]
    return math.exp(sum(logs) / len(logs)), logs


def is10s(c: str) -> bool:
    return "/10S/" in c


def boot(logs: list[float], n: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    m = sorted(math.exp(sum(rng.choice(logs) for _ in logs) / len(logs)) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def seed_stats(s: int) -> dict:
    n, b, t = scores("N", s), scores("B", s), scores("T", s)
    r10, _ = paired(n[2], b[2], is10s)
    ro, lo = paired(n[2], b[2], lambda c: not is10s(c))
    g, _ = paired(t[2], b[2], is10s)
    go, _ = paired(t[2], b[2], lambda c: not is10s(c))
    return {"N": n[:2], "B": b[:2], "T": t[:2], "r10": r10, "ro": ro, "ro_logs": lo, "g": g, "go": go}


def classify(r10: float, g: float, both_above_one: bool = True) -> str:
    if r10 >= 1 + 0.5 * (g - 1) and both_above_one:
        return "10S-carried"
    if r10 <= 1 + 0.25 * (g - 1):
        return "not 10S-carried"
    return "undecided"


def say(msg: str) -> None:
    print(msg, file=sys.stderr)


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "pilot":
        st = seed_stats(0)
        c = classify(st["r10"], st["g"])
        lo, hi = boot(st["ro_logs"])
        say(f"pilot: N0 dev MASE {st['N'][0]:.4f} WQL {st['N'][1]:.4f} | B0 {st['B'][0]:.4f} / {st['B'][1]:.4f} | "
            f"T0 {st['T'][0]:.4f} / {st['T'][1]:.4f}")
        say(f"pilot: 10S N0/B0 {st['r10']:.4f} (T0/B0 {st['g']:.4f}; thresholds >= {1 + 0.5 * (st['g'] - 1):.4f} "
            f"carried, <= {1 + 0.25 * (st['g'] - 1):.4f} not) -> indicative: {c}; others N0/B0 {st['ro']:.4f} "
            f"[{lo:.4f}, {hi:.4f}] (T0/B0 {st['go']:.4f})")
        broken = st["N"][0] > st["T"][0] + MARGIN
        say(f"pilot: {'N0 worse than T0 by more than 0.003 -> stop (run suspect)' if broken else 'seed 1 next'}")
        print("stop" if broken else "seed1")
    elif step == "confirm":
        s0, s1 = seed_stats(0), seed_stats(1)
        R10 = math.sqrt(s0["r10"] * s1["r10"])
        G = math.sqrt(s0["g"] * s1["g"])
        c = classify(R10, G, s0["r10"] > 1 and s1["r10"] > 1)
        Ro = math.sqrt(s0["ro"] * s1["ro"])
        logs = [(a + b) / 2 for a, b in zip(s0["ro_logs"], s1["ro_logs"])]
        lo, hi = boot(logs)
        say(f"confirm: 10S N/B s0 {s0['r10']:.4f} s1 {s1['r10']:.4f} mean {R10:.4f} (T/B mean {G:.4f}; >= "
            f"{1 + 0.5 * (G - 1):.4f} carried, <= {1 + 0.25 * (G - 1):.4f} not) -> {c}")
        say(f"confirm: others N/B s0 {s0['ro']:.4f} s1 {s1['ro']:.4f} mean {Ro:.4f} [{lo:.4f}, {hi:.4f}] "
            f"(T/B mean {math.sqrt(s0['go'] * s1['go']):.4f})")
        rep = all(s["N"][0] <= s["B"][0] - MARGIN and s["N"][1] <= s["B"][1] for s in (s0, s1))
        say(f"confirm: replacement rule (both seeds MASE <= B - {MARGIN}, WQL <= B): "
            f"N {s0['N'][0]:.4f} / {s1['N'][0]:.4f} vs B {s0['B'][0]:.4f} / {s1['B'][0]:.4f} -> "
            f"{'test N' if rep else 'keep B'}")
        out = ROOT / "runs/c13/classification.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"{c}\nR10 {R10:.4f} G {G:.4f} Ro {Ro:.4f} [{lo:.4f}, {hi:.4f}]\n")
        print("replace" if rep else "keep")
    elif step == "retain":
        vm = [scores("N", s, "test")[0] for s in (0, 1)]
        ok = sum(vm) / 2 < B_TEST_MEAN
        say(f"retain: N test {vm[0]:.4f} / {vm[1]:.4f} (mean {sum(vm) / 2:.4f}) vs B mean {B_TEST_MEAN} -> "
            f"{'retained' if ok else 'rejected'}")
        print("retained" if ok else "rejected")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
