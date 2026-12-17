"""Cycle 12 (reports/research/12_substitutions): mixes T / B / D / E as the sampler uses them.

    PYTHONPATH=src python scripts/check_mix_c12.py [--n 1000000]      # from tsfm/

For each data config: (1) keys of the resolved config that differ from the control T
(``train_r09_ctx2_long.yaml``); (2) the family probabilities of ``SyntheticEpisodeSource`` after
``effective_mix`` (renormalization, dropped families); (3) the families actually drawn for the
training sample ids 0 .. n-1 (the 15,625 x 64 ids of a 1M-episode continuation), replaying the
sampler's own FAMILY stream (first attempt; retries after a contract error are rare and redraw);
(4) the ratio of each "other" generator to the "others" total, which must equal T's.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from tsfm.data import SyntheticEpisodeSource, load_config
from tsfm.data.rng import Stream

ARMS = {"T": "configs/train_r09_ctx2_long.yaml", "B": "configs/train_c10_cal25.yaml",
        "D": "configs/train_c12_D.yaml", "E": "configs/train_c12_E.yaml"}
TARGET = {"T": (0.10, 0.50), "B": (0.25, 0.35), "D": (0.25, 0.50), "E": (0.10, 0.35)}  # calendar, cauker


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    a = ap.parse_args()
    ref = flat(load_config(ARMS["T"]))
    t_mix = SyntheticEpisodeSource(load_config(ARMS["T"])).mix
    t_others = {k: v for k, v in t_mix.items() if k not in ("calendar_seasonal", "cauker")}
    out = {}
    ok = True
    for arm, path in ARMS.items():
        cfg = load_config(path)
        f = flat(cfg)
        diff = sorted(k for k in set(f) | set(ref) if f.get(k) != ref.get(k))
        src = SyntheticEpisodeSource(cfg, split="train")
        fams, p = src._families, src._family_p
        counts = Counter()
        for i in range(a.n):
            r = src._rng(i, Stream.FAMILY, 0)
            u = r.random()
            if u < src.multivariate_probability(i):
                counts["multivariate"] += 1
            else:
                counts[fams[int(r.choice(len(fams), p=p))]] += 1
        real = {k: counts[k] / a.n for k in fams}
        others = {k: v for k, v in src.mix.items() if k not in ("calendar_seasonal", "cauker")}
        so = sum(others.values())
        rel_dev = max(abs(others[k] / so - t_others[k] / sum(t_others.values())) for k in others)
        cal, cau = TARGET[arm]
        good = (abs(src.mix["calendar_seasonal"] - cal) < 1e-12 and abs(src.mix["cauker"] - cau) < 1e-12
                and abs(so - (1 - cal - cau)) < 1e-12 and rel_dev < 1e-12 and not src.dropped_families
                and abs(sum(p) - 1) < 1e-12 and counts.get("multivariate", 0) == 0)
        ok &= good
        print(f"\n== {arm} ({path}) {'OK' if good else 'MISMATCH'}")
        print("resolved-config keys differing from T:", diff or "none")
        print(f"dropped families: {src.dropped_families or 'none'}; multivariate episodes: {counts.get('multivariate', 0)}")
        print(f"{'family':20s} {'config p':>9s} {'realized':>9s} {'diff':>8s}  {'share of others':>15s}")
        for k in fams:
            sh = f"{src.mix[k] / so:.6f}" if k in others else ""
            print(f"{k:20s} {src.mix[k]:9.6f} {real[k]:9.6f} {real[k] - src.mix[k]:+8.5f}  {sh:>15s}")
        g = {"calendar": ("calendar_seasonal",), "cauker": ("cauker",), "others": tuple(others)}
        print("groups (config / realized): " + ", ".join(
            f"{n} {sum(src.mix[k] for k in ks):.4f} / {sum(real[k] for k in ks):.4f}" for n, ks in g.items()))
        print(f"max deviation of an 'other' share from T's: {rel_dev:.1e}")
        out[arm] = {"config": path, "diff_vs_T": diff, "p": src.mix, "realized": real, "n": a.n,
                    "others_share_max_dev_vs_T": rel_dev, "ok": bool(good)}
    print(f"\nall arms as specified: {ok}")
    with open("reports/research/12_substitutions/mix_check.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
