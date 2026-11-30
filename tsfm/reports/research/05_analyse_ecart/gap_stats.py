import csv, math, sys
from collections import defaultdict
import numpy as np
from tsfm.benchmarks.gift_eval import all_configs, load_reference

G = "reports/gift_eval/approach1/"
def rows(p):
    with open(G + p, encoding="utf-8") as f:
        return {r["dataset"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"])} for r in csv.DictReader(f)}
s0, s1 = rows("jepa_e0_n3_long_best_sym_fh_ctx2048.csv"), rows("jepa_e0_n3_long_s1_best_sym_fh_ctx2048.csv")
ref, sn = load_reference("Timestral-5M"), load_reference("Seasonal_Naive")
cfg = {c.config_name: c for c in all_configs()}
K = sorted(s0)
g0 = np.array([math.log(s0[k]["MASE"] / ref[k]["MASE"]) for k in K])
g1 = np.array([math.log(s1[k]["MASE"] / ref[k]["MASE"]) for k in K])
gm = (g0 + g1) / 2
seed = np.array([math.log(s1[k]["MASE"] / s0[k]["MASE"]) for k in K])
print(f"seed-mean aggregate ratio {math.exp(gm.mean()):.4f}")
print(f"configs where we beat Timestral (seed mean): {(gm < 0).sum()}/97; within 5 %: {(np.abs(gm) < 0.05).sum()}")
print("gap quantiles (ratio) 10/25/50/75/90 %:", " ".join(f"{math.exp(q):.3f}" for q in np.quantile(gm, [.1, .25, .5, .75, .9])))
print(f"seed-to-seed per-config |log ratio|: median {math.exp(np.median(np.abs(seed))):.3f}, 90 % {math.exp(np.quantile(np.abs(seed), .9)):.3f}")
print(f"aggregate without the top 10 configs: {math.exp(np.sort(gm)[:-10].mean()):.4f}")
# per-config mean gap by term and by freq (not share: mean, so groups compare directly)
for name, fn in (("term", lambda c: c.term), ("freq", lambda c: c.freq_label)):
    d = defaultdict(list)
    for k, v in zip(K, gm):
        d[fn(cfg[k])].append(v)
    print(f"mean gap per config by {name}: " + ", ".join(f"{n} {math.exp(np.mean(v)):.3f} (n {len(v)})" for n, v in sorted(d.items(), key=lambda kv: -np.mean(kv[1]))))
# WQL gap
w = np.array([math.log(math.sqrt(s0[k]["WQL"] * s1[k]["WQL"]) / ref[k]["WQL"]) for k in K])
print(f"WQL aggregate ratio vs Timestral {math.exp(w.mean()):.4f}; MASE {math.exp(gm.mean()):.4f}")
# does the gap shrink where seasonal naive is strong / weak?
rel = np.array([math.log(ref[k]["MASE"] / sn[k]["MASE"]) for k in K])
print(f"corr(gap, Timestral rel. to SNaive) {np.corrcoef(gm, rel)[0, 1]:.2f}")
lo, hi = rel < np.median(rel), rel >= np.median(rel)
print(f"gap where Timestral beats SNaive by a lot: {math.exp(gm[lo].mean()):.3f}; by little: {math.exp(gm[hi].mean()):.3f}")
