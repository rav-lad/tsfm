"""Experiment 09 summary: GIFT rel. MASE of r09_ctx2 / r09_cap2 vs E4 (research 08), dev and test, 4M and long.

    PYTHONPATH=src python scripts/summarize_research09.py   # from tsfm/
"""
import sys; sys.path.insert(0,"scripts")
from pathlib import Path
import numpy as np
from summarize_research08 import load, ratios, gmean, breakdown, paired
G9=Path("reports/research/09_ratio_horizon_contexte/gift"); G8=Path("reports/research/08_synthetic_generators/gift")
def sc(path, split):
    rows=load(path); r=ratios(rows,split,"MASE"); w=ratios(rows,split,"WQL"); b=breakdown(r,rows)
    return r, b, gmean(w.values())
res={}
for v,G in [("c_e4",G8),("r09_ctx2",G9),("r09_cap2",G9)]:
  for stage in ["","_long"]:
    for split in ["dev","test"]:
      vals=[]
      for s in (0,1):
        f=G/f"{v}_s{s}{stage}{'_dev' if split=='dev' else ''}.csv"
        r,b,w=sc(f,split); vals.append((b["all"],b["term"],w,r))
      res[(v,stage,split)]=vals
      t=" ".join(f"{k}={np.mean([x[1][k] for x in vals]):.3f}" for k in ("short","medium","long"))
      print(f"{v:9s} {stage or '_4M':6s} {split:4s} s0 {vals[0][0]:.4f} s1 {vals[1][0]:.4f} mean {np.mean([x[0] for x in vals]):.4f} WQL {np.mean([x[2] for x in vals]):.3f} | {t}")
for v in ("r09_ctx2","r09_cap2"):
  for s in (0,1):
    p=paired(res[(v,"_long","test")][s][3],res[("c_e4","_long","test")][s][3]); print(v,"long test paired vs E4 s",s,{k:(round(x,4) if isinstance(x,float) else x) for k,x in p.items() if not isinstance(x,list)})
# by freq long test
for v in ("c_e4","r09_ctx2","r09_cap2"):
  rows=[load(G8/f"c_e4_s{s}_long.csv") if v=="c_e4" else load(G9/f"{v}_s{s}_long.csv") for s in (0,1)]
  bs=[breakdown(ratios(r,"test","MASE"),r)["freq"] for r in rows]
  print(v, " ".join(f"{k}={np.mean([b[k] for b in bs]):.3f}" for k in sorted(bs[0])))
