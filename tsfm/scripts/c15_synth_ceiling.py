"""Cycle 15, step 3b: how much information do the synthetic ``info`` episodes offer? In-context
ridge (same probe as scripts/c15_probe.py) with and without the covariates on the validation
episodes of scripts/c15_synth.py, next to B and B + fusion, as median MAE on the TARGET channel in the
collate-normalized scale, overall and on steps h <= tau / h > tau.

    python scripts/c15_synth_ceiling.py [--n 256] [--fusion runs/c15/synth_s0/fusion.pt]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c15_probe import forecast  # noqa: E402
from c15_synth import H, L, ROOT, evaluate, get_meta, source, tau_of  # noqa: E402

from tsfm.data.normalizers import RobustScaler  # noqa: E402
from tsfm.models.aux_fusion import AuxConfig, AuxForecaster  # noqa: E402
from tsfm.training.trainer import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--fusion", default="runs/c15/synth_s0/fusion.pt")
    a = ap.parse_args()
    torch.set_num_threads(8)
    src = source("val_id/c15_aux", False)
    eps = [get_meta(src, i) for i in range(a.n)]  # the first n episodes of the info validation set
    taus = np.array([tau_of(e) for e in eps])
    sc = RobustScaler()
    ae_own, ae_aux = [], []
    for ep in eps:
        t = sc.transform(ep)
        z = ep.values.astype(np.float64)
        loc, scale = t["scaling_stats"][:, 0], t["scaling_stats"][:, 1]
        zn = (z - loc[:, None]) / scale[:, None]
        ti = int(ep.target_channels[0])
        hist = [zn[ti, :L]] + [zn[k, :L] for k in range(ep.n_channels) if k != ti]
        hist = [np.where(ep.observed_mask[k, :L], h, np.nan) for k, h in zip([ti] + [k for k in range(ep.n_channels) if k != ti], hist)]
        hist = [np.nan_to_num(h - np.nanmean(h)) for h in hist]  # ridge works on centred, gap-zeroed windows
        lab = zn[ti, L:L + H]
        mu = np.nanmean(np.where(ep.observed_mask[ti, :L], zn[ti, :L], np.nan))
        f_own = forecast([hist[0]], [64], H)
        f_aux = forecast(hist, [64] + [32] * (len(hist) - 1), H)
        ae_own.append(np.abs(f_own + mu - lab))
        ae_aux.append(np.abs(f_aux + mu - lab))
    ae_own, ae_aux = np.array(ae_own), np.array(ae_aux)
    base = load_model(ROOT / "runs/c11/c11_B_s0/last.pt", "cpu")
    m = AuxForecaster(base, AuxConfig(aux_length=L))
    m.fusion.load_state_dict(torch.load(ROOT / a.fusion, weights_only=False)["fusion"])
    eb, ef = evaluate(m, eps, taus, use_aux=False), evaluate(m, eps, taus, use_aux=True)
    h = np.arange(1, H + 1)[None, :]
    inf = h <= taus[:, None]
    res = {}
    for name, x in (("ridge_own", ae_own), ("ridge_aux", ae_aux), ("B", eb["ae"]), ("B_fusion", ef["ae"])):
        res[name] = {"all": float(x.mean()), "h_le_tau": float(x[inf].mean()), "h_gt_tau": float(x[~inf].mean())}
    res["ratios"] = {"ridge_aux/ridge_own": {k: res["ridge_aux"][k] / res["ridge_own"][k] for k in res["B"]},
                     "B_fusion/B": {k: res["B_fusion"][k] / res["B"][k] for k in res["B"]},
                     "ridge_aux/B": {k: res["ridge_aux"][k] / res["B"][k] for k in res["B"]}}
    res["n"], res["fusion"] = a.n, a.fusion
    out = ROOT / "reports/research/15_covariates/synthetic_ceiling.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
