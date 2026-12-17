"""Cycle 13 arm M diagnostic, POST-HOC addition (after the pre-registered tables were read): width and
coverage of the 10-90 % interval of B0 / M0 / init0 on the calendar groups of the fixed episode set
(m_eval/episodes.npz), same inference path as diag_c13M_synth_eval.py. Descriptive only.

    python scripts/diag_c13M_width.py [MODEL ...]  -> m_eval/width.json / width.md (all MODELS by default;
                                                      named models are recomputed, the others kept)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_c13M_synth_eval import MODELS, OUT, ROOT  # noqa: E402


def main():
    import torch
    from tsfm.benchmarks.predictor import model_predictor
    from tsfm.training.trainer import load_model
    torch.set_num_threads(8)
    rows = [r for r in json.loads((OUT / "manifest.json").read_text()) if r["group"] in ("CAL_B", "CAL_DRIFT")]
    ep = np.load(OUT / "episodes.npz")
    names = sys.argv[1:] or list(MODELS)
    res = json.loads((OUT / "width.json").read_text()) if sys.argv[1:] and (OUT / "width.json").exists() else {}
    for name in names:
        pred = model_predictor(load_model(ROOT / MODELS[name], "cpu"), "cpu", 32, 4096, symmetric=True, full_horizon=True)
        chunks = {}
        for r in rows:
            chunks.setdefault((r["group"], r["freq"], r["L"], r["H"]), []).append(r)
        acc = {}
        for (g, f, L, H), rs in chunks.items():
            _, q = pred([ep[f"s{r['id']}"][:L].astype(np.float32) for r in rs], H, 1)
            for r, qq in zip(rs, q):
                y = ep[f"s{r['id']}"].astype(np.float64)
                s = float(np.mean(np.abs(np.diff(y[:L]))))
                qq = np.sort(qq.astype(np.float64), -1)
                fut = y[L:]
                a = acc.setdefault(g, {"width": [], "cover": [], "below_q10": [], "above_q90": []})
                a["width"].append(float(np.mean(qq[:, 8] - qq[:, 0]) / s))
                a["cover"].append(float(np.mean((fut >= qq[:, 0]) & (fut <= qq[:, 8]))))
                a["below_q10"].append(float(np.mean(fut < qq[:, 0])))
                a["above_q90"].append(float(np.mean(fut > qq[:, 8])))
        res[name] = {g: {"width_gmean": float(np.exp(np.mean(np.log(v["width"])))),
                         "coverage_10_90": float(np.mean(v["cover"])), "below_q10": float(np.mean(v["below_q10"])),
                         "above_q90": float(np.mean(v["above_q90"])), "n": len(v["width"])} for g, v in acc.items()}
    (OUT / "width.json").write_text(json.dumps(res, indent=1))
    L = ["# POST-HOC: 10-90 % interval width (/ mean |diff| of history, geometric mean) and coverage (nominal 0.80)", "",
         "| model | group | n | width | coverage | below q10 | above q90 |", "|---|---|---|---|---|---|---|"]
    for m, d in res.items():
        for g, v in d.items():
            L.append(f"| {m} | {g} | {v['n']} | {v['width_gmean']:.3f} | {v['coverage_10_90']:.3f} | {v['below_q10']:.3f} | {v['above_q90']:.3f} |")
    (OUT / "width.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
