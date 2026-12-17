"""Cycle 13, arm M diagnostic: B0 vs M0 (and the shared init) on controlled synthetic problems (CPU).

    python scripts/diag_c13M_synth_eval.py build              # fixed episode set (before any model is run)
    python scripts/diag_c13M_synth_eval.py eval --model B0    # per-episode metrics, resumable per chunk
    python scripts/diag_c13M_synth_eval.py report             # tables (m_eval/report.md / .json)

Episode set (fixed before comparing checkpoints; seeds 13_100_000 + i, a stream distinct from training,
which draws its episodes from SeedSequence(config seed, sample id, stream)):
- CAL_B: calendar generator exactly as in B (motif drift off), forced frequency 5T / 10T / 15T / H;
- CAL_DRIFT: the same seeds with the motif drift implemented for M (calendar_seasonal._motif_drift, its
  configured ranges tau [2, 30], rho [0.3, 1], applied with p = 1): each CAL_DRIFT episode is its CAL_B
  twin with only the shape of the primary cycle drifting (same frequency, level, trend, noise draws);
- CONTROL: calendar 10S (generator unchanged by M) and 7 non-calendar families of B's config
  (cauker, trend_seasonal, gaussian_process, autoregressive, regime_sde, complex_periodic, events_counts).
Context L in {1024, 4096}, horizon H in {48, 480, 720} (the GIFT short / medium / long horizons of the
intraday configs): 25 series per (frequency, L, H) for the calendar groups, 25 per (L, H) for 10S, 8 per
(family, L, H) for the other controls. Generator output only: no training-time augmentation, cut or
missingness (the problems are controlled).

Forecasts: the GIFT-Eval inference path (benchmarks.predictor.model_predictor: max context 4096,
symmetric averaging, full horizon), on CPU, original space. Per episode, with s = mean |y_t - y_{t-1}|
over the history only (common to every model): MAE of the median / s and mean pinball loss of the nine
quantiles / s (x2, so that it equals MAE for a point forecast). These are synthetic diagnostics, not
GIFT-Eval scores. Paired comparisons: per-episode log ratio M0 / B0, geometric mean with a bootstrap
95 % interval over episodes; drift-strength strata fixed in advance: tau in [2, 5) / [5, 12) / [12, 30],
rho < 0.65 / >= 0.65.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports/research/13_calendar_diagnostic/m_eval"
MODELS = {"B0": "runs/c11/c11_B_s0/last.pt", "M0": "runs/c13M/c13_M_s0/last.pt", "V0": "runs/c13V/c13_V_s0/last.pt",
          "init0": "runs/r09/r09_ctx2_s0_long/last.pt"}
FREQS = ["5T", "10T", "15T", "H"]
LS, HS = [1024, 4096], [48, 480, 720]
N_CAL, N_10S, N_FAM = 25, 25, 8
FAMS = ["cauker", "trend_seasonal", "gaussian_process", "autoregressive", "regime_sde", "complex_periodic",
        "events_counts"]
SEED0 = 13_100_000
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def build() -> None:
    from tsfm.data.config import load_config
    from tsfm.data.dataset import SyntheticEpisodeSource

    src = SyntheticEpisodeSource(load_config(ROOT / "configs/train_c13_M.yaml"), split="train")
    cal = src.generators["calendar_seasonal"]
    drift_cfg = dict(cal.params["motif_drift"], p=1.0)
    rows, series = [], []
    sid = 0

    def gen(params_extra: dict, fam: str):
        g = copy.copy(src.generators[fam])
        g.params = {**{k: v for k, v in g.params.items() if k != "motif_drift"}, **params_extra}
        return g

    def add(group, fam, freq, L, H, rec, seed):
        nonlocal sid
        v = np.asarray(rec.values, np.float64)
        v = v[:, 0] if v.ndim == 2 else v
        lat = rec.metadata.get("latent_parameters", {})
        rows.append({"id": sid, "group": group, "family": fam, "freq": freq, "L": L, "H": H, "seed": seed,
                     "tau": lat.get("motif_drift_tau"), "rho": lat.get("motif_drift_rho"),
                     "profile": lat.get("profile"), "kind": rec.metadata.get("kind", "")})
        series.append(v.astype(np.float32))
        sid += 1

    seed = SEED0
    for f in FREQS:
        for L in LS:
            for H in HS:
                for _ in range(N_CAL):
                    seed += 1
                    gb = gen({"frequencies": {f: 1.0}}, "calendar_seasonal")
                    gm = gen({"frequencies": {f: 1.0}, "motif_drift": drift_cfg}, "calendar_seasonal")
                    rb = gb.sample(np.random.default_rng(seed), L + H, L)
                    rm = gm.sample(np.random.default_rng(seed), L + H, L)
                    assert rb.metadata["latent_parameters"]["level"] == rm.metadata["latent_parameters"]["level"]
                    add("CAL_B", "calendar_seasonal", f, L, H, rb, seed)
                    add("CAL_DRIFT", "calendar_seasonal", f, L, H, rm, seed)
    for L in LS:
        for H in HS:
            for _ in range(N_10S):
                seed += 1
                g = gen({"frequencies": {"10S": 1.0}}, "calendar_seasonal")
                add("CONTROL", "calendar_seasonal", "10S", L, H, g.sample(np.random.default_rng(seed), L + H, L), seed)
            for fam in FAMS:
                for _ in range(N_FAM):
                    seed += 1
                    g = gen({}, fam)
                    add("CONTROL", fam, "", L, H, g.sample(np.random.default_rng(seed), L + H, L), seed)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "episodes.npz", **{f"s{r['id']}": s for r, s in zip(rows, series)})
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
    import hashlib

    h = hashlib.sha256((OUT / "episodes.npz").read_bytes()).hexdigest()
    (OUT / "episodes.sha256").write_text(f"{h}  episodes.npz\n")
    print(f"{len(rows)} episodes -> {OUT / 'episodes.npz'} (sha256 {h[:16]})")


def _scores(y_hist, y_fut, q):
    s = float(np.mean(np.abs(np.diff(y_hist))))
    s = s if s > 0 and math.isfinite(s) else float(np.mean(np.abs(y_hist)) + 1e-8)
    med = q[:, 4]
    mae = float(np.mean(np.abs(y_fut - med))) / s
    d = y_fut[:, None] - q
    pin = float(np.mean(np.maximum(LEVELS * d, (LEVELS - 1) * d))) * 2 / s
    return mae, pin, s


def evaluate(name: str, batch_size: int, limit: int | None) -> None:
    import torch

    from tsfm.benchmarks.predictor import model_predictor
    from tsfm.training.trainer import load_model

    torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "8")))
    rows = json.loads((OUT / "manifest.json").read_text())
    ep = np.load(OUT / "episodes.npz")
    model = load_model(ROOT / MODELS[name], "cpu")
    pred = model_predictor(model, "cpu", batch_size, 4096, symmetric=True, full_horizon=True)
    od = OUT / f"scores_{name}"
    od.mkdir(exist_ok=True)
    chunks: dict[tuple, list] = {}
    for r in rows[:limit] if limit else rows:
        chunks.setdefault((r["group"], r["family"], r["freq"], r["L"], r["H"]), []).append(r)
    for key, rs in chunks.items():
        f = od / ("__".join(map(str, key)) + ".json")
        if f.exists() and not limit:
            continue
        t0 = time.time()
        ctx = [ep[f"s{r['id']}"][: r["L"]].astype(np.float32) for r in rs]
        _, q = pred(ctx, rs[0]["H"], 1)
        out = []
        for r, qq in zip(rs, q):
            y = ep[f"s{r['id']}"].astype(np.float64)
            mae, pin, s = _scores(y[: r["L"]], y[r["L"]:], np.sort(qq.astype(np.float64), axis=-1))
            out.append({"id": r["id"], "mae": mae, "pinball": pin, "scale": s})
        if not limit:
            f.write_text(json.dumps(out))
        import resource

        print(f"{name} {key} n={len(rs)} {time.time() - t0:.1f} s, peak RSS "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


def report(cand: str = "M0") -> None:
    """Tables B0 vs ``cand`` (M0, or V0 for arm V -> report_V0.md / .json); the columns carry the M0
    label internally and are renamed at the end."""
    import pandas as pd

    rows = pd.DataFrame(json.loads((OUT / "manifest.json").read_text())).set_index("id")
    sc = {}
    for m in MODELS:
        d = OUT / f"scores_{m}"
        if d.exists():
            recs = [x for f in sorted(d.glob("*.json")) for x in json.loads(f.read_text())]
            sc[m] = pd.DataFrame(recs).set_index("id")
    if cand != "M0":
        sc["M0"] = sc.pop(cand)
    df = rows.join(sc["B0"][["mae", "pinball"]].add_suffix("_B0")).join(sc["M0"][["mae", "pinball"]].add_suffix("_M0"))
    if "init0" in sc:
        df = df.join(sc["init0"][["mae", "pinball"]].add_suffix("_init0"))
    df = df.dropna(subset=["mae_B0", "mae_M0"])
    rng = np.random.default_rng(0)

    def gm_ci(lr: np.ndarray) -> tuple[float, float, float]:
        lr = lr[np.isfinite(lr)]
        if lr.size == 0:
            return float("nan"), float("nan"), float("nan")
        bs = [np.mean(rng.choice(lr, lr.size)) for _ in range(2000)]
        return float(np.exp(lr.mean())), float(np.exp(np.quantile(bs, 0.025))), float(np.exp(np.quantile(bs, 0.975)))

    def line(d: pd.DataFrame, label: str) -> dict:
        out = {"set": label, "n": len(d)}
        for met in ("mae", "pinball"):
            out[f"{met} B0 (mean)"] = d[f"{met}_B0"].mean()
            out[f"{met} M0 (mean)"] = d[f"{met}_M0"].mean()
            r, lo, hi = gm_ci(np.log(d[f"{met}_M0"] / d[f"{met}_B0"]).values)
            out[f"{met} M0/B0 [95 % CI]"] = f"{r:.4f} [{lo:.4f}, {hi:.4f}]"
            out[f"{met} M0 better (share)"] = float((d[f"{met}_M0"] < d[f"{met}_B0"]).mean())
            if f"{met}_init0" in d:
                out[f"{met} B0/init0"] = gm_ci(np.log(d[f"{met}_B0"] / d[f"{met}_init0"]).values)[0]
                out[f"{met} M0/init0"] = gm_ci(np.log(d[f"{met}_M0"] / d[f"{met}_init0"]).values)[0]
        return out

    tabs: dict[str, list] = {}
    ctl = df[df.group == "CONTROL"].assign(sub=lambda x: np.where(x.freq == "10S", "calendar 10S", x.family))
    tabs["by group"] = [line(df[df.group == g], g) for g in ("CAL_B", "CAL_DRIFT", "CONTROL")]
    tabs["controls by family"] = [line(ctl[ctl["sub"] == s], s) for s in sorted(ctl["sub"].unique())]
    for g in ("CAL_B", "CAL_DRIFT"):
        d = df[df.group == g]
        tabs[f"{g} by horizon"] = [line(d[d.H == h], f"H={h}") for h in HS]
        tabs[f"{g} by context"] = [line(d[d.L == L], f"L={L}") for L in LS]
        tabs[f"{g} by frequency"] = [line(d[d.freq == f], f) for f in FREQS]
    d = df[df.group == "CAL_DRIFT"].copy()
    d["tau_bin"] = pd.cut(d.tau, [2, 5, 12, 30.0001], right=False, labels=["tau 2-5", "tau 5-12", "tau 12-30"])
    d["rho_bin"] = np.where(d.rho >= 0.65, "rho >= 0.65", "rho < 0.65")
    tabs["CAL_DRIFT by drift strength (tau)"] = [line(d[d.tau_bin == b], str(b)) for b in ["tau 2-5", "tau 5-12", "tau 12-30"]]
    tabs["CAL_DRIFT by drift strength (rho)"] = [line(d[d.rho_bin == b], b) for b in ["rho < 0.65", "rho >= 0.65"]]
    tabs["CAL_DRIFT strong drift (tau < 5, rho >= 0.65) by horizon"] = [
        line(d[(d.tau < 5) & (d.rho >= 0.65) & (d.H == h)], f"H={h}") for h in HS]
    # POST-HOC (added after the pre-registered tables were read): drift identifiable from the history,
    # i.e. the context holds >= 2 anchors (L / P >= 2 tau), the condition arm V trains on
    per = {"5T": 288, "10T": 144, "15T": 96, "H": 24}
    vis = d.L / d.freq.map(per) >= 2 * d.tau
    tabs["POST-HOC: CAL_DRIFT by visibility (>= 2 anchors in context)"] = [
        line(d[vis], ">= 2 anchors (visible)"), line(d[~vis], "< 2 anchors (hardly visible)")]
    # cost of the drift for each model: same seed, CAL_DRIFT vs its CAL_B twin
    pair = df[df.group == "CAL_DRIFT"].reset_index().merge(
        df[df.group == "CAL_B"].reset_index(), on=["seed"], suffixes=("_d", "_b"))
    twin = []
    for m in [x for x in ("B0", "M0", "init0") if f"mae_{m}" in df]:
        r, lo, hi = gm_ci(np.log(pair[f"mae_{m}_d"] / pair[f"mae_{m}_b"]).values)
        r2, lo2, hi2 = gm_ci(np.log(pair[f"pinball_{m}_d"] / pair[f"pinball_{m}_b"]).values)
        twin.append({"model": m, "n pairs": len(pair), "MAE drift / no drift": f"{r:.4f} [{lo:.4f}, {hi:.4f}]",
                     "pinball drift / no drift": f"{r2:.4f} [{lo2:.4f}, {hi2:.4f}]"})
    tabs["cost of the drift per model (CAL_DRIFT / its CAL_B twin)"] = twin

    L = ["# Cycle 13, arm M — B0 vs M0 on controlled synthetic problems (CPU)", "",
         "Generated by `scripts/diag_c13M_synth_eval.py report`. Synthetic diagnostics, **not GIFT-Eval scores**. "
         "Episode set fixed before any checkpoint was run (`m_eval/episodes.npz`, sha256 in `episodes.sha256`, "
         "manifest `manifest.json`). Same history and targets for every model. Metrics in the original space, "
         "divided by the mean absolute one-step change of the history (common to all models): MAE of the median "
         "and mean pinball loss of the nine quantiles (x2). Ratios < 1 = M0 better. init0 = the shared start "
         "checkpoint (ctx2 s0 long) of B0 and M0.", ""]
    for name, t in tabs.items():
        tt = pd.DataFrame(t)
        L += [f"## {name}", "", "| " + " | ".join(tt.columns) + " |", "|" + "---|" * len(tt.columns)]
        for _, r in tt.iterrows():
            L.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
        L.append("")
    sfx = "" if cand == "M0" else f"_{cand}"
    txt, js = "\n".join(L) + "\n", json.dumps(tabs, indent=1, default=str)
    if cand != "M0":
        txt = txt.replace("arm M — ", "").replace("M0", cand)
        js = js.replace("M0", cand)
    (OUT / f"report{sfx}.md").write_text(txt, encoding="utf-8")
    (OUT / f"report{sfx}.json").write_text(js, encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "eval", "report"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cand", default="M0", help="report: candidate compared with B0 (M0 or V0)")
    ap.add_argument("--limit", type=int, default=None, help="timing probe on the first N episodes (nothing saved)")
    a = ap.parse_args()
    if a.step == "build":
        build()
    elif a.step == "eval":
        evaluate(a.model, a.batch_size, a.limit)
    else:
        report(a.cand)


if __name__ == "__main__":
    main()
