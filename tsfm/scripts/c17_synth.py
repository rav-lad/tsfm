"""Cycle 17, step 2: synthetic training data for the patchwise seasonal weight, then fit (synthetic only).

Per seed run (B0 -> split train/c17_s0, B1 -> train/c17_s1; master seed of B's data config), draw
--episodes NEW episodes of B's continuation mix (configs/train_c10_cal25.yaml) with the source's own
context / horizon / missingness distributions, before any filtering. Cadence: calendar_seasonal
episodes carry their observable sampling cadence (``kind`` = "<freq>:<profile>"); every other family
gets an exogenous cadence drawn BEFORE the episode is generated, uniform (frozen law) over the
frequencies the calendar generator supports, from an independent stream. The true period is never read.
Aperiodic episodes stay in (the selector rejects them, they keep B exactly and carry no gradient).

Each (H, cadence) group runs as dev does: x = last <= 4096 context points, q = raw symmetrized B
quantiles (64-query full-horizon forward), then the unchanged local selector (probe_tsfm_b.probe with
c16_probe.make_fn), template S, historical gains (no extra B pass), z = cycle17.features(...),
synthetic_batch(z, q[:,:,4], S, target, scale) with scale = B's positive context std incl. its floor.
Then cycle17.fit_synthetic(..., source="synthetic"): final weights after 8 epochs.

No dev / GIFT data is opened here. Output: runs/c17/synth_<run>.json (stats), runs/c17/weights_<run>.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))
import cycle17  # noqa: E402
from c16_probe import MAX_CONTEXT, left_pad, make_fn  # noqa: E402
from c17_dev import historical_gains, recording  # noqa: E402
from probe_tsfm_b import _template, calendar_lags, probe  # noqa: E402
from tsfm.data.dataset import SyntheticEpisodeSource, load_config  # noqa: E402
from tsfm.data.generators.calendar_seasonal import FREQUENCIES  # noqa: E402
from tsfm.data.normalizers import RobustScaler  # noqa: E402
from tsfm.data.rng import sample_rng  # noqa: E402

CADENCES = tuple(FREQUENCIES)  # 10S 5T 10T 15T 30T H D W M
CADENCE_STREAM = 999  # far from the episode streams (0-4, +16 per attempt)


def b_scale(context: np.ndarray) -> float:
    """B's effective context scale in original units: RobustScaler (median/MAD, std and 1.0
    fallbacks) on the last 4096 points, times the in-model std of the scaled history (floor -> 1)."""
    from tsfm.benchmarks.predictor import context_episode

    ep = context_episode(context, 1, MAX_CONTEXT)
    loc, s1, _ = RobustScaler().stats(ep)
    h = ep.values[0, : ep.context_length][ep.observed_mask[0, : ep.context_length]].astype(np.float64)
    z = ((h - loc[0]) / s1[0]).astype(np.float32)
    s2 = float(np.sqrt(np.mean((z - z.mean()) ** 2))) if z.size else 0.0
    s2 = 1.0 if s2 < 1e-6 else s2
    return float(s1[0] * s2)


_SRC = {}


def _init_worker(split: str) -> None:
    _SRC["split"] = split
    _SRC["src"] = SyntheticEpisodeSource(load_config(str(ROOT / "configs" / "train_c10_cal25.yaml")), split=split)


def _draw(ids) -> list:
    src, split = _SRC["src"], _SRC["split"]
    out = []
    for i in ids:
        u = sample_rng(src.seed, split, i, CADENCE_STREAM)  # drawn before the episode, every family
        exo = CADENCES[int(u.integers(len(CADENCES)))]
        ep = src.episode(i)
        fam = ep.meta["family"]
        cad = ep.meta["kind"].split(":")[0] if fam == "calendar_seasonal" else exo
        if cad not in CADENCES:
            raise AssertionError(f"unexpected cadence {cad}")
        L, H = ep.context_length, ep.prediction_length
        ctx = np.where(ep.observed_mask[0, :L], ep.values[0, :L], np.nan).astype(np.float32)
        fut = np.where(ep.loss_mask[0], ep.values[0, L:L + H], np.nan).astype(np.float64)
        out.append((i, fam, cad, ctx, fut))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("B0", "B1"), required=True)
    ap.add_argument("--episodes", type=int, default=65536)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    seed = int(a.run[1])
    split = f"train/c17_s{seed}"
    t0, c0 = time.perf_counter(), time.process_time()
    groups: dict[tuple[int, str], list] = defaultdict(list)
    fam_n = defaultdict(int)
    chunks = [range(k, min(k + 1024, a.episodes)) for k in range(0, a.episodes, 1024)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers, initializer=_init_worker, initargs=(split,)) as pool:
        for part in pool.imap(_draw, chunks):
            for i, fam, cad, ctx, fut in part:
                groups[(len(fut), cad)].append((i, fam, ctx, fut))
                fam_n[fam] += 1
    t_gen = time.perf_counter() - t0
    print(f"{a.episodes} episodes generated in {t_gen:.0f}s, {len(groups)} (H, cadence) groups", flush=True)

    fn, calls, batch = make_fn(a.run, a.device)
    slots: list[list[np.ndarray]] = [[], [], [], []]
    act_fam = defaultdict(int)
    miss_steps = miss_tot = 0
    n_active = 0
    checked = False
    for (H, cad), items in sorted(groups.items()):
        lags = tuple(int(p) for p in calendar_lags(cad))
        for s in range(0, len(items), a.rows):
            part = items[s:s + a.rows]
            contexts = [c for _, _, c, _ in part]
            y = np.stack([f for _, _, _, f in part])
            x, pad = left_pad(contexts)
            batch["x"], batch["pad"] = x, pad
            q = raw_quantiles(a.run, contexts, H, a.device)
            rec, log = recording(fn)
            res, audit = probe(x, q, lags, predict_median=rec) if lags else (None, {"lag": np.zeros(len(x), np.int64),
                                                                                 "eligible": np.zeros(len(x), bool)})
            lag, el = audit["lag"], audit["eligible"]
            S = np.full((len(x), H), np.nan)
            for p in np.unique(lag[lag > 0]):
                ids = np.flatnonzero(lag == p)
                S[ids] = _template(x[ids], H, int(p))
            gains = historical_gains(x, H, lag, el, log)
            span = x.shape[1] - pad
            z = cycle17.features(q, S, gains, lag, span)
            if res is not None:  # C16 of the local probe == cycle17.predict without weights
                np.testing.assert_allclose(cycle17.predict(q, S, z), res["seasonal"], rtol=0,
                                           atol=1e-9 * (1 + np.abs(q).max()))
            if not checked and (lag > 0).any():  # forecasts do not depend on future labels
                w0 = cycle17._init(seed)
                f1 = cycle17.predict(q, S, z, w0)
                y2 = y + np.random.default_rng(0).normal(size=y.shape) * 1e3
                z2 = cycle17.features(q, S, gains, lag, span)
                np.testing.assert_array_equal(z, z2)
                np.testing.assert_array_equal(f1, cycle17.predict(q, S, z2, w0))
                d1 = cycle17.synthetic_batch(z, q[:, :, 4], S, y, np.ones(len(x)))
                d2 = cycle17.synthetic_batch(z, q[:, :, 4], S, y2, np.ones(len(x)))
                np.testing.assert_array_equal(d1[0], d2[0])
                checked = True
            scale = np.array([b_scale(c) for c in contexts])
            out = cycle17.synthetic_batch(z, q[:, :, 4], S, y, scale)
            for k in range(4):
                slots[k].append(out[k])
            on = lag > 0
            n_active += int(on.sum())
            for (_, fam, _, _), o in zip(part, on):
                act_fam[fam] += int(o)
            miss_steps += int(np.isnan(S[on]).sum())
            miss_tot += int(on.sum()) * H
        print(f"H {H:<5} {cad:<4} n {len(items):<6} done "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    data = tuple(np.concatenate(v) for v in slots)
    t_fit = time.perf_counter()
    weights = cycle17.fit_synthetic(data, seed, source="synthetic")
    t_fit = time.perf_counter() - t_fit
    out_dir = ROOT / "runs" / "c17"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"weights_{a.run}.npz", *weights)
    stats = {"run": a.run, "split": split, "episodes": a.episodes, "patches": int(len(data[0])),
             "episodes_active": n_active, "share_active": n_active / a.episodes,
             "by_family": {f: {"n": fam_n[f], "active": act_fam[f], "share_active": act_fam[f] / fam_n[f]}
                           for f in sorted(fam_n)},
             "share_missing_phase_on_active_steps": miss_steps / max(miss_tot, 1),
             "invariance_check_done": checked, "fn_calls": calls,
             "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
             "generation_s": t_gen, "fit_s": t_fit,
             "train_loss_init": float(cycle17._loss_grad(cycle17._init(seed), *(v.astype(float) for v in data))[0]),
             "train_loss_final": float(cycle17._loss_grad(weights, *(v.astype(float) for v in data))[0])}
    (out_dir / f"synth_{a.run}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1), flush=True)


_PRED = {}


def raw_quantiles(run: str, contexts, h: int, device: str) -> np.ndarray:
    """Raw symmetrized B quantiles [n, h, 9] in original units (same predictor as dev's saved preds)."""
    if run not in _PRED:
        import torch

        from tsfm.benchmarks.predictor import model_predictor
        from tsfm.training.trainer import load_model

        from c16_probe import CKPT
        torch.set_grad_enabled(False)
        model = load_model(str(ROOT / CKPT[run]), device)
        _PRED[run] = model_predictor(model, device, 256, MAX_CONTEXT, symmetric=True, full_horizon=True)
    _, q = _PRED[run](list(contexts), h, 1)
    q = np.asarray(q, np.float64)
    return q


if __name__ == "__main__":
    main()
