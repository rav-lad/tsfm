"""Cycle 15: CPU cost of B + auxiliary fusion vs the number of auxiliary channels (forward, no grad).
Batch of 32 targets, context 4096, horizon 1024 (full horizon), aux_length 1024, symmetric averaging
not included (it doubles every row alike).

    python scripts/c15_cost.py   # -> reports/research/15_covariates/cost.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.benchmarks.aux_eval import aux_episode  # noqa: E402
from tsfm.data import collate_episodes  # noqa: E402
from tsfm.models.aux_fusion import AuxForecaster  # noqa: E402
from tsfm.training import split_batch, to_torch  # noqa: E402
from tsfm.training.trainer import load_model  # noqa: E402

torch.set_num_threads(8)
m = AuxForecaster(load_model(ROOT / "runs/c11/c11_B_s0/last.pt")).eval()
torch.nn.init.normal_(m.fusion.out.weight, std=0.02)
rng = np.random.default_rng(0)
res = {}
for A in (0, 1, 2, 4, 8, 16):
    eps = [aux_episode(np.cumsum(rng.standard_normal(4096)), np.cumsum(rng.standard_normal((A, 4096)), 1), 48, 4096) for _ in range(32)]
    x, _ = split_batch(to_torch(collate_episodes(eps, pad_to_multiple=32)))
    with torch.no_grad():
        m(**x, horizon=1024)
        ts = []
        for _ in range(3):
            t = time.perf_counter(); m(**x, horizon=1024); ts.append(time.perf_counter() - t)
    res[A] = min(ts)
    print(A, f"{res[A]:.3f}s", f"x{res[A] / res[0]:.2f}", flush=True)
(ROOT / "reports/research/15_covariates/cost.json").write_text(json.dumps({"seconds_per_32_targets": res, "ratio_to_B": {k: v / res[0] for k, v in res.items()}}, indent=1))
