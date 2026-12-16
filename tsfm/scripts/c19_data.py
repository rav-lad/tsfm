"""Cycle 19 synthetic batches, NumPy only (safe in spawned workers; torch is never imported here).

Batch k of split S = episodes k*64 .. k*64+63 of SyntheticEpisodeSource(train_c10_cal25.yaml, S), with the
per-batch context bucket of the training loader (batch_context_bucket), collated exactly as in training
(collate_episodes, RobustScaler, pad_to_multiple 32).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BATCH = 64
_SRC: dict = {}


def init(split: str) -> None:
    import os

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    from tsfm.data.dataset import SyntheticEpisodeSource, load_config

    _SRC["src"] = SyntheticEpisodeSource(load_config(str(ROOT / "configs" / "train_c10_cal25.yaml")), split=split)


def batch(k: int):
    from tsfm.data.collate import collate_episodes
    from tsfm.data.dataset import batch_context_bucket

    src = _SRC["src"]
    bucket = batch_context_bucket(src, k)
    eps = [src.episode(i, context_bucket=bucket) for i in range(k * BATCH, (k + 1) * BATCH)]
    fams = [e.meta["family"] for e in eps]
    return k, collate_episodes(eps, pad_to_multiple=32), fams
