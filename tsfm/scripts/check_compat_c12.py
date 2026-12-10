"""Cycle 12 (reports/research/12_substitutions): can T (cycle 10) and B (cycle 11) be reused as-is?

    python3 scripts/check_compat_c12.py      # from tsfm/, standard library only

Compares the stored ``run.json`` of T0 / T1 / B0 / B1 key by key (train, model and resolved data
config, parameter count, steps, device, torch) and prints the sha256 of the init checkpoints that
D and E will start from. Only ``generator_mix``, ``stage``, ``data_config`` path, its hash and
``run_dir`` may differ between arms of the same seed; only seed / init / run_dir between seeds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"T0": "runs/c10/c10_T_s0", "T1": "runs/c10/c10_T_s1", "B0": "runs/c11/c11_B_s0", "B1": "runs/c11/c11_B_s1"}
ARM_OK = ("data_config.generator_mix.", "data_config.stage", "data_config_sha256", "train_config.data_config",
          "train_config.run_dir")
SEED_OK = ("train_config.init_from", "train_config.run_dir", "train_config.seed")


def flat(x, p=""):
    out = {}
    for k, v in x.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


def main() -> None:
    d = {k: flat(json.loads((ROOT / v / "run.json").read_text(encoding="utf-8"))) for k, v in RUNS.items()}
    ok = True
    for a, b, allowed in [("T0", "B0", ARM_OK), ("T1", "B1", ARM_OK), ("T0", "T1", SEED_OK), ("B0", "B1", SEED_OK)]:
        diff = sorted(k for k in set(d[a]) | set(d[b]) if d[a].get(k) != d[b].get(k))
        bad = [k for k in diff if not k.startswith(allowed)]
        ok &= not bad
        print(f"{a} vs {b}: {len(diff)} differing keys, unexpected: {bad or 'none'}")
        for k in diff:
            print(f"    {k}: {d[a].get(k)} | {d[b].get(k)}")
    for s in (0, 1):
        assert d[f"T{s}"]["train_config.init_from"] == d[f"B{s}"]["train_config.init_from"]
        p = ROOT / d[f"T{s}"]["train_config.init_from"]
        print(f"seed {s} init {p.relative_to(ROOT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    keys = ["train_config.total_episodes", "train_config.batch_size", "train_config.lr", "train_config.min_lr_ratio",
            "train_config.warmup_steps", "train_config.weight_decay", "train_config.grad_clip", "train_config.loss_space",
            "train_config.loss_reduction", "n_parameters", "total_steps", "torch"]
    print("shared settings: " + ", ".join(f"{k.split('.')[-1]}={d['T0'][k]}" for k in keys))
    print(f"T / B reusable as controls: {ok}")


if __name__ == "__main__":
    main()
