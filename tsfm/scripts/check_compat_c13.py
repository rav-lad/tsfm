"""Cycle 13 (reports/research/13_calendar_diagnostic): is B (cycle 11) a valid control for N as-is?

    .venv/bin/python scripts/check_compat_c13.py     # training venv (numpy / scipy / yaml)

1. resolved data configs of N and B: only ``stage`` and ``univariate_generators.calendar_seasonal``
   may differ; the effective generator mix must be identical;
2. training / evaluation code unchanged since B was trained (git diff 7857d33..HEAD on src/, train.py,
   eval_gift.py, run_cycle10.sh, the config chain and pyproject.toml must be empty; CRLF of the Windows
   checkout normalized, as the Windows git sees it);
3. sha256 of the init checkpoints N will start from = those recorded for B (cycle 12 compat.log) and
   B's stored train settings (budget, optimizer, schedule).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.data.config import load_config  # noqa: E402
from tsfm.data.dataset import effective_mix  # noqa: E402

ALLOWED = ("stage", "univariate_generators.calendar_seasonal")
PATHS = ["src", "scripts/train.py", "scripts/eval_gift.py", "scripts/run_cycle10.sh", "configs/train_c10_cal25.yaml",
         "configs/train_r09_ctx2_long.yaml", "configs/train_gen_e4_base_cauker_long.yaml",
         "configs/train_gen_e4_base_cauker.yaml", "configs/train_v6.yaml", "configs/data_v1.yaml", "pyproject.toml"]
INIT_SHA = {0: "fec6dbafa1779a055f24edb37197393bbcc13a01e1695fb8d19b51cdc6723bc2",
            1: "dc64a60a64a266dcbf8d5236b4eeebf5df595f2c61dcbf983174869c789867ac"}


def flat(x, p=""):
    out = {}
    for k, v in (x or {}).items():
        if isinstance(v, dict) and not (v and all(isinstance(t, (int, float)) for t in v.values())):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


def main() -> None:
    ok = True
    b, n = load_config(ROOT / "configs/train_c10_cal25.yaml"), load_config(ROOT / "configs/train_c13_N.yaml")
    fb, fn = flat(b), flat(n)
    diff = sorted(k for k in set(fb) | set(fn) if fb.get(k) != fn.get(k))
    bad = [k for k in diff if not k.startswith(ALLOWED)]
    ok &= not bad
    print(f"1. config N vs B: {len(diff)} differing keys, unexpected: {bad or 'none'}")
    for k in diff:
        print(f"    {k}: {fb.get(k)} | {fn.get(k)}")
    same_mix = effective_mix(b["generator_mix"]) == effective_mix(n["generator_mix"])
    ok &= same_mix
    print(f"   effective generator mix identical: {same_mix}")
    d = subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", "diff", "--stat", "7857d33", "HEAD", "--", *PATHS], cwd=ROOT, capture_output=True,
                       text=True).stdout.strip()
    w = subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", "status", "--short", "--", *PATHS], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ok &= not d and not w
    print(f"2. code / config chain changed since 7857d33 (B trained from it): {d or 'no'}; uncommitted: {w or 'none'}")
    for s in (0, 1):
        rb = json.loads((ROOT / f"runs/c11/c11_B_s{s}/run.json").read_text(encoding="utf-8"))
        tc = rb["train_config"]
        p = ROOT / tc["init_from"]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        ok &= h == INIT_SHA[s] and tc["seed"] == s
        print(f"3. seed {s}: B init {tc['init_from']} sha256 {h} (cycle 12 record: {'same' if h == INIT_SHA[s] else 'DIFFERENT'}); "
              + ", ".join(f"{k}={tc[k]}" for k in ("total_episodes", "batch_size", "lr", "min_lr_ratio", "warmup_steps",
                                                    "weight_decay", "grad_clip", "loss_space", "loss_reduction"))
              + f", n_parameters={rb['n_parameters']}, total_steps={rb['total_steps']}, torch={rb['torch']}")
    print(f"B reusable as the control of N: {ok}")


if __name__ == "__main__":
    main()
