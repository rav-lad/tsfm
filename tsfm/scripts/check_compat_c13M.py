"""Cycle 13, arm M (PLAN_M.md): is B (cycle 11) a valid control for M as-is?

    python scripts/check_compat_c13M.py [--batches 60]     # training venv, from tsfm/

1. resolved data configs of M and B: only ``stage`` and ``univariate_generators.calendar_seasonal``
   differ; the effective generator mix is identical;
2. the only change since 7857d33 (the code B was trained from) in the training / evaluation code and
   the config chain is src/tsfm/data/generators/calendar_seasonal.py (the motif drift, off by default);
3. B's training stream is bit-identical with B's code and with the current code: the episodes of the
   first ``--batches`` training batches of configs/train_c10_cal25.yaml (values + masks, per-batch
   context bucket) are generated in a temporary git worktree at 7857d33 and in the working tree and
   their hashes compared;
4. init checkpoints and B's stored train settings (as check_compat_c13.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import check_compat_c13 as C  # noqa: E402
from tsfm.data.config import load_config  # noqa: E402
from tsfm.data.dataset import effective_mix  # noqa: E402

CHANGED = "src/tsfm/data/generators/calendar_seasonal.py"
HASHER = r'''
import sys, hashlib, numpy as np
sys.path.insert(0, sys.argv[1])
from tsfm.data.config import load_config
from tsfm.data.dataset import SyntheticEpisodeSource, batch_context_bucket
src = SyntheticEpisodeSource(load_config(sys.argv[2]), split="train")
h = hashlib.sha256()
for k in range(int(sys.argv[3])):
    b = batch_context_bucket(src, k)
    for i in range(k * 64, (k + 1) * 64):
        ep = src.episode(i, context_bucket=b)
        h.update(np.ascontiguousarray(ep.values).tobytes() + np.ascontiguousarray(ep.observed_mask).tobytes())
print(h.hexdigest())
'''


def git(*a: str) -> str:
    return subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", *a], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=60)
    a = ap.parse_args()
    ok = True
    b, m = load_config(ROOT / "configs/train_c10_cal25.yaml"), load_config(ROOT / "configs/train_c13_M.yaml")
    fb, fm = C.flat(b), C.flat(m)
    diff = sorted(k for k in set(fb) | set(fm) if fb.get(k) != fm.get(k))
    bad = [k for k in diff if not k.startswith(C.ALLOWED)]
    same_mix = effective_mix(b["generator_mix"]) == effective_mix(m["generator_mix"])
    ok &= not bad and same_mix
    print(f"1. config M vs B: {len(diff)} differing keys, unexpected: {bad or 'none'}; effective mix identical: {same_mix}")
    for k in diff:
        print(f"    {k}: {fb.get(k)} | {fm.get(k)}")
    changed = set(git("diff", "--name-only", "--relative", "7857d33", "--", *C.PATHS).split())
    changed |= {l.split(maxsplit=1)[1] for l in git("status", "--porcelain", "--", *C.PATHS).splitlines() if l.strip()}
    pre = git("rev-parse", "--show-prefix")  # porcelain paths are relative to the repository root
    changed = {c[len(pre):] if pre and c.startswith(pre) else c for c in changed}
    ok &= changed <= {CHANGED}
    print(f"2. changed since 7857d33 (code + config chain, committed or not): {sorted(changed) or 'none'} "
          f"(allowed: {CHANGED})")
    with tempfile.TemporaryDirectory() as td:
        wt = Path(td) / "b_code"
        top = Path(git("rev-parse", "--show-toplevel"))
        git("worktree", "add", "--detach", str(wt), "7857d33")
        try:
            sub = wt / ROOT.relative_to(top) / "src"
            cfg = str(ROOT / "configs/train_c10_cal25.yaml")
            run = lambda s: subprocess.run([sys.executable, "-c", HASHER, s, cfg, str(a.batches)], capture_output=True,
                                           text=True, check=True).stdout.strip()
            h_old, h_new = run(str(sub)), run(str(ROOT / "src"))
        finally:
            git("worktree", "remove", "--force", str(wt))
    same = h_old == h_new
    ok &= same
    print(f"3. B training stream, {a.batches} batches x 64 episodes: code 7857d33 {h_old[:16]} | current {h_new[:16]} "
          f"-> {'identical' if same else 'DIFFERENT'}")
    for s in (0, 1):
        rb = json.loads((ROOT / f"runs/c11/c11_B_s{s}/run.json").read_text(encoding="utf-8"))
        tc = rb["train_config"]
        h = hashlib.sha256((ROOT / tc["init_from"]).read_bytes()).hexdigest()
        ok &= h == C.INIT_SHA[s] and tc["seed"] == s
        print(f"4. seed {s}: B init {tc['init_from']} sha256 {h[:16]}... ({'same' if h == C.INIT_SHA[s] else 'DIFFERENT'}); "
              f"total_episodes={tc['total_episodes']}, batch_size={tc['batch_size']}, lr={tc['lr']}")
    print(f"B reusable as the control of M: {ok}")


if __name__ == "__main__":
    main()
