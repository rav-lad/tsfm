"""Cycle 15: train the auxiliary fusion (``tsfm.models.aux_fusion``) on top of a frozen B checkpoint, on
synthetic multivariate episodes (``configs/train_c15_aux.yaml``). Only the fusion is trained; B's
weights never change (checked at the end against the checkpoint). Resumable (preemptible VM): the
state is saved to ``<run>/last.pt`` every ``--save-every`` steps and reloaded at start.

    python scripts/train_aux.py --base runs/c11/c11_B_s0/last.pt --run runs/c15/F_s0 --seed 0 \
        --episodes 100000 --batch 64 --workers 44

Loss: B's (pinball in the model space, mean per series), on the TARGET channels. Optimizer: AdamW
lr 1e-3 (fusion only), 100 warm-up steps, cosine to 10 %, grad clip 1.0. Writes ``fusion.pt``
(fusion weights + AuxConfig + base path + base sha256) and ``train.log``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.data import load_config  # noqa: E402
from tsfm.models.aux_fusion import AuxConfig, AuxForecaster  # noqa: E402
from tsfm.training import split_batch, to_torch  # noqa: E402
from tsfm.training.loader import make_train_loader  # noqa: E402
from tsfm.training.losses import masked_pinball  # noqa: E402
from tsfm.training.trainer import load_model, resolve_device  # noqa: E402


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/train_c15_aux.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-minutes", type=float, default=float("inf"), help="stop (and save) after this wall time")
    a = ap.parse_args()
    dev = resolve_device(a.device)
    run = ROOT / a.run
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    base_path = ROOT / a.base
    base = load_model(base_path, dev)
    ref_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    model = AuxForecaster(base, AuxConfig()).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    total = a.episodes // a.batch
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    step = 0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.fusion.load_state_dict(ck["fusion"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    cfg = load_config(ROOT / a.config)
    cfg["seed"] = int(cfg["seed"]) + 1000 * (a.seed + 1)  # own stream per seed, disjoint from B's
    log = open(run / "train.log", "a", encoding="utf-8")
    print(f"device {dev} | {model.num_parameters()} | steps {step} -> {total} | batch {a.batch} | workers {a.workers}",
          file=log, flush=True)

    def save(name: str) -> None:
        tmp = run / (name + ".tmp")
        torch.save({"fusion": model.fusion.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step}, tmp)
        tmp.replace(run / name)

    if step < total:
        loader = make_train_loader(cfg, a.batch, a.workers, start_batch=step, num_batches=total - step)
        model.train()
        t0, tw, acc, n = time.time(), time.time(), 0.0, 0
        for batch in loader:
            inputs, labels = split_batch(to_torch(batch, dev))
            out = model(**inputs)
            y, mask = labels["target_future"], labels["loss_mask"]
            if "quantiles_model" not in out:  # no auxiliary channel in the whole batch: nothing to learn
                step += 1
                sched.step()
                continue
            q, (B, C, H) = out["quantiles_model"], y.shape
            loc, scale = out["space_loc"].reshape(-1), out["space_scale"].reshape(-1)
            y = model.to_model_space(y.reshape(B * C, H), loc, scale).reshape(B, C, H)
            loss = masked_pinball(q.float(), y, mask, model.quantile_levels, per_series=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            sched.step()
            step += 1
            acc, n = acc + float(loss), n + 1
            if step % 50 == 0:
                dt = time.time() - tw
                print(f"step {step}/{total} | loss {acc / max(n, 1):.4f} | {50 * a.batch / dt:.0f} ep/s | "
                      f"lr {sched.get_last_lr()[0]:.2e} | {(time.time() - t0) / 60:.1f} min", file=log, flush=True)
                tw, acc, n = time.time(), 0.0, 0
            if step % a.save_every == 0:
                save("last.pt")
            if (time.time() - t0) / 60 > a.max_minutes:
                print(f"stopped by --max-minutes at step {step}", file=log, flush=True)
                break
        save("last.pt")
    unchanged = all(torch.equal(v, base.state_dict()[k]) for k, v in ref_state.items())
    if not unchanged:
        raise SystemExit("B's weights changed during training")
    torch.save({"fusion": model.fusion.state_dict(), "aux_config": model.config_dict(), "base": a.base,
                "base_sha256": sha256(base_path), "steps": step, "episodes": step * a.batch, "config": a.config,
                "seed": a.seed}, run / "fusion.pt")
    print(json.dumps({"steps": step, "total": total, "base_unchanged": unchanged}), file=log, flush=True)
    print(f"done: {step} steps, base unchanged {unchanged}")


if __name__ == "__main__":
    main()
