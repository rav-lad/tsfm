"""Training loop of the patch forecaster.

- Loss: pinball over the 9 quantile levels, in the model's own normalized space,
  averaged per series first (``loss_reduction: series``) so a 1024-step horizon
  weighs as much as a 24-step one.
- Data: infinite on-the-fly stream; ``step`` = batch index, so resuming is
  ``start_batch = step`` and reproduces the exact remaining stream.
- AdamW (no weight decay on norms / biases), linear warmup + cosine decay,
  gradient clipping, fp32 (bf16 autocast broke level anchoring, see reports/EXPERIMENTS.md).
- Logs (``metrics.jsonl``): loss, lr, grad norm, episodes/s and the fraction of
  wall time spent waiting for the DataLoader (the number that says whether
  on-the-fly generation is free).
- A step with a non-finite gradient is skipped (counted in ``skipped_steps``);
  ``MAX_CONSECUTIVE_SKIPS`` in a row abort the run with ``crash.pt``.
- Periodic evaluation on frozen suites, ``last.pt`` / ``best.pt`` checkpoints.
- ``init_from``: post-training stage (weights only, new optimizer and schedule).
- Dense models (``dense_weight`` > 0 in the model config): that weight x the auxiliary
  next-patch MAE (``out["dense_loss"]``) added to the forecast loss.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from tsfm.data import load_config
from tsfm.data.config import config_hash
from tsfm.models import MODEL_PRESETS, ModelConfig, build_model, config_from_dict

from .evaluate import evaluate_suite
from .loader import make_train_loader, split_batch, to_torch
from .losses import masked_pinball
from tsfm.models.forecaster import ASINH_CLAMP

MAX_CONSECUTIVE_SKIPS = 20  # non-finite steps in a row before giving up


@dataclass
class TrainConfig:
    model: str = "tsfm"  # architecture preset, see tsfm.models.MODEL_PRESETS
    data_config: str = "configs/train_v6.yaml"
    run_dir: str = "runs/tsfm"
    total_episodes: int | None = None  # default: curriculum.total_episodes of the data config
    batch_size: int = 64
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    num_workers: int = 8
    device: str = "auto"
    seed: int = 0
    log_every: int = 50
    eval_every: int = 1000
    eval_max_batches: int | None = 20  # periodic eval on the first 20 x 64 episodes
    stop_after_steps: int | None = None  # end this session early (preemptible VM); resume later
    stop_after_hours: float | None = None  # same, by wall time (checkpoint at the step it is reached)
    val_root: str = "data/holdouts/holdout_v1"
    val_suites: list[str] = field(default_factory=lambda: ["val_id"])
    best_metric_suite: str = "val_id"
    loss_reduction: str = "series"  # series (mean per series first, then over series) | position
    init_from: str | None = None  # start from these weights (same model config), new optimizer / schedule
    # pinball space for re-normalizing models: "model" = after the model's transform (asinh for
    # *_asinh); "affine" = after its affine step only, i.e. sinh of the model-space quantiles against
    # (y - loc) / scale: errors on large deviations are not compressed (cycle-10 objective test C)
    loss_space: str = "model"


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Rebuild the model of a ``last.pt`` / ``best.pt`` checkpoint (eval mode)."""
    ckpt = torch.load(checkpoint, map_location=device)
    model = build_model(config_from_dict(ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def lr_factor(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


class Trainer:
    def __init__(self, cfg: TrainConfig, model_cfg: ModelConfig | None = None, resume: bool = False) -> None:
        self.cfg = cfg
        self.run_dir = Path(cfg.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_device(cfg.device)
        self.data_config = load_config(cfg.data_config)
        total = cfg.total_episodes or self.data_config["curriculum"]["total_episodes"]
        self.total_steps = int(total) // cfg.batch_size

        torch.manual_seed(cfg.seed)
        if model_cfg is None and cfg.model not in MODEL_PRESETS:
            raise ValueError(f"unknown model preset {cfg.model!r}: {sorted(MODEL_PRESETS)}")
        self.model_cfg = model_cfg or MODEL_PRESETS[cfg.model]
        if cfg.loss_space not in ("model", "affine"):
            raise ValueError(f"unknown loss_space {cfg.loss_space!r}: model | affine")
        if cfg.loss_reduction not in ("position", "series"):
            raise ValueError(f"unknown loss_reduction {cfg.loss_reduction!r}: position | series")
        self.model = build_model(self.model_cfg).to(self.device)
        self.loss_parts: dict[str, torch.Tensor] = {}
        self.opt = make_optimizer(self.model, cfg.lr, cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, cfg.warmup_steps, self.total_steps, cfg.min_lr_ratio)
        )
        self.step = 0
        self.skipped_steps = 0
        self.best = math.inf
        self.eval_cache: dict[str, Any] = {}
        if resume and (self.run_dir / "last.pt").exists():
            self._load(self.run_dir / "last.pt")
        else:
            if not resume:
                (self.run_dir / "metrics.jsonl").unlink(missing_ok=True)
            if cfg.init_from:  # post-training stage: weights only
                ckpt = torch.load(cfg.init_from, map_location=self.device)
                if config_from_dict(ckpt["model_config"]) != self.model_cfg:
                    raise ValueError(f"{cfg.init_from}: model config differs from preset {cfg.model!r}")
                self.model.load_state_dict(ckpt["model"])
                print(f"initialized from {cfg.init_from} (step {ckpt.get('step')})")
        self._write_run_info()

    # ------------------------------------------------------------------ io
    def _write_run_info(self) -> None:
        info = {
            "train_config": asdict(self.cfg),
            "model_config": asdict(self.model_cfg),
            "data_config": self.data_config,
            "data_config_sha256": config_hash(self.data_config),
            "n_parameters": self.model.num_parameters(),
            "total_steps": self.total_steps,
            "device": str(self.device),
            "torch": torch.__version__,
        }
        (self.run_dir / "run.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    def _log(self, record: dict[str, Any]) -> None:
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save(self, name: str) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(),
                "step": self.step,
                "best": self.best,
                "model_config": asdict(self.model_cfg),
                "train_config": asdict(self.cfg),
            },
            self.run_dir / name,
        )

    def _load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["optimizer"])
        self.sched.load_state_dict(ckpt["scheduler"])
        self.step, self.best = ckpt["step"], ckpt["best"]
        print(f"resumed from {path} at step {self.step}")

    # ------------------------------------------------------------------ loop
    def loss(self, out: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]) -> torch.Tensor:
        y, mask = labels["target_future"], labels["loss_mask"]
        q = out["quantiles"]
        if "quantiles_model" in out:  # the model re-normalizes: pinball loss in its own space
            q, (B, C, H) = out["quantiles_model"], y.shape
            loc, scale = out["space_loc"].reshape(-1), out["space_scale"].reshape(-1)
            if self.cfg.loss_space == "affine" and getattr(self.model, "norm_asinh", False):
                q = torch.sinh(q.float().clamp(-ASINH_CLAMP, ASINH_CLAMP))
                y = ((y.reshape(B * C, H) - loc[:, None]) / scale[:, None]).reshape(B, C, H)
            else:
                y = self.model.to_model_space(y.reshape(B * C, H), loc, scale).reshape(B, C, H)
        loss = masked_pinball(q.float(), y, mask, self.model.quantile_levels,
                              per_series=self.cfg.loss_reduction == "series")
        if "dense_loss" in out:  # auxiliary next-patch supervision (model config dense_weight)
            dense = out["dense_loss"]
            self.loss_parts = {"pinball": loss.detach(), "dense": dense.detach()}
            loss = loss + self.model.cfg.dense_weight * dense
        return loss

    def evaluate(self, suites: list[str], max_batches: int | None) -> dict[str, dict[str, Any]]:
        out = {}
        for name in suites:
            res = evaluate_suite(self.model, Path(self.cfg.val_root) / name, self.device,
                                 self.cfg.batch_size, max_batches, self.eval_cache)
            out[name] = res
            self._log({"step": self.step, "eval": name, **{k: v for k, v in res.items() if k != "by_family"}})
            print(f"  eval {name:<16} MASE model {res['mase_model']:.3f} | seasonal naive "
                  f"{res['mase_seasonal_naive']:.3f} | best baseline {res['mase_best']:.3f} | "
                  f"win rate {res['win_rate_vs_best']:.0%}"
                  + (f" | SQL {res['sql_model']:.3f} | coverage {res['coverage']:.0%}"
                     f" (nominal {res['coverage_nominal']:.0%})" if "sql_model" in res else ""))
        return out

    def _periodic_eval(self) -> None:
        if not self.cfg.val_suites:
            return
        res = self.evaluate(self.cfg.val_suites, self.cfg.eval_max_batches)
        score = res.get(self.cfg.best_metric_suite, {}).get("mase_model")
        if score is not None and score < self.best:
            self.best = score
            self.save("best.pt")

    def train(self) -> None:
        cfg = self.cfg
        if self.step >= self.total_steps:
            print("nothing to do: training already finished")
            return
        loader = make_train_loader(cfg.data_config, cfg.batch_size, cfg.num_workers,
                                   start_batch=self.step, num_batches=self.total_steps - self.step)
        stop_at = self.total_steps
        if cfg.stop_after_steps is not None:
            stop_at = min(stop_at, self.step + cfg.stop_after_steps)
        deadline = time.time() + cfg.stop_after_hours * 3600 if cfg.stop_after_hours is not None else math.inf
        print(f"device {self.device} | {self.model.num_parameters():,} params | "
              f"steps {self.step} -> {self.total_steps} | batch {cfg.batch_size} | workers {cfg.num_workers}")

        self.model.train()
        it = iter(loader)
        win_t0, win_wait, win_steps, win_skips = time.perf_counter(), 0.0, 0, 0
        consecutive_skips = 0
        loss_sum = torch.zeros((), device=self.device)
        grad_sum = torch.zeros((), device=self.device)
        parts_sum: dict[str, torch.Tensor] = {}
        while self.step < stop_at:
            t_wait = time.perf_counter()
            batch = next(it)
            win_wait += time.perf_counter() - t_wait

            inputs, labels = split_batch(to_torch(batch, self.device))
            out = self.model(**inputs)
            loss = self.loss(out, labels)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            finite = bool(torch.isfinite(grad_norm))
            if finite:
                self.opt.step()
                consecutive_skips = 0
            else:  # rare non-finite step: drop it, keep the weights
                self.skipped_steps += 1
                consecutive_skips += 1
                win_skips += 1
                if consecutive_skips > MAX_CONSECUTIVE_SKIPS:
                    self.save("crash.pt")
                    raise FloatingPointError(f"{consecutive_skips} non-finite steps in a row at step {self.step}")
            self.sched.step()
            self.step += 1
            win_steps += 1
            if time.time() >= deadline:
                stop_at = self.step  # the log / eval / checkpoint branches below fire on this step
            if finite:
                loss_sum += loss.detach()
                grad_sum += grad_norm.detach()
                for k, v in self.loss_parts.items():  # tensors: summed on device, read at log time
                    parts_sum[k] = parts_sum.get(k, 0.0) + v

            if self.step % cfg.log_every == 0 or self.step == stop_at:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - win_t0
                kept = max(win_steps - win_skips, 1)
                mean_loss = (loss_sum / kept).item()
                if not math.isfinite(mean_loss):
                    self.save("crash.pt")
                    raise FloatingPointError(f"non-finite loss at step {self.step} (state saved to crash.pt)")
                rec = {
                    "step": self.step,
                    "loss": mean_loss,
                    "grad_norm": (grad_sum / kept).item(),
                    "skipped_steps": win_skips,
                    "lr": self.sched.get_last_lr()[0],
                    "episodes_per_s": win_steps * cfg.batch_size / dt,
                    "data_wait_frac": win_wait / dt,
                    **{k: float(v) / kept for k, v in parts_sum.items()},
                }
                self._log(rec)
                print(f"step {self.step:>6}/{self.total_steps} | loss {rec['loss']:.4f} | "
                      f"grad {rec['grad_norm']:.2f} | lr {rec['lr']:.2e} | "
                      f"{rec['episodes_per_s']:.0f} ep/s | data wait {rec['data_wait_frac']:.0%}"
                      + "".join(f" | {k} {float(v) / kept:.4f}" for k, v in parts_sum.items())
                      + (f" | skipped {win_skips} non-finite" if win_skips else ""))
                win_t0, win_wait, win_steps, win_skips = time.perf_counter(), 0.0, 0, 0
                loss_sum.zero_()
                grad_sum.zero_()
                parts_sum.clear()

            if self.step % cfg.eval_every == 0 or self.step == stop_at:
                t_eval = time.perf_counter()
                self._periodic_eval()
                self.save("last.pt")
                win_t0 += time.perf_counter() - t_eval  # eval time is not training time
