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
- ``init_from``: next training stage (weights only, new optimizer and schedule).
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
from .optim import make_normuon_optimizer

MAX_CONSECUTIVE_SKIPS = 20  # non-finite steps in a row before giving up


@dataclass
class TrainConfig:
    model: str = "tsfm"  # architecture preset, see tsfm.models.MODEL_PRESETS
    data_config: str = "configs/pretrain.yaml"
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
    linear_loss_weight: float = 0.0  # optional blend of linear-space pinball (masked to |z| <= linear_loss_clamp)
    linear_loss_clamp: float = 10.0  # exclude extreme outliers from the linear loss term
    amp_bf16: bool = False  # bf16 autocast for Transformer blocks (stats, anchoring, head, loss stay fp32)
    compile_model: bool = False  # torch.compile the model on CUDA for throughput
    ema_decay: float = 0.0  # >0 enables exponential moving average of weights, saved to ema.pt
    init_from: str | None = None  # start from these weights (same model config), new optimizer / schedule
    allow_partial_init: bool = False  # allow loading a univariate checkpoint into a group_attention model
    new_param_lr_mult: float = 1.0  # LR multiplier for newly added group_attn parameters
    real_corpus_dir: str | None = None  # optional packed real corpus (e.g. Salesforce/GiftEvalPretrain)
    real_mix_prob: float = 0.0  # fraction of training episodes drawn from real_corpus_dir
    real_subsample_prob: float = 0.0  # probability of 2x/3x/4x/6x temporal decimation on long real series
    real_mv_prob: float = 0.0  # fraction of real draws sampled as native [D, T] multivariate groups (V5)
    dhf_loss_weight: float = 0.50  # weight of interior sampled DHF query origins (ForecasterV5)
    dhf_aux_weight: float = 0.25  # weight of dense per-patch auxiliary short-horizon head (ForecasterV5)
    short_horizon_weight: float = 0.0  # extra weight on near-horizon steps [:48] and [:16] of every long batch
    optimizer: str = "adamw"  # adamw | normuon (Toto 2.0 hybrid NorMuon + AdamW)
    muon_lr_mult: float = 1.5  # LR multiplier for NorMuon 2D matrix params relative to AdamW lr
    muon_momentum: float = 0.95  # Nesterov momentum for NorMuon
    muon_beta2: float = 0.999  # Per-neuron row-wise EMA beta2 for NorMuon
    lr_schedule: str = "cosine"  # cosine | wsd (Warmup-Stable-Decay)
    wsd_decay_frac: float = 0.10  # Fraction of total steps for WSD linear decay tail (0.0 = flat plateau)
    tiled_dhf_weight: float = 0.50  # Weight of Timestral Tiled DHF interior forecast blocks (ForecasterV8)
    reverso_aug_prob: float = 0.0  # Reverso Alg. 4 real-corpus augmentations (flip-x, amp-mod, censor)
    freeze_backbone_for_adapter: bool = False  # Freeze V8 core weights and train ONLY CovariateAdapterV8
    covsynth_prob: float = 0.0  # Probability of drawing CovSynth causal/STL covariate episodes (adapter stage)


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


def lr_factor(
    step: int,
    warmup: int,
    total: int,
    min_ratio: float,
    schedule: str = "cosine",
    wsd_decay_frac: float = 0.10,
) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if schedule == "wsd":
        decay_steps = int(round(total * max(0.0, float(wsd_decay_frac))))
        if decay_steps <= 0:
            return 1.0
        decay_start = max(warmup, total - decay_steps)
        if step < decay_start:
            return 1.0
        prog = min(1.0, (step - decay_start) / max(1, total - decay_start))
        return 1.0 - (1.0 - min_ratio) * prog
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    new_param_lr_mult: float = 1.0,
) -> torch.optim.AdamW:
    base_decay, base_no_decay, new_decay, new_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = new_param_lr_mult != 1.0 and ".group_attn." in name
        if is_new:
            (new_decay if p.ndim >= 2 else new_no_decay).append(p)
        else:
            (base_decay if p.ndim >= 2 else base_no_decay).append(p)
    groups = [
        {"params": base_decay, "weight_decay": weight_decay, "lr": lr},
        {"params": base_no_decay, "weight_decay": 0.0, "lr": lr},
    ]
    if new_decay:
        groups.append({"params": new_decay, "weight_decay": weight_decay, "lr": lr * new_param_lr_mult})
    if new_no_decay:
        groups.append({"params": new_no_decay, "weight_decay": 0.0, "lr": lr * new_param_lr_mult})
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
        if cfg.loss_reduction not in ("position", "series"):
            raise ValueError(f"unknown loss_reduction {cfg.loss_reduction!r}: position | series")
        self.model = build_model(self.model_cfg).to(self.device)
        if cfg.freeze_backbone_for_adapter:
            for name, p in self.model.named_parameters():
                p.requires_grad = name.startswith("adapter.")
        if cfg.optimizer == "normuon":
            self.opt = make_normuon_optimizer(
                self.model,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                muon_lr_mult=cfg.muon_lr_mult,
                muon_momentum=cfg.muon_momentum,
                muon_beta2=cfg.muon_beta2,
                new_param_lr_mult=cfg.new_param_lr_mult,
            )
        elif cfg.optimizer == "adamw":
            self.opt = make_optimizer(self.model, cfg.lr, cfg.weight_decay, cfg.new_param_lr_mult)
        else:
            raise ValueError(f"unknown optimizer {cfg.optimizer!r}: adamw | normuon")
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt,
            lambda s: lr_factor(
                s,
                cfg.warmup_steps,
                self.total_steps,
                cfg.min_lr_ratio,
                schedule=cfg.lr_schedule,
                wsd_decay_frac=cfg.wsd_decay_frac,
            ),
        )
        self.step = 0
        self.skipped_steps = 0
        self.best = math.inf
        self.eval_cache: dict[str, Any] = {}
        self.ema_state: dict[str, torch.Tensor] | None = None
        if resume and (self.run_dir / "last.pt").exists():
            self._load(self.run_dir / "last.pt")
        else:
            if not resume:
                (self.run_dir / "metrics.jsonl").unlink(missing_ok=True)
            if cfg.init_from:  # post-training stage: weights only
                ckpt = torch.load(cfg.init_from, map_location=self.device)
                src_cfg = config_from_dict(ckpt["model_config"])
                if src_cfg == self.model_cfg:
                    self.model.load_state_dict(ckpt["model"])
                    print(f"initialized from {cfg.init_from} (step {ckpt.get('step')})")
                elif cfg.allow_partial_init and self._compatible_group_upgrade(src_cfg, self.model_cfg):
                    res = self.model.load_state_dict(ckpt["model"], strict=False)
                    if res.unexpected_keys:
                        raise ValueError(f"{cfg.init_from}: unexpected keys on partial init: {res.unexpected_keys}")
                    bad_missing = [k for k in res.missing_keys if ".group_attn." not in k and not k.startswith("adapter.")]
                    if bad_missing:
                        raise ValueError(f"{cfg.init_from}: non-extension missing keys: {bad_missing}")
                    print(
                        f"partially initialized from {cfg.init_from} (step {ckpt.get('step')}): "
                        f"{len(ckpt['model'])} loaded, {len(res.missing_keys)} new params initialized"
                    )
                else:
                    raise ValueError(f"{cfg.init_from}: model config differs from preset {cfg.model!r}")
        if cfg.ema_decay > 0.0 and self.ema_state is None:
            self.ema_state = {k: v.detach().float().clone() for k, v in self.model.state_dict().items()}
        if cfg.compile_model and self.device.type == "cuda":
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 32)
            if hasattr(self.model, "compile_backbone"):
                self.model.compile_backbone(dynamic=True)
                self._compiled_model = self.model
            else:
                self._compiled_model = torch.compile(self.model, dynamic=True)
        else:
            self._compiled_model = self.model
        self._write_run_info()

    @staticmethod
    def _compatible_group_upgrade(src: ModelConfig, dst: ModelConfig) -> bool:
        """True iff ``dst`` is ``src`` with ``group_attention=True`` or ``covariate_adapter=True`` added."""
        s, d = asdict(src), asdict(dst)
        if dst.covariate_adapter and not src.covariate_adapter:
            for k in (
                "covariate_adapter", "adapter_d_model", "adapter_layers",
                "adapter_heads", "adapter_ffn_hidden", "adapter_patch_size",
            ):
                s.pop(k, None)
                d.pop(k, None)
            return s == d
        if not dst.group_attention or src.group_attention:
            return False
        for k in ("group_attention", "group_every"):
            s.pop(k, None)
            d.pop(k, None)
        return s == d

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

    def _update_ema(self) -> None:
        if self.ema_state is None:
            return
        decay = min(float(self.cfg.ema_decay), (1.0 + self.step) / (10.0 + self.step))
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                e = self.ema_state[k]
                if e.is_floating_point():
                    e.lerp_(v.detach().float(), 1.0 - decay)
                else:
                    e.copy_(v)

    def save(self, name: str) -> None:
        payload: dict[str, Any] = {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "step": self.step,
            "best": self.best,
            "model_config": asdict(self.model_cfg),
            "train_config": asdict(self.cfg),
        }
        if self.ema_state is not None:
            payload["ema_model"] = self.ema_state
        torch.save(payload, self.run_dir / name)
        if name == "last.pt" and self.ema_state is not None:
            torch.save(
                {
                    "model": {k: v.to(self.model.state_dict()[k].dtype) for k, v in self.ema_state.items()},
                    "step": self.step,
                    "best": self.best,
                    "model_config": asdict(self.model_cfg),
                    "train_config": asdict(self.cfg),
                },
                self.run_dir / "ema.pt",
            )

    def _load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["optimizer"])
        self.sched.load_state_dict(ckpt["scheduler"])
        self.step, self.best = ckpt["step"], ckpt["best"]
        if "ema_model" in ckpt and self.cfg.ema_decay > 0.0:
            self.ema_state = {k: v.to(self.device).float() for k, v in ckpt["ema_model"].items()}
        print(f"resumed from {path} at step {self.step}")

    # ------------------------------------------------------------------ loop
    def _hybrid_pinball(
        self,
        q_m: torch.Tensor,
        y_raw: torch.Tensor,
        mask: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Asinh + optional linear pinball loss on flat rows: q_m [R, H, Q], y_raw/mask [R, H], loc/scale [R]."""
        per_series = self.cfg.loss_reduction == "series"
        y_m = self.model.to_model_space(y_raw, loc, scale)
        loss_m = masked_pinball(
            q_m.unsqueeze(1), y_m.unsqueeze(1), mask.unsqueeze(1), self.model.quantile_levels, per_series=per_series
        )
        w_lin = float(self.cfg.linear_loss_weight)
        if w_lin > 0.0:
            z_true = (y_raw - loc[:, None]) / scale[:, None]
            z_pred = torch.sinh(q_m.clamp(-6.0, 6.0))
            lin_mask = mask & (z_true.abs() <= float(self.cfg.linear_loss_clamp))
            if lin_mask.any():
                loss_lin = masked_pinball(
                    z_pred.unsqueeze(1),
                    z_true.unsqueeze(1),
                    lin_mask.unsqueeze(1),
                    self.model.quantile_levels,
                    per_series=per_series,
                )
                return (1.0 - w_lin) * loss_m + w_lin * loss_lin
        return loss_m

    def _dhf_losses(
        self,
        pack: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
        inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Vectorized multi-origin DHF query loss + dense per-patch short-horizon auxiliary loss."""
        p = self.model.cfg.patch_size
        valid_ch = pack["valid_ch"]
        is_target = pack["target_in_valid"]  # [N]
        origin = int(pack["origin"].item())
        pad = int(pack["pad"].item())

        # Reconstruct full padded ground-truth timeline [N, pad + origin + H] from history + labels
        hist_v = inputs["input_values"][..., :origin][valid_ch].float()
        hist_m = (inputs["input_mask"][..., :origin] & inputs["padding_mask"][..., :origin])[valid_ch]
        fut_v = labels["target_future"][valid_ch].float()
        fut_m = labels["loss_mask"][valid_ch]

        extra_r = max(
            self.model.cfg.dhf_short_patches * p,
            self.model.cfg.dhf_aux_patches * p,
        )
        y_full = torch.cat(
            [
                hist_v.new_zeros(hist_v.shape[0], pad),
                hist_v,
                fut_v,
                hist_v.new_zeros(hist_v.shape[0], extra_r),
            ],
            dim=-1,
        )
        m_full = torch.cat(
            [
                hist_m.new_zeros(hist_m.shape[0], pad, dtype=torch.bool),
                hist_m,
                fut_m,
                hist_m.new_zeros(hist_m.shape[0], extra_r, dtype=torch.bool),
            ],
            dim=-1,
        )
        N = y_full.shape[0]
        dev = y_full.device
        total_extra = y_full.new_zeros(())

        # 1) Interior sampled DHF origins passing through the full Transformer stack + main head
        w_dhf = float(self.cfg.dhf_loss_weight)
        if w_dhf > 0.0 and "q_dhf" in pack:
            q_dhf = pack["q_dhf"].float()  # [N, M, H_s, Q]
            _, M, H_s, Q = q_dhf.shape
            starts = (pack["dhf_origins"] + 1) * p  # [N, M]
            idx = starts[:, :, None] + torch.arange(H_s, device=dev)[None, None, :]  # [N, M, H_s]
            y_dhf = y_full.gather(1, idx.reshape(N, M * H_s)).reshape(N, M, H_s)
            m_dhf = m_full.gather(1, idx.reshape(N, M * H_s)).reshape(N, M, H_s)
            row_ok = pack["dhf_valid"] & is_target[:, None]  # [N, M]
            m_dhf = m_dhf & row_ok[:, :, None]
            if m_dhf.any():
                l_dhf = self._hybrid_pinball(
                    q_dhf.reshape(N * M, H_s, Q),
                    y_dhf.reshape(N * M, H_s),
                    m_dhf.reshape(N * M, H_s),
                    pack["dhf_loc"].reshape(N * M).float(),
                    pack["dhf_scale"].reshape(N * M).float(),
                )
                total_extra = total_extra + w_dhf * l_dhf

        # 2) Dense per-patch short-horizon auxiliary head on valid context patches (strided if P > 256)
        w_aux = float(self.cfg.dhf_aux_weight)
        if w_aux > 0.0 and "q_aux" in pack:
            q_aux = pack["q_aux"].float()  # [N, P_a, H_a, Q]
            _, P_a, H_a, Q = q_aux.shape
            P_full = (pad + origin) // p
            # Zero-copy unfold of future windows at patch boundaries (p, 2p, ..., P_full*p) -> [N, P_full, H_a]
            y_all = y_full[:, p : p * P_full + H_a].unfold(1, H_a, p)
            m_all = m_full[:, p : p * P_full + H_a].unfold(1, H_a, p)
            if "aux_idx" in pack:
                aux_idx = pack["aux_idx"]
                y_aux = y_all[:, aux_idx]
                m_aux = m_all[:, aux_idx]
                row_ok = pack["aux_valid"] & is_target[:, None]  # [N, P_a]
            else:
                y_aux, m_aux = y_all, m_all
                row_ok = pack["aux_valid"] & is_target[:, None]
                if P_a > 1:
                    row_ok = row_ok.clone()
                    row_ok[:, 0] = False
            m_aux = m_aux & row_ok[:, :, None]
            if m_aux.any():
                l_aux = self._hybrid_pinball(
                    q_aux.reshape(N * P_a, H_a, Q),
                    y_aux.reshape(N * P_a, H_a),
                    m_aux.reshape(N * P_a, H_a),
                    pack["aux_loc"].reshape(N * P_a).float(),
                    pack["aux_scale"].reshape(N * P_a).float(),
                )
                total_extra = total_extra + w_aux * l_aux

        return total_extra

    def _tiled_dhf_loss(self, pack: dict[str, torch.Tensor]) -> torch.Tensor:
        """Timestral Full-Sequence Tiled DHF loss on interior history forecast blocks (ForecasterV8)."""
        q_m = pack["q_m"].float()  # [N, Q_d, p, Q]
        y_raw = pack["y_raw"].float()  # [N, Q_d, p]
        mask = pack["mask"]  # [N, Q_d, p] bool
        loc = pack["loc"].float()  # [N, Q_d]
        scale = pack["scale"].float()  # [N, Q_d]
        if not bool(mask.any()):
            return q_m.new_zeros(())
        N, Q_d, p, Q = q_m.shape
        return self._hybrid_pinball(
            q_m.reshape(N * Q_d, p, Q),
            y_raw.reshape(N * Q_d, p),
            mask.reshape(N * Q_d, p),
            loc.reshape(N * Q_d),
            scale.reshape(N * Q_d),
        )

    def loss(
        self,
        out: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        y, mask = labels["target_future"], labels["loss_mask"]
        q = out["quantiles"]
        per_series = self.cfg.loss_reduction == "series"
        if "quantiles_model" in out:  # training mode: pinball loss in the model's normalized space
            q_m, (B, C, H) = out["quantiles_model"].float(), y.shape
            loc, scale = out["space_loc"].reshape(-1).float(), out["space_scale"].reshape(-1).float()
            y_flat = y.reshape(B * C, H).float()
            y_m = self.model.to_model_space(y_flat, loc, scale).reshape(B, C, H)
            w_lin = float(self.cfg.linear_loss_weight)
            z_true = ((y_flat - loc[:, None]) / scale[:, None]).reshape(B, C, H) if w_lin > 0.0 else None
            z_pred = torch.sinh(q_m.clamp(-6.0, 6.0)) if w_lin > 0.0 else None
            lin_clamp = float(self.cfg.linear_loss_clamp)

            def _slice_loss(h_end: int) -> torch.Tensor:
                mk = mask[..., :h_end]
                lm = masked_pinball(q_m[..., :h_end, :], y_m[..., :h_end], mk, self.model.quantile_levels, per_series=per_series)
                if w_lin > 0.0 and z_true is not None and z_pred is not None:
                    zt, zp = z_true[..., :h_end], z_pred[..., :h_end, :]
                    lin_mask = mk & (zt.abs() <= lin_clamp)
                    if lin_mask.any():
                        ll = masked_pinball(zp, zt, lin_mask, self.model.quantile_levels, per_series=per_series)
                        return (1.0 - w_lin) * lm + w_lin * ll
                return lm

            total = _slice_loss(H)
            w_short = float(self.cfg.short_horizon_weight)
            if w_short > 0.0:
                if H > 48 and mask[..., :48].any():
                    total = total + (0.60 * w_short) * _slice_loss(48)
                if H > 16 and mask[..., :16].any():
                    total = total + (0.40 * w_short) * _slice_loss(16)
            return total
        return masked_pinball(q.float(), y.float(), mask, self.model.quantile_levels, per_series=per_series)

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
        loader = make_train_loader(
            cfg.data_config,
            cfg.batch_size,
            cfg.num_workers,
            start_batch=self.step,
            num_batches=self.total_steps - self.step,
            real_corpus_dir=cfg.real_corpus_dir,
            real_mix_prob=cfg.real_mix_prob,
            real_subsample_prob=cfg.real_subsample_prob,
            real_mv_prob=cfg.real_mv_prob,
            reverso_aug_prob=cfg.reverso_aug_prob,
            covsynth_prob=cfg.covsynth_prob,
        )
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
        while self.step < stop_at:
            t_wait = time.perf_counter()
            batch = next(it)
            win_wait += time.perf_counter() - t_wait

            # Pre-compute static Python origin & patch_size on host before compiled forward
            # so torch.compile(dynamic=True) never hits graph breaks or 1024-vs-8 specializations!
            pm0 = batch["padding_mask"][0, 0]
            first_real = int(pm0.to(torch.int8).argmax().item()) if isinstance(pm0, torch.Tensor) else int(pm0.argmax())
            len0 = batch["lengths"][0, 0]
            origin_int = first_real + (int(len0.item()) if isinstance(len0, torch.Tensor) else int(len0))
            extra_kw: dict[str, Any] = {}
            if hasattr(self.model, "_choose_train_patch_size"):
                extra_kw["patch_size"] = self.model._choose_train_patch_size(origin_int, self.device)
                extra_kw["origin"] = origin_int

            inputs, labels = split_batch(to_torch(batch, self.device))
            use_bf16 = cfg.amp_bf16 and self.device.type == "cuda"
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = self._compiled_model(**inputs, **extra_kw)
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                loss = self.loss(out, labels)
                if "dhf_pack" in out:
                    loss = loss + self._dhf_losses(out["dhf_pack"], labels, inputs)
                if "tiled_dhf_pack" in out and float(cfg.tiled_dhf_weight) > 0.0:
                    loss = loss + float(cfg.tiled_dhf_weight) * self._tiled_dhf_loss(out["tiled_dhf_pack"])
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            finite = bool(torch.isfinite(grad_norm))
            if finite:
                self.opt.step()
                self._update_ema()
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
                }
                self._log(rec)
                print(f"step {self.step:>6}/{self.total_steps} | loss {rec['loss']:.4f} | "
                      f"grad {rec['grad_norm']:.2f} | lr {rec['lr']:.2e} | "
                      f"{rec['episodes_per_s']:.0f} ep/s | data wait {rec['data_wait_frac']:.0%}"
                      + (f" | skipped {win_skips} non-finite" if win_skips else ""))
                win_t0, win_wait, win_steps, win_skips = time.perf_counter(), 0.0, 0, 0
                loss_sum.zero_()
                grad_sum.zero_()

            if self.step % cfg.eval_every == 0 or self.step == stop_at:
                t_eval = time.perf_counter()
                self._periodic_eval()
                self.save("last.pt")
                win_t0 += time.perf_counter() - t_eval  # eval time is not training time
