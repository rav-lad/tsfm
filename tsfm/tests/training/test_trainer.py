"""Training loop: schedule, a tiny run, exact resume, frozen-suite evaluation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, load_config
from tsfm.data.frozen import write_suite
from tsfm.models import V1_QUANTILES, PatchTransformerV0, PatchV0Config
from tsfm.training.evaluate import evaluate_suite
from tsfm.training.trainer import Trainer, TrainConfig, load_model, lr_factor

CONFIG = Path(__file__).parents[2] / "configs" / "train_v0.yaml"
TINY = PatchV0Config(n_layers=1, d_model=64, n_heads=2, ffn_hidden=128, embed_hidden=64, head_hidden=128)


def _cfg(run_dir: Path, **kw) -> TrainConfig:
    base = dict(data_config=str(CONFIG), run_dir=str(run_dir), total_episodes=6 * 8, batch_size=8,
                num_workers=0, warmup_steps=2, log_every=1, eval_every=1000, val_suites=[])
    return TrainConfig(**{**base, **kw})


def test_lr_schedule():
    assert lr_factor(0, 10, 100, 0.1) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100, 0.1) == pytest.approx(1.0)
    assert lr_factor(100, 10, 100, 0.1) == pytest.approx(0.1)
    assert lr_factor(55, 10, 100, 0.1) == pytest.approx(0.55)


def test_tiny_run_logs_and_checkpoints(tmp_path):
    t = Trainer(_cfg(tmp_path), TINY)
    t.train()
    assert t.step == 6
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == list(range(1, 7))
    assert all(0.0 <= r["data_wait_frac"] <= 1.0 for r in lines)
    assert (tmp_path / "last.pt").exists() and (tmp_path / "run.json").exists()


def test_resume_is_exact(tmp_path):
    straight = Trainer(_cfg(tmp_path / "a"), TINY)
    straight.train()

    first = Trainer(_cfg(tmp_path / "b", stop_after_steps=3), TINY)
    first.train()
    assert first.step == 3
    second = Trainer(_cfg(tmp_path / "b"), TINY, resume=True)
    assert second.step == 3
    second.train()

    for (k, a), b in zip(straight.model.state_dict().items(), second.model.state_dict().values()):
        assert torch.equal(a, b), k


def test_stop_after_hours_checkpoints_and_resumes(tmp_path):
    first = Trainer(_cfg(tmp_path, stop_after_hours=0.0), TINY)
    first.train()
    assert first.step == 1
    assert torch.load(tmp_path / "last.pt")["step"] == 1
    second = Trainer(_cfg(tmp_path), TINY, resume=True)
    second.train()
    assert second.step == 6


def test_evaluate_suite_reports_baselines(tmp_path):
    src = SyntheticEpisodeSource(load_config(CONFIG), split="val_id")
    write_suite(tmp_path / "suite", [src.episode(i) for i in range(20)], {"name": "test"})
    cache: dict = {}
    res = evaluate_suite(PatchTransformerV0(TINY), tmp_path / "suite", batch_size=8, cache=cache)
    assert res["n_series"] == 20
    for k in ("mase_model", "mase_naive", "mase_seasonal_naive", "mase_best", "win_rate_vs_best"):
        assert k in res
    assert res["mase_best"] <= res["mase_seasonal_naive"]
    again = evaluate_suite(PatchTransformerV0(TINY), tmp_path / "suite", batch_size=8, cache=cache)
    assert again["mase_best"] == res["mase_best"]  # baselines served from the cache


def test_v1_trains_with_pinball_and_reloads(tmp_path):
    t = Trainer(_cfg(tmp_path, model="v1"), replace(TINY, quantiles=V1_QUANTILES))
    t.train()
    model = load_model(tmp_path / "last.pt")
    assert model.quantile_levels == V1_QUANTILES
    for a, b in zip(t.model.state_dict().values(), model.state_dict().values()):
        assert torch.equal(a.cpu(), b)


def test_v1_trains_with_loss_weighting_and_augmented_config(tmp_path):
    aug = str(Path(__file__).parents[2] / "configs" / "train_v1_aug.yaml")
    t = Trainer(_cfg(tmp_path, model="v1", data_config=aug, loss_weighting=["harmonic", "inv_sqrt", "naive_scale"]),
                replace(TINY, quantiles=V1_QUANTILES))
    t.train()
    assert t.step == 6
    with pytest.raises(ValueError, match="loss_weighting"):
        Trainer(_cfg(tmp_path / "x", loss_weighting=["nope"]), TINY)


def test_loss_weights():
    from tsfm.training.losses import harmonic_horizon_weights, masked_pinball, naive_scale_weights

    assert torch.allclose(harmonic_horizon_weights(4), torch.tensor([1, 1 / 2, 1 / 3, 1 / 4]))
    # rows: smooth ramp (step 0.01 -> clamped to 0.05) and alternating +-1 (step 2)
    x = torch.stack([torch.arange(8) * 0.01, torch.tensor([1.0, -1] * 4)])[:, None]
    ones = torch.ones_like(x, dtype=torch.bool)
    w = naive_scale_weights(x, ones, ones, origin=8)
    assert torch.allclose(w.squeeze(), torch.tensor([20.0, 0.5]))
    q = torch.zeros(2, 1, 3, 1)
    y = torch.tensor([[[1.0, 1, 1]], [[3.0, 3, 3]]])
    mask = torch.ones_like(y, dtype=torch.bool)
    # weighted mean of the per-row losses 0.5 and 1.5 with weights 20 and 0.5
    assert masked_pinball(q, y, mask, (0.5,), w).item() == pytest.approx((20 * 0.5 + 0.5 * 1.5) / 20.5)


class _NanAt(Trainer):
    """Returns a NaN loss on the given steps."""

    nan_steps: set[int] = set()

    def loss(self, out, labels, inputs=None):
        loss = super().loss(out, labels, inputs)
        return loss * float("nan") if self.step in self.nan_steps else loss


def test_non_finite_step_is_skipped(tmp_path):
    t = _NanAt(_cfg(tmp_path), TINY)
    t.nan_steps = {2}
    t.train()
    assert t.step == 6 and t.skipped_steps == 1
    assert all(torch.isfinite(p).all() for p in t.model.parameters())
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["skipped_steps"] for r in lines] == [0, 0, 1, 0, 0, 0]

    t = _NanAt(_cfg(tmp_path / "all", total_episodes=30 * 8), TINY)
    t.nan_steps = set(range(30))
    with pytest.raises(FloatingPointError, match="in a row"):
        t.train()


def test_unknown_model_preset(tmp_path):
    with pytest.raises(ValueError, match="preset"):
        Trainer(_cfg(tmp_path, model="v9"))


def test_evaluate_suite_quantile_metrics(tmp_path):
    src = SyntheticEpisodeSource(load_config(CONFIG), split="val_id")
    write_suite(tmp_path / "suite", [src.episode(i) for i in range(20)], {"name": "test"})
    res = evaluate_suite(PatchTransformerV0(replace(TINY, quantiles=V1_QUANTILES)), tmp_path / "suite", batch_size=8)
    assert res["sql_model"] > 0
    assert 0.0 <= res["coverage"] <= 1.0
    assert res["coverage_nominal"] == pytest.approx(0.8)


def test_jepa_tiny_run_logs_parts_and_resumes(tmp_path):
    from tsfm.models import MODEL_PRESETS

    kw = dict(model="jepa_tiny", data_config=str(CONFIG.with_name("train_v2.yaml")), loss_reduction="series")
    straight = Trainer(_cfg(tmp_path / "a", **kw))
    straight.train()
    rec = [json.loads(x) for x in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()][-1]
    assert {"pinball", "jepa", "jepa_target_std"} <= rec.keys() and rec["jepa_target_std"] > 0

    first = Trainer(_cfg(tmp_path / "b", stop_after_steps=3, **kw))
    first.train()
    second = Trainer(_cfg(tmp_path / "b", **kw), resume=True)
    second.train()
    for (k, a), b in zip(straight.model.state_dict().items(), second.model.state_dict().values()):
        assert torch.equal(a, b), k  # includes the EMA target encoder
    m = load_model(tmp_path / "b" / "last.pt")
    assert m.num_parameters() == straight.model.num_parameters() and not m.training
    assert MODEL_PRESETS["jepa_tiny"].use_jepa


def test_dense_tiny_run_logs_the_auxiliary_loss(tmp_path):
    from tsfm.models import MODEL_PRESETS

    cfg = replace(MODEL_PRESETS["jepa_tiny"], use_jepa=False, normalization="mean_std_asinh",
                  causal_encoder=True, dense_weight=0.1)
    t = Trainer(_cfg(tmp_path, model="jepa_tiny", data_config=str(CONFIG.with_name("train_v2.yaml")),
                     loss_reduction="series"), cfg)
    t.train()
    rec = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()][-1]
    assert {"pinball", "dense"} <= rec.keys() and rec["dense"] > 0
    assert rec["loss"] == pytest.approx(rec["pinball"] + 0.1 * rec["dense"], rel=1e-4)


def test_init_from_loads_weights_with_a_fresh_schedule(tmp_path):
    first = Trainer(_cfg(tmp_path / "a"), TINY)
    first.train()
    t = Trainer(_cfg(tmp_path / "b", init_from=str(tmp_path / "a" / "last.pt")), TINY)
    assert t.step == 0
    for (n, p), q in zip(t.model.state_dict().items(), first.model.state_dict().values()):
        assert torch.equal(p, q), n
    with pytest.raises(ValueError, match="model config differs"):
        Trainer(_cfg(tmp_path / "c", init_from=str(tmp_path / "a" / "last.pt")), replace(TINY, d_model=32))


def test_truncate_context_keeps_the_last_steps_and_the_origin():
    from tsfm.training.evaluate import truncate_context

    src = SyntheticEpisodeSource(load_config(CONFIG), split="debug")
    from tsfm.data import collate_episodes

    batch = collate_episodes([src.episode(i) for i in range(6)], pad_to_multiple=32)
    out = truncate_context(batch, 64)
    H = batch["target_future"].shape[-1]
    assert out["input_values"].shape[-1] == 64 + H
    assert (out["lengths"][:, 0] == batch["lengths"][:, 0].clip(max=64)).all()
    assert (out["input_values"][..., -H - 64 :] == batch["input_values"][..., -H - 64 :]).all()
    assert truncate_context(batch, 10_000) is batch
