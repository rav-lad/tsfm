"""Training loop: schedule, a tiny run, exact resume, frozen-suite evaluation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tsfm.data import SyntheticEpisodeSource, load_config
from tsfm.data.frozen import write_suite
from tsfm.models import MODEL_PRESETS, QUANTILES, JepaConfig, JepaForecaster
from tsfm.training.evaluate import evaluate_suite
from tsfm.training.trainer import Trainer, TrainConfig, load_model, lr_factor

CONFIG = Path(__file__).parents[2] / "configs" / "data_v0.yaml"  # univariate, horizons <= 192: fast
TINY = JepaConfig(n_layers=1, n_pred_layers=1, d_model=64, n_heads=2, ffn_hidden=128, embed_hidden=64,
                  head_hidden=128, max_horizon=256, normalization="mean_std_asinh")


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
    res = evaluate_suite(JepaForecaster(TINY), tmp_path / "suite", batch_size=8, cache=cache)
    assert res["n_series"] == 20
    for k in ("mase_model", "mase_naive", "mase_seasonal_naive", "mase_best", "win_rate_vs_best"):
        assert k in res
    assert res["mase_best"] <= res["mase_seasonal_naive"]
    again = evaluate_suite(JepaForecaster(TINY), tmp_path / "suite", batch_size=8, cache=cache)
    assert again["mase_best"] == res["mase_best"]  # baselines served from the cache


def test_trains_and_reloads(tmp_path):
    t = Trainer(_cfg(tmp_path), TINY)
    t.train()
    model = load_model(tmp_path / "last.pt")
    assert model.quantile_levels == QUANTILES and not model.training
    for a, b in zip(t.model.state_dict().values(), model.state_dict().values()):
        assert torch.equal(a.cpu(), b)


def test_pinball_position_and_series_reductions():
    from tsfm.training.losses import masked_pinball

    q = torch.zeros(2, 1, 3, 1)
    y = torch.tensor([[[1.0, 1, 1]], [[3.0, 3, 3]]])
    mask = torch.tensor([[[True, True, True]], [[True, False, False]]])
    # level 0.5: 0.5 |e| -> row losses 0.5 x 3 positions and 1.5 x 1 position
    assert masked_pinball(q, y, mask, (0.5,)).item() == pytest.approx((3 * 0.5 + 1.5) / 4)
    assert masked_pinball(q, y, mask, (0.5,), per_series=True).item() == pytest.approx((0.5 + 1.5) / 2)


class _NanAt(Trainer):
    """Returns a NaN loss on the given steps."""

    nan_steps: set[int] = set()

    def loss(self, out, labels):
        loss = super().loss(out, labels)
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
    res = evaluate_suite(JepaForecaster(TINY), tmp_path / "suite", batch_size=8)
    assert res["sql_model"] > 0
    assert 0.0 <= res["coverage"] <= 1.0
    assert res["coverage_nominal"] == pytest.approx(0.8)


def test_preset_run_resumes(tmp_path):
    straight = Trainer(_cfg(tmp_path / "a", model="jepa_tiny"))
    straight.train()
    first = Trainer(_cfg(tmp_path / "b", model="jepa_tiny", stop_after_steps=3))
    first.train()
    second = Trainer(_cfg(tmp_path / "b", model="jepa_tiny"), resume=True)
    second.train()
    for (k, a), b in zip(straight.model.state_dict().items(), second.model.state_dict().values()):
        assert torch.equal(a, b), k
    m = load_model(tmp_path / "b" / "last.pt")
    assert m.num_parameters() == straight.model.num_parameters() and not m.training


def test_dense_tiny_run_logs_the_auxiliary_loss(tmp_path):
    cfg = replace(MODEL_PRESETS["jepa_tiny"], normalization="mean_std_asinh", causal_encoder=True, dense_weight=0.1)
    t = Trainer(_cfg(tmp_path, model="jepa_tiny"), cfg)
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
