from .forecaster import Forecaster, ModelConfig
from .layers import QUANTILES

# Named architectures selectable from the training CLI (``--model tsfm``). Every preset
# is the same forecaster with different options; the names match the run directories of
# reports/EXPERIMENTS.md. ``tsfm`` is the reported model (N3 in the experiment log).
_N3 = dict(normalization="mean_std_asinh")
MODEL_PRESETS: dict[str, ModelConfig] = {
    "e0": ModelConfig(),
    # roadmap phase 1 normalization variants (N1, N2, N4; N3 is ``tsfm``)
    "e0_n1": ModelConfig(normalization="median_mad_asinh"),
    "e0_n2": ModelConfig(normalization="mean_std"),
    "tsfm": ModelConfig(**_N3),
    "e0_n4": ModelConfig(normalization="last_diff"),
    # roadmap phase 6 architecture variants of tsfm
    "tsfm_p8": ModelConfig(**_N3, patch_size=8),
    "tsfm_p32": ModelConfig(**_N3, patch_size=32),
    "tsfm_gate": ModelConfig(**_N3, gated_attn=True),
    "tsfm_anchor": ModelConfig(**_N3, anchor_mix=True),
    # roadmap phase 4: causal encoder alone, then + auxiliary next-patch supervision
    "tsfm_causal": ModelConfig(**_N3, causal_encoder=True),
    **{f"tsfm_dense{int(w * 100):02d}": ModelConfig(**_N3, causal_encoder=True, dense_weight=w)
       for w in (0.05, 0.10, 0.25)},
    # small model for tests
    "tiny": ModelConfig(d_model=128, n_layers=4, n_pred_layers=2, n_heads=2, ffn_hidden=384,
                       embed_hidden=256, head_hidden=256),
}

# checkpoint keys of removed options: ``arch`` (V0-V2 models) and ``use_jepa`` (E1)
_LEGACY_KEYS = ("arch", "use_jepa")


def build_model(cfg: ModelConfig) -> Forecaster:
    return Forecaster(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Inverse of ``dataclasses.asdict`` for the ``model_config`` stored in checkpoints."""
    d = dict(d)
    if d.get("arch", "jepa") != "jepa" or d.get("use_jepa"):
        raise ValueError("checkpoint of a removed model (V0-V2 or JEPA E1): see the git tag pre-cleanup")
    for k in _LEGACY_KEYS:
        d.pop(k, None)
    d["quantiles"] = tuple(d.get("quantiles", ()))
    return ModelConfig(**d)


__all__ = ["MODEL_PRESETS", "QUANTILES", "Forecaster", "ModelConfig", "build_model", "config_from_dict"]
