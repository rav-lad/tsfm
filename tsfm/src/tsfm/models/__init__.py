from .forecaster import Forecaster, ModelConfig
from .layers import QUANTILES

# Named architectures selectable from the training CLI (``--model``).
MODEL_PRESETS: dict[str, ModelConfig] = {
    "tsfm": ModelConfig(),  # the reported model, 4.25M parameters
    "tiny": ModelConfig(d_model=128, n_layers=4, n_pred_layers=2, n_heads=2, ffn_hidden=384,
                        embed_hidden=256, head_hidden=256),  # for tests and smoke runs
}

# Options of earlier research code still stored in old checkpoints, with the only value
# this code implements. The variants are in the git tag ``archive-research``.
_REMOVED = {"arch": "jepa", "use_jepa": False, "anchor_last": True, "normalization": "mean_std_asinh",
            "gated_attn": False, "causal_encoder": False, "dense_weight": 0.0, "anchor_mix": False}


def build_model(cfg: ModelConfig) -> Forecaster:
    return Forecaster(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Inverse of ``dataclasses.asdict`` for the ``model_config`` stored in checkpoints."""
    d = dict(d)
    for key, supported in _REMOVED.items():
        value = d.pop(key, supported)
        if value != supported:
            raise ValueError(f"checkpoint of a removed variant ({key}={value!r}): see the git tag archive-research")
    d["quantiles"] = tuple(d.get("quantiles", ()))
    return ModelConfig(**d)


__all__ = ["MODEL_PRESETS", "QUANTILES", "Forecaster", "ModelConfig", "build_model", "config_from_dict"]
