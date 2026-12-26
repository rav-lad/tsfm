from .forecaster import Forecaster, ModelConfig
from .layers import QUANTILES, QUANTILES_21

# Named architectures selectable from the training CLI (``--model``).
MODEL_PRESETS: dict[str, ModelConfig] = {
    "tsfm": ModelConfig(),  # the reported model, 4.25M parameters
    "tsfm_v2": ModelConfig(  # ~5.71M: unified asymmetric 8L x 8H (head_dim=32), dual-scale, 21Q, causal seam conv
        d_model=256,
        n_layers=8,
        n_pred_layers=0,
        n_heads=8,
        ffn_hidden=512,
        embed_hidden=384,
        head_hidden=384,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=256,
        out_conv_kernel=5,
    ),
    "tsfm_v3": ModelConfig(  # ~7.90M: patch=8 (exact divisor of 24/48/96/144/168/288/360/2016), 10L x 8H, dual-scale, 21Q
        patch_size=8,
        d_model=256,
        n_layers=10,
        n_pred_layers=0,
        n_heads=8,
        ffn_hidden=640,
        embed_hidden=384,
        head_hidden=384,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=256,
        out_conv_kernel=5,
    ),
    "tsfm_v3_mv": ModelConfig(  # ~9.21M: tsfm_v3 + zero-init gated GroupAttention every 2nd block (5 group layers)
        patch_size=8,
        d_model=256,
        n_layers=10,
        n_pred_layers=0,
        n_heads=8,
        ffn_hidden=640,
        embed_hidden=384,
        head_hidden=384,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=256,
        out_conv_kernel=5,
        group_attention=True,
        group_every=2,
    ),
    "tsfm_v4": ModelConfig(  # ~14.3M: 12L x 10H (d=320, ffn=896), patch=8, dual-scale + diff velocity channel, 21Q
        patch_size=8,
        d_model=320,
        n_layers=12,
        n_pred_layers=0,
        n_heads=10,
        ffn_hidden=896,
        embed_hidden=512,
        head_hidden=512,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=256,
        out_conv_kernel=5,
        diff_channel=True,
    ),
    "tiny": ModelConfig(d_model=128, n_layers=4, n_pred_layers=2, n_heads=2, ffn_hidden=384,
                        embed_hidden=256, head_hidden=256),  # for tests and smoke runs
    "tiny_v2": ModelConfig(
        d_model=128,
        n_layers=4,
        n_pred_layers=0,
        n_heads=4,
        ffn_hidden=256,
        embed_hidden=256,
        head_hidden=256,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=64,
        out_conv_kernel=5,
    ),
    "tiny_v3": ModelConfig(
        patch_size=8,
        d_model=128,
        n_layers=4,
        n_pred_layers=0,
        n_heads=4,
        ffn_hidden=256,
        embed_hidden=256,
        head_hidden=256,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=64,
        out_conv_kernel=5,
    ),
    "tiny_v3_mv": ModelConfig(
        patch_size=8,
        d_model=128,
        n_layers=4,
        n_pred_layers=0,
        n_heads=4,
        ffn_hidden=256,
        embed_hidden=256,
        head_hidden=256,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=64,
        out_conv_kernel=5,
        group_attention=True,
        group_every=2,
    ),
    "tiny_v4": ModelConfig(
        patch_size=8,
        d_model=128,
        n_layers=4,
        n_pred_layers=0,
        n_heads=4,
        ffn_hidden=320,
        embed_hidden=256,
        head_hidden=256,
        rope_base=100_000.0,
        quantiles=QUANTILES_21,
        unified_asymmetric=True,
        dual_scale=True,
        local_window=64,
        out_conv_kernel=5,
        diff_channel=True,
    ),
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


__all__ = ["MODEL_PRESETS", "QUANTILES", "QUANTILES_21", "Forecaster", "ModelConfig", "build_model", "config_from_dict"]
