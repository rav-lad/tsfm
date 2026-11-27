from .jepa import JepaConfig, JepaForecaster
from .patch_v0 import V1_QUANTILES, PatchTransformerV0, PatchV0Config

ModelConfig = PatchV0Config | JepaConfig

# named architectures selectable from the training CLI (``--model v1``)
MODEL_PRESETS: dict[str, ModelConfig] = {
    "v0": PatchV0Config(),
    "v1": PatchV0Config(quantiles=V1_QUANTILES),
    "v2": PatchV0Config(quantiles=V1_QUANTILES, max_horizon=1024, future_tokens=True),
    "jepa_e0": JepaConfig(use_jepa=False),
    "jepa_e1": JepaConfig(),
    # roadmap phase 1 normalization variants of E0
    "jepa_e0_n1": JepaConfig(use_jepa=False, normalization="median_mad_asinh"),
    "jepa_e0_n2": JepaConfig(use_jepa=False, normalization="mean_std"),
    "jepa_e0_n3": JepaConfig(use_jepa=False, normalization="mean_std_asinh"),
    "jepa_e0_n4": JepaConfig(use_jepa=False, normalization="last_diff"),
    # roadmap phase 6 architecture variants of N3
    "jepa_e0_n3_p8": JepaConfig(use_jepa=False, normalization="mean_std_asinh", patch_size=8),
    "jepa_e0_n3_p32": JepaConfig(use_jepa=False, normalization="mean_std_asinh", patch_size=32),
    "jepa_e0_n3_gate": JepaConfig(use_jepa=False, normalization="mean_std_asinh", gated_attn=True),
    "jepa_e0_n3_anchor": JepaConfig(use_jepa=False, normalization="mean_std_asinh", anchor_mix=True),
    # roadmap phase 4: causal encoder alone, then + auxiliary next-patch supervision
    "jepa_e0_n3_causal": JepaConfig(use_jepa=False, normalization="mean_std_asinh", causal_encoder=True),
    **{f"jepa_e0_n3_dense{int(w * 100):02d}": JepaConfig(use_jepa=False, normalization="mean_std_asinh",
                                                         causal_encoder=True, dense_weight=w)
       for w in (0.05, 0.10, 0.25)},
    "jepa_tiny": JepaConfig(d_model=128, n_layers=4, n_pred_layers=2, n_heads=2, ffn_hidden=384,
                            embed_hidden=256, head_hidden=256),
}


def build_model(cfg: ModelConfig) -> PatchTransformerV0 | JepaForecaster:
    return JepaForecaster(cfg) if isinstance(cfg, JepaConfig) else PatchTransformerV0(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Inverse of ``dataclasses.asdict`` for the ``model_config`` stored in checkpoints."""
    d = dict(d)
    d["quantiles"] = tuple(d.get("quantiles", ()))
    return JepaConfig(**d) if d.get("arch") == "jepa" else PatchV0Config(**d)


__all__ = ["MODEL_PRESETS", "V1_QUANTILES", "JepaConfig", "JepaForecaster", "ModelConfig", "PatchTransformerV0",
           "PatchV0Config", "build_model", "config_from_dict"]
