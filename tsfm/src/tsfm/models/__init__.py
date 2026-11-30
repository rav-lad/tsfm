from .jepa import JepaConfig, JepaForecaster
from .layers import QUANTILES

# Named architectures selectable from the training CLI (``--model jepa_e0_n3``). Every preset
# is the E0 forecaster; the names match the run directories of reports/EXPERIMENTS.md.
_N3 = dict(normalization="mean_std_asinh")
MODEL_PRESETS: dict[str, JepaConfig] = {
    "jepa_e0": JepaConfig(),
    # roadmap phase 1 normalization variants of E0; N3 is the best model
    "jepa_e0_n1": JepaConfig(normalization="median_mad_asinh"),
    "jepa_e0_n2": JepaConfig(normalization="mean_std"),
    "jepa_e0_n3": JepaConfig(**_N3),
    "jepa_e0_n3_deep": JepaConfig(**_N3, n_layers=8, n_pred_layers=4),
    "jepa_e0_n4": JepaConfig(normalization="last_diff"),
    # roadmap phase 6 architecture variants of N3
    "jepa_e0_n3_p8": JepaConfig(**_N3, patch_size=8),
    "jepa_e0_n3_p32": JepaConfig(**_N3, patch_size=32),
    "jepa_e0_n3_gate": JepaConfig(**_N3, gated_attn=True),
    "jepa_e0_n3_anchor": JepaConfig(**_N3, anchor_mix=True),
    # roadmap phase 4: causal encoder alone, then + auxiliary next-patch supervision
    "jepa_e0_n3_causal": JepaConfig(**_N3, causal_encoder=True),
    **{f"jepa_e0_n3_dense{int(w * 100):02d}": JepaConfig(**_N3, causal_encoder=True, dense_weight=w)
       for w in (0.05, 0.10, 0.25)},
    # campaign experiment 1: auxiliary forecasts from past origins, truncated prefixes (weight 0.10)
    "jepa_e0_n3_mo10": JepaConfig(**_N3, multi_origin_weight=0.10),
    # campaign experiment 2: native patches on the last 512 steps, 4x coarser tokens before
    "jepa_e0_n3_tr512": JepaConfig(**_N3, two_resolution=512),
    # small model for tests
    "jepa_tiny": JepaConfig(d_model=128, n_layers=4, n_pred_layers=2, n_heads=2, ffn_hidden=384,
                            embed_hidden=256, head_hidden=256),
}

# checkpoint keys of removed options: ``arch`` (V0-V2 models) and ``use_jepa`` (E1)
_LEGACY_KEYS = ("arch", "use_jepa")


def build_model(cfg: JepaConfig) -> JepaForecaster:
    return JepaForecaster(cfg)


def config_from_dict(d: dict) -> JepaConfig:
    """Inverse of ``dataclasses.asdict`` for the ``model_config`` stored in checkpoints."""
    d = dict(d)
    if d.get("arch", "jepa") != "jepa" or d.get("use_jepa"):
        raise ValueError("checkpoint of a removed model (V0-V2 or JEPA E1): see the git tag pre-cleanup")
    for k in _LEGACY_KEYS:
        d.pop(k, None)
    d["quantiles"] = tuple(d.get("quantiles", ()))
    return JepaConfig(**d)


__all__ = ["MODEL_PRESETS", "QUANTILES", "JepaConfig", "JepaForecaster", "build_model", "config_from_dict"]
