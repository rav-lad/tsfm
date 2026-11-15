from .patch_v0 import V1_QUANTILES, PatchTransformerV0, PatchV0Config

# named architectures selectable from the training CLI (``--model v1``)
MODEL_PRESETS: dict[str, PatchV0Config] = {
    "v0": PatchV0Config(),
    "v1": PatchV0Config(quantiles=V1_QUANTILES),
    "v2": PatchV0Config(quantiles=V1_QUANTILES, max_horizon=1024, future_tokens=True),
    # the same models reading asinh(x) and trained in asinh space
    "v1_asinh": PatchV0Config(quantiles=V1_QUANTILES, input_transform="asinh"),
    "v2_asinh": PatchV0Config(quantiles=V1_QUANTILES, max_horizon=1024, future_tokens=True, input_transform="asinh"),
}

__all__ = ["MODEL_PRESETS", "V1_QUANTILES", "PatchTransformerV0", "PatchV0Config"]
