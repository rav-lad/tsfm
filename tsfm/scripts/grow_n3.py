"""Grow a trained N3 by three identity-initialized residual blocks."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from tsfm.models import MODEL_PRESETS, build_model
from tsfm.training.trainer import load_model


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("source", type=Path)
    args.add_argument("output", type=Path)
    a = args.parse_args()
    torch.manual_seed(401)
    small = load_model(a.source)
    if small.cfg != MODEL_PRESETS["jepa_e0_n3"]:
        raise ValueError("Expected base N3 configuration")
    cfg = MODEL_PRESETS["jepa_e0_n3_deep"]
    deep = build_model(cfg).eval()
    missing, unexpected = deep.load_state_dict(small.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("encoder.blocks.6.", "encoder.blocks.7.", "predictor.3.")) for k in missing)
    with torch.no_grad():
        for block in [*deep.encoder.blocks[small.cfg.n_layers:], *deep.predictor[small.cfg.n_pred_layers:]]:
            block.attn.out.weight.zero_()
            block.ffn.w2.weight.zero_()
        x = torch.randn(3, 173)
        mask = torch.rand_like(x) > .2
        real = torch.ones_like(mask)
        torch.testing.assert_close(deep.forecast_series(x, mask, real), small.forecast_series(x, mask, real),
                                   rtol=0, atol=0)
    assert deep.num_parameters() <= 6_000_000
    print(f"{deep.num_parameters():,} parameters; initial quantiles exactly equal", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": asdict(cfg), "model": deep.state_dict()}, a.output)
