"""Tafsut — the official Tafsut synthetic generator (Si-Salem et al., 2026, arXiv:2611.38847),
wrapped as one family of our prior.

The generator is vendored unmodified in ``tsfm.data.third_party.tafsut_generator`` (MIT,
github.com/Tafsut-FM/tafsut-timeseries-generator at commit 044ccca, see VENDOR.md there).
Its default preset is the 24-component mixture of the technical report (``default.json``,
name ``counts-and-artifacts``).

Per sample:

1. pick a preset component with the preset weights (optionally overridden / restricted:
   ``component_weights`` or ``include`` / ``exclude`` name substrings, for ablations);
2. build the component's ``GeneratorConfig`` with ``C = context_length`` and
   ``H = length - C`` (one window), so every length-relative prior of Tafsut (visible cycles,
   calibration on the context only) refers to the history the model actually sees;
3. call the white-box pipeline with our record RNG, retrying on Tafsut's own structural
   rejections / validation failures exactly as its batch producer does (``max_retries``);
4. Tafsut marks missing observations with NaN. Our records must be finite (missingness is
   drawn later by the episode sampler), so NaNs are filled by linear interpolation
   (constant at the edges) and their fraction is logged.

Metadata keeps the component name as ``kind`` and Tafsut's realized labels (trend type,
probabilistic law, observation profile ...) in ``latent_parameters``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..episode import Support
from ..third_party.tafsut_generator.config import default_preset
from ..third_party.tafsut_generator.generator import SyntheticTimeSeriesGenerator
from ..third_party.tafsut_generator.models._shared import _StructuralGenerationReject
from ..third_party.tafsut_generator.settings import GeneratorConfig
from .base import Generator

_INT_KEYS = ("seasonal_component_count_weights", "schedule_typed_n_types_weights")
# realized labels worth keeping (scalars / short strings); everything else is dropped
_META_KEYS = ("probabilistic_law", "probabilistic_subtype", "trend_type", "observation_profile",
              "observation_noise_family", "intermittency_mode", "canonical_period_band", "canonical_reset_mode")
MIN_CONTEXT = 16


def _settings(base: dict, entry: dict) -> dict:
    s = base | entry.get("config", {})
    for key in _INT_KEYS:
        if key in s:
            s[key] = {int(k): v for k, v in s[key].items()}
    return s


def fill_nan(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Linear interpolation over NaNs (edges held constant). Returns (values, NaN fraction)."""
    nan = ~np.isfinite(y)
    frac = float(nan.mean())
    if not nan.any():
        return y, 0.0
    if nan.all():
        return np.zeros_like(y), 1.0
    t = np.arange(len(y))
    y = y.copy()
    y[nan] = np.interp(t[nan], t[~nan], y[~nan])
    return y, frac


class TafsutGenerator(Generator):
    family = "tafsut"
    version = "0.1.0+tafsut044ccca"

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        path = params.get("preset")
        raw = default_preset() if path is None else Path(path).read_text(encoding="utf-8-sig")
        preset = json.loads(raw)
        base = preset.get("base", {})
        override = params.get("component_weights") or {}
        include = params.get("include")
        exclude = params.get("exclude") or []
        self.components: dict[str, dict] = {}
        weights: dict[str, float] = {}
        for entry in preset["components"]:
            name = entry["name"]
            if "sampler" in entry:  # custom-sampler entries are not part of the default preset
                raise ValueError(f"{name}: custom samplers are not supported")
            if include is not None and not any(s in name for s in include):
                continue
            if any(s in name for s in exclude):
                continue
            w = float(override.get(name, entry["weight"]))
            if w > 0:
                self.components[name] = _settings(base, entry)
                weights[name] = w
        if not weights:
            raise ValueError("tafsut: no component left after include / exclude")
        total = sum(weights.values())
        self.names = list(weights)
        self.p = np.array([weights[n] / total for n in self.names])
        self.preset_name = preset.get("name")

    @lru_cache(maxsize=2048)
    def _generator(self, name: str, C: int, H: int) -> SyntheticTimeSeriesGenerator:
        return SyntheticTimeSeriesGenerator(GeneratorConfig(**self.components[name], C=C, H=H, N_samples=1))

    def _sample(self, rng, length, context_length):
        name = self.names[int(rng.choice(len(self.names), p=self.p))]
        C = int(min(max(context_length, MIN_CONTEXT), length - 1))
        gen = self._generator(name, C, length - C)
        y, meta, reasons = None, {}, []
        for _ in range(gen.config.max_retries):
            meta = {}
            try:
                cand = gen.generate_single(rng, meta)
            except _StructuralGenerationReject as exc:
                reasons.append(exc.reason)
                continue
            ok, reason = gen._validate_with_reason(cand)
            if ok:
                y = cand
                break
            reasons.append(reason)
        if y is None:  # Tafsut's own producer raises here too (strict mode)
            raise RuntimeError(f"tafsut/{name}: no valid series after {len(reasons)} attempts ({reasons[-3:]})")
        y, nan_frac = fill_nan(np.asarray(y, dtype=np.float64))
        latent = {k: meta[k] for k in _META_KEYS if k in meta and isinstance(meta[k], (str, int, float, bool))}
        latent.update(component=name, preset=self.preset_name, nan_filled_fraction=nan_frac,
                      rejections=len(reasons), C=C, H=length - C)
        return y, {
            "kind": name,
            "support": Support.REAL,
            "components": [name.split("__")[-1]],
            "predictability_hint": "medium",
            "latent_parameters": latent,
        }
