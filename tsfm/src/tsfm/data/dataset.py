"""On-the-fly synthetic episode source.

``SyntheticEpisodeSource(config, split).episode(sample_id)`` is a pure function
of ``(seed, split, sample_id, config[, progress])``: it can be called from any
worker in any order, and replayed from metadata alone.

Pipeline per sample::

    uni / multi <- FAMILY stream (curriculum probability)
    family      <- FAMILY stream
    L, H        <- EPISODE stream
    record      <- generator(RECORD stream, length = L + H + slack)
    record      <- augment(AUGMENT stream)
    episode     <- cut + roles + masks (EPISODE, MISSING streams)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from .augmentations import augment_record
from .config import load_config  # re-exported
from .episode import Episode
from .episode_sampler import EpisodeSampler
from .generators import REGISTRY
from .multivariate import MultivariateGenerator
from .rng import Stream, sample_rng, sample_seed
from .validation import ContractError, check_episode, check_record

MAX_ATTEMPTS = 5
MULTIVARIATE = MultivariateGenerator.family

__all__ = ["SyntheticEpisodeSource", "ExposureTracker", "effective_mix", "load_config", "curriculum_probability"]


def effective_mix(mix: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Keep implemented families only and renormalize. Returns (mix, dropped)."""
    kept = {k: float(v) for k, v in mix.items() if k in REGISTRY and v > 0}
    dropped = [k for k, v in mix.items() if k not in REGISTRY and v > 0]
    total = sum(kept.values())
    if total <= 0:
        raise ValueError("no implemented generator in generator_mix")
    return {k: v / total for k, v in kept.items()}, dropped


def curriculum_probability(milestones: list[dict[str, float]], progress: float) -> float:
    """Piecewise-linear interpolation of ``multivariate_probability`` over progress."""
    pts = sorted((float(m["progress"]), float(m["multivariate_probability"])) for m in milestones)
    xs, ys = zip(*pts)
    return float(np.interp(np.clip(progress, 0.0, 1.0), xs, ys))


def _dist(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lengths distribution: keys are fixed lengths (``96``) or inclusive ranges (``"17-32"``)
    -> ([n, 2] (lo, hi) bounds, probabilities)."""
    keys = np.array([[int(x) for x in str(k).split("-")] * (1 if "-" in str(k) else 2) for k in d])
    if (keys[:, 0] < 1).any() or (keys[:, 0] > keys[:, 1]).any():
        raise ValueError(f"invalid length distribution {d}")
    p = np.array([float(v) for v in d.values()])
    return keys, p / p.sum()


def _draw(rng: np.random.Generator, keys: np.ndarray, p: np.ndarray) -> int:
    """Pick a bucket, then a length uniformly inside it (no extra draw for a fixed length,
    so fixed-length configs keep their random streams)."""
    lo, hi = keys[int(rng.choice(len(keys), p=p))]
    return int(lo) if lo == hi else int(rng.integers(lo, hi + 1))


def _capped(keys: np.ndarray, p: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Length distribution restricted to lengths <= ``cap``: buckets above it are dropped and a
    range crossing it is cut at ``cap``; the kept probabilities are renormalized. If no bucket
    starts below ``cap``, the shortest bucket is kept alone (a forecast is always possible)."""
    keep = keys[:, 0] <= cap
    if not keep.any():
        i = int(np.argmin(keys[:, 0]))
        return keys[i : i + 1], np.ones(1)
    k = keys[keep].copy()
    k[:, 1] = np.minimum(k[:, 1], cap)
    q = p[keep]
    return k, q / q.sum()


def _floored(keys: np.ndarray, p: np.ndarray, floor: int) -> tuple[np.ndarray, np.ndarray]:
    """Length distribution restricted to lengths >= ``floor`` (mirror of ``_capped``): buckets
    below it are dropped and a range crossing it starts at ``floor``. If no bucket reaches
    ``floor``, the longest bucket is kept alone."""
    keep = keys[:, 1] >= floor
    if not keep.any():
        i = int(np.argmax(keys[:, 1]))
        return keys[i : i + 1], np.ones(1)
    k = keys[keep].copy()
    k[:, 0] = np.maximum(k[:, 0], floor)
    q = p[keep]
    return k, q / q.sum()


class SyntheticEpisodeSource:
    def __init__(self, config: dict[str, Any], split: str = "train", seed: int | None = None) -> None:
        self.config = config
        self.split = split
        self.seed = int(seed if seed is not None else config["seed"])
        self.mix, self.dropped_families = effective_mix(config["generator_mix"])
        self._families = list(self.mix)
        self._family_p = np.array([self.mix[f] for f in self._families])
        gen_cfg = config.get("univariate_generators", {}) or {}
        prior = config.get("prior", {}) or {}  # shared holdout hooks
        def params(f: str) -> dict[str, Any]:
            return {**prior, **(gen_cfg.get(f) or {})}

        self.generators = {f: REGISTRY[f](**params(f)) for f in self._families if f != "composite"}
        if "composite" in self._families:
            # G7 composes the *configured* base generators, so holdout exclusions
            # (held-out kinds, period band) also hold inside composites.
            comp_cfg = params("composite")
            base = self.generators or {f: REGISTRY[f](**prior) for f in REGISTRY if f != "composite"}
            self.generators["composite"] = REGISTRY["composite"](
                components=base, component_mix=comp_cfg.pop("component_mix", None), **comp_cfg
            )

        mv = config.get("multivariate", {}) or {}
        self.mv_enabled = bool(mv.get("enabled", False))
        self.mv_generator = None
        if self.mv_enabled:
            mv_params = {k: v for k, v in mv.items() if k != "enabled"}
            self.mv_generator = MultivariateGenerator(self.generators, self.mix, **mv_params)
        cur = config.get("curriculum", {}) or {}
        self.milestones = cur.get("milestones")
        self.total_episodes = cur.get("total_episodes")
        self.fixed_mv_probability = float(mv.get("probability", 0.0))

        seq = config["sequence"]
        self._L, self._pL = _dist(seq["context_lengths"])
        self._H, self._pH = _dist(seq["horizons"])
        self.slack_fraction = float(seq.get("origin_slack_fraction", 0.25))
        # horizon <= max_horizon_ratio * context. The horizon is
        # drawn from the configured distribution restricted to that cap, so tasks with far more
        # future than history (e.g. 1024 points from a 32-point context) are not sampled.
        ratio = seq.get("max_horizon_ratio")
        self.max_horizon_ratio = float(ratio) if ratio is not None else None
        # "horizon": cap the horizon (shifts horizons shorter); "context": keep the horizon and
        # redraw a longer context (keeps the horizon distribution, shifts contexts longer).
        self.ratio_mode = str(seq.get("ratio_mode", "horizon"))
        if self.ratio_mode not in ("horizon", "context"):
            raise ValueError(f"ratio_mode must be 'horizon' or 'context', got {self.ratio_mode!r}")
        # one context bucket per training batch: less left padding with long-context mixes
        self.bucket_contexts_per_batch = bool(seq.get("bucket_contexts_per_batch", False))
        self.sampler = EpisodeSampler(
            missingness=config.get("missingness", {"complete": 1.0}),
            min_history_observed=int(seq.get("min_history_observed", 32)),
        )
        aug = config.get("augmentations", {}) or {}
        self.aug_probability = float(aug.get("probability_any", 0.0))
        self.aug_max_ops = int(aug.get("max_ops", 3))
        self.aug_ops = tuple(aug["ops"]) if aug.get("ops") is not None else None
        self.emit_calendar = bool(config.get("calendar_features", False))

    # ------------------------------------------------------------------ curriculum
    def multivariate_probability(self, sample_id: int, progress: float | None = None) -> float:
        if not self.mv_enabled:
            return 0.0
        if self.milestones:
            if progress is None:
                if not self.total_episodes:
                    raise ValueError("curriculum needs `progress` or curriculum.total_episodes")
                progress = sample_id / float(self.total_episodes)
            return curriculum_probability(self.milestones, progress)
        return self.fixed_mv_probability

    # ------------------------------------------------------------------ core
    def _rng(self, sample_id: int, stream: Stream, attempt: int) -> np.random.Generator:
        # attempt > 0 only after an implementation anomaly; shifts every stream
        return sample_rng(self.seed, self.split, sample_id, int(stream) + 16 * attempt)

    def episode(self, sample_id: int, family: str | None = None, progress: float | None = None,
                context_bucket: int | None = None) -> Episode:
        last_err: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                return self._episode(sample_id, attempt, family, progress, context_bucket)
            except ContractError as err:
                last_err = err
        raise RuntimeError(f"sample {sample_id}: {MAX_ATTEMPTS} invalid attempts") from last_err

    def _episode(self, sample_id: int, attempt: int, family: str | None, progress: float | None,
                 context_bucket: int | None = None) -> Episode:
        r_fam = self._rng(sample_id, Stream.FAMILY, attempt)
        r_ep = self._rng(sample_id, Stream.EPISODE, attempt)
        u_mv = r_fam.random()  # always drawn, so the stream layout never changes
        if family is None:
            if u_mv < self.multivariate_probability(sample_id, progress):
                family = MULTIVARIATE
            else:
                family = self._families[int(r_fam.choice(len(self._families), p=self._family_p))]
        if context_bucket is None:
            L = _draw(r_ep, self._L, self._pL)
        else:  # batch-level bucket (bucket_contexts_per_batch): length drawn inside it
            L = _draw(r_ep, self._L[context_bucket : context_bucket + 1], np.ones(1))
        if self.max_horizon_ratio is None:
            H = _draw(r_ep, self._H, self._pH)
        elif self.ratio_mode == "horizon":
            H = _draw(r_ep, *_capped(self._H, self._pH, int(self.max_horizon_ratio * L)))
        else:
            H = _draw(r_ep, self._H, self._pH)
            floor = int(np.ceil(H / self.max_horizon_ratio))
            if L < floor:  # redraw the context above the floor, inside the batch bucket if any
                if context_bucket is None:
                    keys, p = self._L, self._pL
                else:
                    keys, p = self._L[context_bucket : context_bucket + 1], np.ones(1)
                if keys[:, 1].max() >= floor:
                    L = _draw(r_ep, *_floored(keys, p, floor))
                else:  # the bucket is too short for this horizon: cap the horizon instead
                    L = _draw(r_ep, keys, p)
                    H = _draw(r_ep, *_capped(self._H, self._pH, int(self.max_horizon_ratio * L)))
        slack = int(r_ep.integers(0, int(self.slack_fraction * (L + H)) + 1))
        length = self.sampler.required_length(L, H, slack)

        gen = self.mv_generator if family == MULTIVARIATE else self.generators[family]
        if gen is None:
            raise ValueError("multivariate requested but multivariate.enabled is false")
        record = gen.sample(self._rng(sample_id, Stream.RECORD, attempt), length, L)
        check_record(record)
        record = augment_record(
            record, self._rng(sample_id, Stream.AUGMENT, attempt), self.aug_probability, self.aug_max_ops,
            enabled=self.aug_ops,
        )
        check_record(record)
        roles = record.metadata.get("roles")
        ep = self.sampler.sample(
            r_ep, self._rng(sample_id, Stream.MISSING, attempt), record, L, H,
            roles=np.array(roles, np.int8) if roles is not None else None,
        )
        ep.meta.update(
            split=self.split,
            master_seed=self.seed,
            sample_id=int(sample_id),
            attempt=attempt,
            record_seed=sample_seed(self.seed, self.split, sample_id, int(Stream.RECORD) + 16 * attempt),
            record_length=length,
        )
        check_episode(ep)
        return ep

    def __iter__(self) -> Iterator[Episode]:
        i = 0
        while True:
            yield self.episode(i)
            i += 1

    def episodes(self, start: int, n: int) -> Iterator[Episode]:
        for i in range(start, start + n):
            yield self.episode(i)


@dataclass
class ExposureTracker:
    """Quantity metrics of the episode stream."""

    n_source_draws: int = 0
    n_episodes_seen: int = 0
    n_supervised_scalar_positions: int = 0
    n_input_scalar_positions: int = 0
    family_counts: Counter = field(default_factory=Counter)
    channel_counts: Counter = field(default_factory=Counter)
    _sources: set = field(default_factory=set)

    def update(self, ep: Episode) -> None:
        self.n_episodes_seen += 1
        key = (ep.meta.get("split"), ep.meta.get("sample_id"), ep.meta.get("attempt"))
        if key not in self._sources:
            self._sources.add(key)
            self.n_source_draws += 1
        self.n_supervised_scalar_positions += ep.n_supervised_positions()
        self.n_input_scalar_positions += int(ep.observed_mask.sum())
        self.family_counts[ep.meta.get("family")] += 1
        self.channel_counts[ep.n_channels] += 1

    def summary(self) -> dict[str, Any]:
        n = max(self.n_episodes_seen, 1)
        return {
            "n_source_draws": self.n_source_draws,
            "n_episodes_seen": self.n_episodes_seen,
            "n_supervised_scalar_positions": self.n_supervised_scalar_positions,
            "n_input_scalar_positions": self.n_input_scalar_positions,
            "family_fraction": {k: v / n for k, v in sorted(self.family_counts.items())},
            "channels_fraction": {k: v / n for k, v in sorted(self.channel_counts.items())},
        }


BUCKET_STREAM = 10_000  # random stream of the per-batch context bucket (far from the episode streams)


def batch_context_bucket(source: SyntheticEpisodeSource, batch_index: int) -> int | None:
    """Context bucket shared by the episodes of one batch, or None when bucketing is off.
    Buckets are drawn with the configured probabilities, so the marginal distribution of
    context lengths is unchanged."""
    if not source.bucket_contexts_per_batch:
        return None
    rng = sample_rng(source.seed, source.split, batch_index, BUCKET_STREAM)
    return int(rng.choice(len(source._L), p=source._pL))
