"""Leak-free real-data corpus loader for hybrid training (e.g. Salesforce/GiftEvalPretrain).

Arrow shards from ``Salesforce/GiftEvalPretrain`` are packed once into a flat
memory-mapped binary corpus (``values.bin`` + ``index.npz``). Every DataLoader
worker maps the same OS page cache with negligible RAM overhead and O(1) slice
access. Sampling uses square-root subset weighting so diverse small/medium
datasets are not drowned out by huge climate grids, plus optional Real-TSMixup
(Dirichlet mixtures of two real series).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .dataset import _capped, _dist, _draw, _floored
from .episode import Episode, Role
from .generators.base import log_uniform
from .masks import sample_history_missingness
from .rng import sample_rng
from .validation import ContractError, check_episode

REAL_MIX_STREAM = 20_000
REAL_EP_STREAM = 20_001
REAL_MISS_STREAM = 20_002
_YEARLY_FAMILY_RE = re.compile(r"^(cmip6|era5|largest)_\d+$", re.IGNORECASE)


def corpus_family(subset_name: str) -> str:
    """Collapse yearly/sharded real-dataset directories (e.g. ``cmip6_1855``..``cmip6_2010``,
    ``era5_1989``..``era5_2018``, ``largest_2019``..``largest_2021``) into one canonical family
    so climate grids cannot hijack ~75% of real-data sampling."""
    m = _YEARLY_FAMILY_RE.match(subset_name)
    return m.group(1).lower() if m else subset_name


def _arrow_target_rows(arr: pa.Array) -> list[np.ndarray]:
    """Extract 1D float32 arrays from a PyArrow list (or nested list) target column."""
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    child = arr.flatten()
    if pa.types.is_list(child.type) or pa.types.is_large_list(child.type) or pa.types.is_fixed_size_list(child.type):
        return _arrow_target_rows(child)  # flatten multivariate variates into 1D series
    values = child.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    if len(lens) == 0:
        return []
    return list(np.split(values, np.cumsum(lens)[:-1]))


def _read_arrow_table(path: Path) -> pa.Table:
    """Read a HuggingFace Arrow IPC stream (or file fallback)."""
    with pa.memory_map(str(path), "r") as mm:
        try:
            return pa.ipc.open_stream(mm).read_all()
        except pa.ArrowInvalid:
            mm.seek(0)
            return pa.ipc.open_file(mm).read_all()


def pack_arrow_corpus(
    arrow_root: str | Path,
    out_dir: str | Path,
    min_length: int = 48,
    max_series_per_subset: int = 25_000,
    max_length_per_series: int = 100_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Pack a directory tree of HuggingFace ``*.arrow`` subsets into ``values.bin`` + ``index.npz``."""
    arrow_root = Path(arrow_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_subset: dict[str, list[Path]] = {}
    for p in sorted(arrow_root.rglob("*.arrow")):
        rel = p.relative_to(arrow_root)
        raw_subset = rel.parts[0] if len(rel.parts) > 1 else "root"
        subset = corpus_family(raw_subset)
        by_subset.setdefault(subset, []).append(p)
    if not by_subset:
        raise FileNotFoundError(f"no .arrow files found under {arrow_root}")

    rng = np.random.default_rng(seed)
    offsets: list[int] = []
    lengths: list[int] = []
    subset_ids: list[int] = []
    subset_names: list[str] = []
    subset_counts: dict[str, int] = {}
    cur_offset = 0

    bin_path = out_dir / "values.bin"
    with open(bin_path, "wb") as bin_f:
        for subset_name, files in sorted(by_subset.items()):
            collected: list[np.ndarray] = []
            for fp in files:
                try:
                    table = _read_arrow_table(fp)
                except Exception as exc:  # pragma: no cover
                    print(f"warning: skipping unreadable {fp}: {exc}")
                    continue
                if "target" not in table.column_names:
                    continue
                col = table.column("target").combine_chunks()
                for row in _arrow_target_rows(col):
                    if len(row) < min_length:
                        continue
                    finite = np.isfinite(row)
                    if int(finite.sum()) < 16:
                        continue
                    vals = row[finite]
                    if float(np.std(vals)) < 1e-8 or float(np.max(np.abs(vals))) > 1e11:
                        continue
                    if len(row) > max_length_per_series:
                        # Take up to 4 evenly spaced segments of max_length_per_series
                        n_seg = min(4, len(row) // max_length_per_series)
                        starts = np.linspace(0, len(row) - max_length_per_series, n_seg, dtype=np.int64)
                        for st in starts:
                            seg = np.ascontiguousarray(row[st : st + max_length_per_series], dtype=np.float32)
                            collected.append(seg)
                    else:
                        collected.append(np.ascontiguousarray(row, dtype=np.float32))
                if len(collected) >= max_series_per_subset * 2:
                    break

            if not collected:
                continue
            if len(collected) > max_series_per_subset:
                idx = rng.choice(len(collected), size=max_series_per_subset, replace=False)
                collected = [collected[int(i)] for i in sorted(idx)]

            sid = len(subset_names)
            subset_names.append(subset_name)
            subset_counts[subset_name] = len(collected)
            for arr in collected:
                arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32, copy=False)
                bin_f.write(arr.tobytes())
                offsets.append(cur_offset)
                lengths.append(len(arr))
                subset_ids.append(sid)
                cur_offset += len(arr)

    if not offsets:
        raise RuntimeError(f"no valid time series extracted from {arrow_root}")

    np.savez(
        out_dir / "index.npz",
        offsets=np.asarray(offsets, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int32),
        subset_ids=np.asarray(subset_ids, dtype=np.int32),
        subset_names=np.asarray(subset_names),
    )
    manifest = {
        "source": str(arrow_root),
        "n_subsets": len(subset_names),
        "n_series": len(offsets),
        "total_points": int(cur_offset),
        "size_mb": round(bin_path.stat().st_size / (1024 * 1024), 2),
        "subset_counts": subset_counts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class RealPackedCorpus:
    """Memory-mapped real time-series corpus producing leak-free forecasting ``Episode``s."""

    def __init__(
        self,
        packed_dir: str | Path,
        config: dict[str, Any],
        seed: int | None = None,
        real_tsmixup_prob: float = 0.25,
        family_weight_power: float = 0.25,
        subsample_prob: float = 0.0,
    ) -> None:
        self.packed_dir = Path(packed_dir)
        self.config = config
        self.seed = int(seed if seed is not None else config.get("seed", 0))
        self.real_tsmixup_prob = float(real_tsmixup_prob)
        self.family_weight_power = float(family_weight_power)
        self.subsample_prob = float(subsample_prob)

        idx = np.load(self.packed_dir / "index.npz", allow_pickle=False)
        self.offsets = idx["offsets"]
        self.lengths = idx["lengths"]
        self.subset_ids = idx["subset_ids"]
        raw_names = [str(s) for s in idx["subset_names"].tolist()]
        self.total_points = int(self.offsets[-1] + self.lengths[-1]) if len(self.offsets) else 0

        # Group series by canonical family (collapsing cmip6_*, era5_*, largest_* even on
        # previously packed corpora) and use soft power-0.25 weighting across families.
        fam_to_id: dict[str, int] = {}
        raw_to_fam = np.zeros(len(raw_names), dtype=np.int32)
        for sid, name in enumerate(raw_names):
            fam = corpus_family(name)
            if fam not in fam_to_id:
                fam_to_id[fam] = len(fam_to_id)
            raw_to_fam[sid] = fam_to_id[fam]
        self.subset_names = list(fam_to_id.keys())
        fam_ids = raw_to_fam[self.subset_ids]

        n_sub = len(self.subset_names)
        self._by_subset: list[np.ndarray] = []
        self._subset_max_len = np.zeros(n_sub, dtype=np.int32)
        weights = np.zeros(n_sub, dtype=np.float64)
        for s in range(n_sub):
            ids = np.flatnonzero(fam_ids == s)
            self._by_subset.append(ids)
            if len(ids):
                self._subset_max_len[s] = int(self.lengths[ids].max())
                weights[s] = float(len(ids)) ** self.family_weight_power
        self._subset_p = weights / weights.sum()

        seq = config["sequence"]
        self._L, self._pL = _dist(seq["context_lengths"])
        self._H, self._pH = _dist(seq["horizons"])
        ratio = seq.get("max_horizon_ratio")
        self.max_horizon_ratio = float(ratio) if ratio is not None else None
        self.ratio_mode = str(seq.get("ratio_mode", "horizon"))
        self.min_history_observed = int(seq.get("min_history_observed", 16))
        self.missingness = config.get("missingness", {"complete": 0.70, "sparse": 0.20, "block": 0.10})
        self._mm: np.memmap | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_mm": None}

    @property
    def mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.packed_dir / "values.bin", dtype=np.float32, mode="r", shape=(self.total_points,))
        return self._mm

    def _draw_lh(self, rng: np.random.Generator, context_bucket: int | None) -> tuple[int, int]:
        if context_bucket is None:
            L = _draw(rng, self._L, self._pL)
        else:
            L = _draw(rng, self._L[context_bucket : context_bucket + 1], np.ones(1))
        if self.max_horizon_ratio is None:
            H = _draw(rng, self._H, self._pH)
        elif self.ratio_mode == "horizon":
            H = _draw(rng, *_capped(self._H, self._pH, int(self.max_horizon_ratio * L)))
        else:
            H = _draw(rng, self._H, self._pH)
            floor = int(np.ceil(H / self.max_horizon_ratio))
            if L < floor:
                keys, p = (self._L, self._pL) if context_bucket is None else (
                    self._L[context_bucket : context_bucket + 1], np.ones(1)
                )
                if keys[:, 1].max() >= floor:
                    L = _draw(rng, *_floored(keys, p, floor))
                else:
                    L = _draw(rng, keys, p)
                    H = _draw(rng, *_capped(self._H, self._pH, int(self.max_horizon_ratio * L)))
        return L, H

    def _pick_series(self, rng: np.random.Generator, need_len: int) -> tuple[int, int]:
        """Return (series_index, subset_id), preferring subsets with series >= need_len."""
        eligible = np.flatnonzero(self._subset_max_len >= need_len)
        if len(eligible) > 0:
            p = self._subset_p[eligible]
            p = p / p.sum()
            sub = int(eligible[int(rng.choice(len(eligible), p=p))])
            pool = self._by_subset[sub]
            # Try a few fast O(1) draws to find one >= need_len
            for _ in range(6):
                si = int(pool[int(rng.integers(0, len(pool)))])
                if int(self.lengths[si]) >= need_len:
                    return si, sub
            long_pool = pool[self.lengths[pool] >= need_len]
            if len(long_pool) > 0:
                return int(long_pool[int(rng.integers(0, len(long_pool)))]), sub
        # Fallback: pick any subset; caller will adapt (L, H) cleanly to its length
        sub = int(rng.choice(len(self._subset_p), p=self._subset_p))
        pool = self._by_subset[sub]
        return int(pool[int(rng.integers(0, len(pool)))]), sub

    def _slice_series(self, rng: np.random.Generator, si: int, L: int, H: int) -> tuple[np.ndarray, int, int] | None:
        T = int(self.lengths[si])
        if T < 24:
            return None
        # Optional multi-scale temporal decimation (2x/3x/4x/6x point or mean-block):
        # turns dense high-frequency real series (e.g. 5T/10T/H) into realistic 15T/30T/H/D views.
        stride = 1
        if self.subsample_prob > 0.0 and rng.random() < self.subsample_prob:
            cands = [s for s in (2, 3, 4, 6) if T >= s * max(48, L + H)]
            if cands:
                stride = int(cands[int(rng.integers(0, len(cands)))])
        if stride > 1:
            span = stride * (L + H)
            off = int(self.offsets[si])
            start = int(rng.integers(0, T - span + 1))
            raw = np.array(self.mm[off + start : off + start + span], dtype=np.float32, copy=True)
            if rng.random() < 0.5:
                seg = raw[::stride].copy()
            else:
                blk = raw.reshape(L + H, stride)
                fin = np.isfinite(blk)
                cnt = fin.sum(axis=1)
                tot = np.where(fin, blk, 0.0).sum(axis=1)
                seg = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)
        else:
            if T < L + H:
                H = max(6, min(H, T // 3))
                L = min(L, T - H)
                if L < 16 or H < 6:
                    return None
            off = int(self.offsets[si])
            origin = int(rng.integers(L, T - H + 1))
            seg = np.array(self.mm[off + origin - L : off + origin + H], dtype=np.float32, copy=True)
        hist_fin = np.isfinite(seg[:L])
        fut_fin = np.isfinite(seg[L:])
        if int(hist_fin.sum()) < min(8, L) or not bool(fut_fin.any()):
            return None
        if float(np.std(seg[:L][hist_fin])) < 1e-8:
            return None
        return seg, L, H

    def episode(self, sample_id: int, context_bucket: int | None = None) -> Episode:
        last_err: Exception | None = None
        for attempt in range(12):
            rng = sample_rng(self.seed, "train/real", sample_id, REAL_EP_STREAM + 16 * attempt)
            rng_miss = sample_rng(self.seed, "train/real", sample_id, REAL_MISS_STREAM + 16 * attempt)
            L_req, H_req = self._draw_lh(rng, context_bucket)
            si, sub = self._pick_series(rng, L_req + H_req)
            sliced = self._slice_series(rng, si, L_req, H_req)
            if sliced is None:
                continue
            seg, L, H = sliced
            mixup_used = False

            # Optional Real-TSMixup: convex mixture of two standardized real windows
            if self.real_tsmixup_prob > 0.0 and rng.random() < self.real_tsmixup_prob:
                si2, _ = self._pick_series(rng, L + H)
                if int(self.lengths[si2]) >= L + H:
                    sliced2 = self._slice_series(rng, si2, L, H)
                    if sliced2 is not None and sliced2[1] == L and sliced2[2] == H:
                        seg2 = sliced2[0]
                        fin1, fin2 = np.isfinite(seg[:L]), np.isfinite(seg2[:L])
                        both_hist = fin1 & fin2
                        both_fut = np.isfinite(seg[L:]) & np.isfinite(seg2[L:])
                        if int(both_hist.sum()) >= min(16, L) and bool(both_fut.any()):
                            m1, s1 = float(np.mean(seg[:L][fin1])), float(np.std(seg[:L][fin1])) or 1.0
                            m2, s2 = float(np.mean(seg2[:L][fin2])), float(np.std(seg2[:L][fin2])) or 1.0
                            w = float(rng.beta(1.5, 1.5))
                            z1 = (seg - m1) / s1
                            z2 = (seg2 - m2) / s2
                            seg = (w * z1 + (1.0 - w) * z2).astype(np.float32)
                            mixup_used = True

            # Light support-preserving augmentation (scale + optional sign flip on signed series)
            fin_all = np.isfinite(seg)
            if rng.random() < 0.35:
                scale = float(log_uniform(rng, 0.1, 10.0))
                seg = np.where(fin_all, seg * scale, np.nan).astype(np.float32)
                if not mixup_used and float(np.nanmin(seg[:L])) < 0.0 and rng.random() < 0.3:
                    seg = np.where(fin_all, -seg, np.nan).astype(np.float32)

            observed = np.zeros((1, L + H), dtype=bool)
            observed[0, :L] = np.isfinite(seg[:L])
            # Optional light synthetic missingness on top of natural NaNs
            if rng_miss.random() < 0.35:
                vis, _ = sample_history_missingness(
                    rng_miss, L, self.missingness, min_observed=min(self.min_history_observed, L)
                )
                cand = observed[0, :L] & vis
                if int(cand.sum()) >= 4:
                    observed[0, :L] = cand

            loss_mask = np.zeros((1, H), dtype=bool)
            loss_mask[0] = np.isfinite(seg[L:])
            if not bool(loss_mask.any()) or int(observed[0, :L].sum()) < 1:
                continue

            values = np.zeros((1, L + H), dtype=np.float32)
            values[0, :L] = np.where(observed[0, :L], seg[:L], 0.0)
            values[0, L:] = np.where(loss_mask[0], seg[L:], 0.0)

            ep = Episode(
                values=values,
                observed_mask=observed,
                loss_mask=loss_mask,
                roles=np.array([Role.TARGET], dtype=np.int8),
                context_length=L,
                prediction_length=H,
                origin=L,
                meta={
                    "family": "real_pretrain",
                    "subset": self.subset_names[sub],
                    "real_tsmixup": mixup_used,
                    "sample_id": int(sample_id),
                },
            )
            try:
                check_episode(ep)
                return ep
            except ContractError as err:
                last_err = err
        raise RuntimeError(f"real sample {sample_id}: failed after 12 attempts") from last_err
