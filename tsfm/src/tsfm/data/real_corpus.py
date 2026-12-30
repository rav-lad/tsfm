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
import pyarrow.parquet as pq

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


def _arrow_target_items(arr: pa.Array, preserve_multivariate: bool = False) -> list[np.ndarray]:
    """Extract target items as 2D ``[D, T]`` float32 arrays (``D=1`` for univariate or flattened)."""
    if not preserve_multivariate:
        return [r[None, :] for r in _arrow_target_rows(arr)]
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    child = arr.flatten()
    if pa.types.is_list(child.type) or pa.types.is_large_list(child.type) or pa.types.is_fixed_size_list(child.type):
        inner = _arrow_target_rows(child)
        bounds = np.r_[0, np.cumsum(lens)]
        items: list[np.ndarray] = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            rows = inner[int(a) : int(b)]
            if not rows:
                continue
            T0 = len(rows[0])
            if all(len(r) == T0 for r in rows):
                items.append(np.stack(rows, axis=0))
            else:
                for r in rows:
                    items.append(r[None, :])
        return items
    return [r[None, :] for r in _arrow_target_rows(arr)]


def _read_arrow_table(path: Path) -> pa.Table:
    """Read a HuggingFace Arrow IPC stream/file or Parquet file (target column only for Parquet)."""
    if path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(str(path))
        if "target" not in pf.schema_arrow.names:
            return pa.table({})
        return pf.read(columns=["target"])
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
    preserve_multivariate: bool = False,
    max_group_channels: int = 16,
) -> dict[str, Any]:
    """Pack a directory tree of HuggingFace ``*.arrow`` / ``*.parquet`` subsets into ``values.bin`` + ``index.npz``.

    Uses exact Algorithm-R reservoir sampling per subset so huge multi-shard families (e.g.
    ``buildings_900k`` across 127 shards) get uniform coverage while keeping peak RAM bounded.
    When ``preserve_multivariate=True``, native 2D ``[D, T]`` items are stored intact (chunked to
    at most ``max_group_channels`` variates) with ``n_channels`` recorded in ``index.npz``."""
    arrow_root = Path(arrow_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_subset: dict[str, list[Path]] = {}
    data_files = sorted(list(arrow_root.rglob("*.arrow")) + list(arrow_root.rglob("*.parquet")))
    for p in data_files:
        rel = p.relative_to(arrow_root)
        raw_subset = rel.parts[0] if len(rel.parts) > 1 else "root"
        subset = corpus_family(raw_subset)
        by_subset.setdefault(subset, []).append(p)
    if not by_subset:
        raise FileNotFoundError(f"no .arrow or .parquet files found under {arrow_root}")

    rng = np.random.default_rng(seed)
    offsets: list[int] = []
    lengths: list[int] = []
    n_channels_list: list[int] = []
    subset_ids: list[int] = []
    subset_names: list[str] = []
    subset_counts: dict[str, int] = {}
    n_mv_items = 0
    cur_offset = 0

    bin_path = out_dir / "values.bin"
    with open(bin_path, "wb") as bin_f:
        for subset_name, files in sorted(by_subset.items()):
            collected: list[np.ndarray] = []
            seen = 0
            cap_k = int(max_series_per_subset)

            def _reservoir_push(item: np.ndarray) -> None:
                nonlocal seen
                seen += 1
                if len(collected) < cap_k:
                    collected.append(item)
                else:
                    j = int(rng.integers(0, seen))
                    if j < cap_k:
                        collected[j] = item

            for fp in files:
                try:
                    table = _read_arrow_table(fp)
                except Exception as exc:  # pragma: no cover
                    print(f"warning: skipping unreadable {fp}: {exc}")
                    continue
                if "target" not in table.column_names:
                    continue
                col = table.column("target").combine_chunks()
                for mat in _arrow_target_items(col, preserve_multivariate=preserve_multivariate):
                    D, T = mat.shape
                    if T < min_length:
                        continue
                    # Filter valid channels
                    good_rows = []
                    for d in range(D):
                        row = mat[d]
                        finite = np.isfinite(row)
                        if int(finite.sum()) < 16:
                            continue
                        vals = row[finite]
                        if float(np.std(vals)) < 1e-8 or float(np.max(np.abs(vals))) > 1e11:
                            continue
                        good_rows.append(row)
                    if not good_rows:
                        continue
                    # Split wide multivariate items into groups of <= max_group_channels
                    cap = max(1, int(max_group_channels))
                    for ch_start in range(0, len(good_rows), cap):
                        grp = np.stack(good_rows[ch_start : ch_start + cap], axis=0)  # [C, T]
                        if T > max_length_per_series:
                            n_seg = min(4, T // max_length_per_series)
                            starts = np.linspace(0, T - max_length_per_series, n_seg, dtype=np.int64)
                            for st in starts:
                                seg = np.ascontiguousarray(grp[:, st : st + max_length_per_series], dtype=np.float32)
                                _reservoir_push(seg)
                        else:
                            _reservoir_push(np.ascontiguousarray(grp, dtype=np.float32))

            if not collected:
                continue

            sid = len(subset_names)
            subset_names.append(subset_name)
            subset_counts[subset_name] = len(collected)
            for arr in collected:
                C_i, T_i = arr.shape
                arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32, copy=False)
                bin_f.write(arr.tobytes())
                offsets.append(cur_offset)
                lengths.append(T_i)
                n_channels_list.append(C_i)
                subset_ids.append(sid)
                if C_i > 1:
                    n_mv_items += 1
                cur_offset += C_i * T_i

    if not offsets:
        raise RuntimeError(f"no valid time series extracted from {arrow_root}")

    np.savez(
        out_dir / "index.npz",
        offsets=np.asarray(offsets, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int32),
        n_channels=np.asarray(n_channels_list, dtype=np.int16),
        subset_ids=np.asarray(subset_ids, dtype=np.int32),
        subset_names=np.asarray(subset_names),
    )
    manifest = {
        "source": str(arrow_root),
        "n_subsets": len(subset_names),
        "n_series": len(offsets),
        "n_mv_items": n_mv_items,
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
        mv_prob: float = 0.0,
        max_mv_channels: int = 8,
    ) -> None:
        self.packed_dir = Path(packed_dir)
        self.config = config
        self.seed = int(seed if seed is not None else config.get("seed", 0))
        self.real_tsmixup_prob = float(real_tsmixup_prob)
        self.family_weight_power = float(family_weight_power)
        self.subsample_prob = float(subsample_prob)
        self.mv_prob = float(mv_prob)
        self.max_mv_channels = int(max_mv_channels)

        idx = np.load(self.packed_dir / "index.npz", allow_pickle=False)
        self.offsets = idx["offsets"]
        self.lengths = idx["lengths"]
        self.n_channels = idx["n_channels"] if "n_channels" in idx else np.ones(len(self.offsets), dtype=np.int16)
        self.subset_ids = idx["subset_ids"]
        raw_names = [str(s) for s in idx["subset_names"].tolist()]
        self.total_points = (
            int(self.offsets[-1] + int(self.n_channels[-1]) * int(self.lengths[-1])) if len(self.offsets) else 0
        )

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
        self._mv_by_subset: list[np.ndarray] = []
        self._subset_max_len = np.zeros(n_sub, dtype=np.int32)
        self._mv_subset_max_len = np.zeros(n_sub, dtype=np.int32)
        weights = np.zeros(n_sub, dtype=np.float64)
        mv_weights = np.zeros(n_sub, dtype=np.float64)
        for s in range(n_sub):
            ids = np.flatnonzero(fam_ids == s)
            self._by_subset.append(ids)
            if len(ids):
                self._subset_max_len[s] = int(self.lengths[ids].max())
                weights[s] = float(len(ids)) ** self.family_weight_power
            mv_ids = ids[self.n_channels[ids] > 1]
            self._mv_by_subset.append(mv_ids)
            if len(mv_ids):
                self._mv_subset_max_len[s] = int(self.lengths[mv_ids].max())
                mv_weights[s] = float(len(mv_ids)) ** self.family_weight_power
        self._subset_p = weights / weights.sum()
        self._has_mv = bool(mv_weights.sum() > 0)
        self._mv_subset_p = (mv_weights / mv_weights.sum()) if self._has_mv else np.zeros(n_sub, dtype=np.float64)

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

    def _pick_mv_item(self, rng: np.random.Generator, need_len: int) -> tuple[int, int]:
        eligible = np.flatnonzero(self._mv_subset_max_len >= need_len)
        if len(eligible) > 0:
            p = self._mv_subset_p[eligible]
            p = p / p.sum()
            sub = int(eligible[int(rng.choice(len(eligible), p=p))])
            pool = self._mv_by_subset[sub]
            for _ in range(6):
                si = int(pool[int(rng.integers(0, len(pool)))])
                if int(self.lengths[si]) >= need_len:
                    return si, sub
            long_pool = pool[self.lengths[pool] >= need_len]
            if len(long_pool) > 0:
                return int(long_pool[int(rng.integers(0, len(long_pool)))]), sub
        sub = int(rng.choice(len(self._mv_subset_p), p=self._mv_subset_p))
        pool = self._mv_by_subset[sub]
        return int(pool[int(rng.integers(0, len(pool)))]), sub

    def _read_channel_slice(self, si: int, ch: int, start: int, span: int) -> np.ndarray:
        T = int(self.lengths[si])
        off = int(self.offsets[si]) + ch * T
        return np.array(self.mm[off + start : off + start + span], dtype=np.float32, copy=True)

    def _decimate(self, raw: np.ndarray, stride: int, L_plus_H: int, rng: np.random.Generator) -> np.ndarray:
        """Multi-frequency downsampling: point decimation or physical block-mean aggregation.
        For larger strides (e.g. x7 daily->weekly, x24 hourly->daily, x30 daily->monthly),
        prefers block-mean aggregation (70%) matching how real D/W/M series are constructed."""
        if stride <= 1:
            return raw
        point_prob = 0.30 if stride >= 6 else 0.50
        if rng.random() < point_prob:
            return raw[::stride].copy()
        blk = raw.reshape(L_plus_H, stride)
        fin = np.isfinite(blk)
        cnt = fin.sum(axis=1)
        tot = np.where(fin, blk, 0.0).sum(axis=1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)

    def _slice_series(self, rng: np.random.Generator, si: int, L: int, H: int) -> tuple[np.ndarray, int, int] | None:
        T = int(self.lengths[si])
        D = int(self.n_channels[si])
        if T < 24:
            return None
        ch = int(rng.integers(0, D)) if D > 1 else 0
        stride = 1
        if self.subsample_prob > 0.0 and rng.random() < self.subsample_prob:
            cands = [s for s in (2, 3, 4, 6, 7, 8, 12, 24, 30) if T >= s * max(48, L + H)]
            if cands:
                stride = int(cands[int(rng.integers(0, len(cands)))])
        if stride > 1:
            span = stride * (L + H)
            start = int(rng.integers(0, T - span + 1))
            seg = self._decimate(self._read_channel_slice(si, ch, start, span), stride, L + H, rng)
        else:
            if T < L + H:
                H = max(6, min(H, T // 3))
                L = min(L, T - H)
                if L < 16 or H < 6:
                    return None
            origin = int(rng.integers(L, T - H + 1))
            seg = self._read_channel_slice(si, ch, origin - L, L + H)
        hist_fin = np.isfinite(seg[:L])
        fut_fin = np.isfinite(seg[L:])
        if int(hist_fin.sum()) < min(8, L) or not bool(fut_fin.any()):
            return None
        if float(np.std(seg[:L][hist_fin])) < 1e-8:
            return None
        return seg, L, H

    def _slice_mv_group(
        self, rng: np.random.Generator, si: int, L: int, H: int
    ) -> tuple[np.ndarray, int, int] | None:
        """Slice aligned [C, L+H] variates from a native multivariate real item."""
        T = int(self.lengths[si])
        D = int(self.n_channels[si])
        if T < 24 or D < 2:
            return None
        stride = 1
        if self.subsample_prob > 0.0 and rng.random() < self.subsample_prob:
            cands = [s for s in (2, 3, 4, 6) if T >= s * max(48, L + H)]
            if cands:
                stride = int(cands[int(rng.integers(0, len(cands)))])
        if stride > 1:
            span = stride * (L + H)
            start = int(rng.integers(0, T - span + 1))
        else:
            if T < L + H:
                H = max(6, min(H, T // 3))
                L = min(L, T - H)
                if L < 16 or H < 6:
                    return None
            span = L + H
            start = int(rng.integers(0, T - span + 1))

        C_pick = min(D, int(rng.integers(2, max(3, min(D, self.max_mv_channels) + 1))))
        chs = rng.choice(D, size=C_pick, replace=False)
        use_point_dec = bool(rng.random() < 0.5)
        rows = []
        for ch in chs:
            raw = self._read_channel_slice(si, int(ch), start, span)
            if stride > 1:
                if use_point_dec:
                    seg = raw[::stride].copy()
                else:
                    blk = raw.reshape(L + H, stride)
                    fin = np.isfinite(blk)
                    cnt = fin.sum(axis=1)
                    tot = np.where(fin, blk, 0.0).sum(axis=1)
                    seg = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)
            else:
                seg = raw
            hist_fin = np.isfinite(seg[:L])
            fut_fin = np.isfinite(seg[L:])
            if int(hist_fin.sum()) < min(8, L) or not bool(fut_fin.any()):
                continue
            if float(np.std(seg[:L][hist_fin])) < 1e-8:
                continue
            rows.append(seg)
        if len(rows) < 2:
            return None
        return np.stack(rows, axis=0), L, H

    def _mv_episode(
        self, sample_id: int, rng: np.random.Generator, rng_miss: np.random.Generator, L_req: int, H_req: int
    ) -> Episode | None:
        si, sub = self._pick_mv_item(rng, L_req + H_req)
        sliced = self._slice_mv_group(rng, si, L_req, H_req)
        if sliced is None:
            return None
        mat, L, H = sliced  # [C, L+H]
        C = mat.shape[0]
        # 30% decoy injection: replace 1 channel with an unrelated real series so GroupAttention
        # learns to ignore uncorrelated channels inside real multivariate groups too.
        decoy_injected = False
        if C >= 2 and rng.random() < 0.30:
            si_d, _ = self._pick_series(rng, L + H)
            if int(self.lengths[si_d]) >= L + H:
                s_d = self._slice_series(rng, si_d, L, H)
                if s_d is not None and s_d[1] == L and s_d[2] == H:
                    mat[int(rng.integers(0, C))] = s_d[0]
                    decoy_injected = True

        observed = np.zeros((C, L + H), dtype=bool)
        loss_mask = np.zeros((C, H), dtype=bool)
        values = np.zeros((C, L + H), dtype=np.float32)
        for c in range(C):
            seg = mat[c]
            fin_all = np.isfinite(seg)
            if rng.random() < 0.35:
                scale = float(log_uniform(rng, 0.1, 10.0))
                seg = np.where(fin_all, seg * scale, np.nan).astype(np.float32)
            observed[c, :L] = np.isfinite(seg[:L])
            if rng_miss.random() < 0.30:
                vis, _ = sample_history_missingness(
                    rng_miss, L, self.missingness, min_observed=min(self.min_history_observed, L)
                )
                cand = observed[c, :L] & vis
                if int(cand.sum()) >= 4:
                    observed[c, :L] = cand
            loss_mask[c] = np.isfinite(seg[L:])
            if not bool(loss_mask[c].any()) or int(observed[c, :L].sum()) < 1:
                return None
            values[c, :L] = np.where(observed[c, :L], seg[:L], 0.0)
            values[c, L:] = np.where(loss_mask[c], seg[L:], 0.0)

        ep = Episode(
            values=values,
            observed_mask=observed,
            loss_mask=loss_mask,
            roles=np.full(C, Role.TARGET, dtype=np.int8),
            context_length=L,
            prediction_length=H,
            origin=L,
            meta={
                "family": "real_pretrain_mv",
                "subset": self.subset_names[sub],
                "real_tsmixup": False,
                "decoy_injected": decoy_injected,
                "sample_id": int(sample_id),
            },
        )
        check_episode(ep)
        return ep

    def episode(self, sample_id: int, context_bucket: int | None = None) -> Episode:
        last_err: Exception | None = None
        for attempt in range(12):
            rng = sample_rng(self.seed, "train/real", sample_id, REAL_EP_STREAM + 16 * attempt)
            rng_miss = sample_rng(self.seed, "train/real", sample_id, REAL_MISS_STREAM + 16 * attempt)
            L_req, H_req = self._draw_lh(rng, context_bucket)
            if self.mv_prob > 0.0 and self._has_mv and rng.random() < self.mv_prob:
                try:
                    mv_ep = self._mv_episode(sample_id, rng, rng_miss, L_req, H_req)
                    if mv_ep is not None:
                        return mv_ep
                except ContractError as err:
                    last_err = err
                    continue
            si, sub = self._pick_series(rng, L_req + H_req)
            sliced = self._slice_series(rng, si, L_req, H_req)
            if sliced is None:
                continue
            seg, L, H = sliced
            mixup_used = False

            # Optional Real-TSMixup: convex Dirichlet mixture of 2 or 3 standardized real windows
            if self.real_tsmixup_prob > 0.0 and rng.random() < self.real_tsmixup_prob:
                k_mix = 3 if rng.random() < 0.35 else 2
                parts = [seg]
                for _ in range(k_mix - 1):
                    si_m, _ = self._pick_series(rng, L + H)
                    if int(self.lengths[si_m]) >= L + H:
                        sm = self._slice_series(rng, si_m, L, H)
                        if sm is not None and sm[1] == L and sm[2] == H:
                            parts.append(sm[0])
                if len(parts) >= 2:
                    both_hist = np.ones(L, dtype=bool)
                    both_fut = np.ones(H, dtype=bool)
                    for a in parts:
                        both_hist &= np.isfinite(a[:L])
                        both_fut &= np.isfinite(a[L:])
                    if int(both_hist.sum()) >= min(16, L) and bool(both_fut.any()):
                        zs = []
                        for a in parts:
                            f_a = np.isfinite(a[:L])
                            ma, sa = float(np.mean(a[:L][f_a])), float(np.std(a[:L][f_a])) or 1.0
                            zs.append((a - ma) / sa)
                        ws = rng.dirichlet(np.full(len(zs), 1.3))
                        seg = sum(float(w) * z for w, z in zip(ws, zs)).astype(np.float32)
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
