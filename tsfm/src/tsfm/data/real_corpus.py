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


def _is_numeric_list_type(t: pa.DataType) -> bool:
    """True if ``t`` is a PyArrow list (or nested list) whose innermost scalar is numeric."""
    if not (pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)):
        return False
    cur = t.value_type
    while pa.types.is_list(cur) or pa.types.is_large_list(cur) or pa.types.is_fixed_size_list(cur):
        cur = cur.value_type
    return bool(pa.types.is_floating(cur) or pa.types.is_integer(cur))


_NON_TARGET_COLS = frozenset({"id", "item_id", "timestamp", "timestamps", "start", "freq", "category", "domain"})


def _parquet_target_columns(schema: pa.Schema) -> list[str]:
    """Return target sequence column(s) for a Parquet file (supports named weather/sensor columns like ushcn_daily)."""
    names = list(schema.names)
    if "target" in names:
        return ["target"]
    cols = []
    for f in schema:
        if f.name.lower() in _NON_TARGET_COLS:
            continue
        if _is_numeric_list_type(f.type):
            cols.append(f.name)
    return cols


def _read_arrow_table(path: Path) -> pa.Table:
    """Read a HuggingFace Arrow IPC stream/file or Parquet file (target/numeric list cols + time metadata)."""
    if path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(str(path))
        cols = _parquet_target_columns(pf.schema_arrow)
        if not cols:
            return pa.table({})
        meta_cols = [c for c in ("start", "freq", "timestamp") if c in pf.schema_arrow.names and c not in cols]
        return pf.read(columns=cols + meta_cols)
    with pa.memory_map(str(path), "r") as mm:
        try:
            return pa.ipc.open_stream(mm).read_all()
        except pa.ArrowInvalid:
            mm.seek(0)
            return pa.ipc.open_file(mm).read_all()


def _to_epoch_seconds(val: Any) -> float:
    """Convert a Python/pandas/datetime timestamp into UNIX epoch seconds (NaN on failure)."""
    if val is None:
        return float("nan")
    try:
        if isinstance(val, (int, float, np.integer, np.floating)):
            v = float(val)
            if abs(v) > 1e14:  # ns
                return v / 1e9
            if abs(v) > 1e11:  # ms
                return v / 1e3
            return v
        import pandas as pd

        ts = pd.Timestamp(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return float(ts.value) / 1e9
    except Exception:  # noqa: BLE001
        return float("nan")


def _extract_row_time_meta(table: pa.Table) -> tuple[list[float], list[float]]:
    """Extract per-row ``(start_epoch_s, freq_seconds)`` from Arrow/Parquet table if available."""
    from tsfm.models.calendar import approx_freq_seconds

    n = table.num_rows
    starts = [float("nan")] * n
    dts = [float("nan")] * n
    names = set(table.column_names)
    if "start" in names:
        raw_s = table.column("start").to_pylist()
        starts = [_to_epoch_seconds(v) for v in raw_s]
    if "freq" in names:
        raw_f = table.column("freq").to_pylist()
        dts = [approx_freq_seconds(str(v))[2] if v else float("nan") for v in raw_f]
    if "timestamp" in names and (all(not np.isfinite(s) for s in starts) or all(not np.isfinite(d) for d in dts)):
        ts_col = table.column("timestamp")
        for i in range(n):
            seq = ts_col[i].as_py()
            if isinstance(seq, list) and len(seq) >= 2:
                t0 = _to_epoch_seconds(seq[0])
                t1 = _to_epoch_seconds(seq[1])
                if not np.isfinite(starts[i]):
                    starts[i] = t0
                if not np.isfinite(dts[i]) and np.isfinite(t0) and np.isfinite(t1) and t1 > t0:
                    dts[i] = t1 - t0
    return starts, dts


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
    start_epochs: list[float] = []
    freq_secs: list[float] = []
    subset_names: list[str] = []
    subset_counts: dict[str, int] = {}
    n_mv_items = 0
    cur_offset = 0

    bin_path = out_dir / "values.bin"
    with open(bin_path, "wb") as bin_f:
        for subset_name, files in sorted(by_subset.items()):
            collected: list[tuple[np.ndarray, float, float]] = []
            seen = 0
            cap_k = int(max_series_per_subset)

            def _reservoir_push(item: np.ndarray, st_ep: float, dt_s: float) -> None:
                nonlocal seen
                seen += 1
                entry = (item, st_ep, dt_s)
                if len(collected) < cap_k:
                    collected.append(entry)
                else:
                    j = int(rng.integers(0, seen))
                    if j < cap_k:
                        collected[j] = entry

            for fp in files:
                try:
                    table = _read_arrow_table(fp)
                except Exception as exc:  # pragma: no cover
                    print(f"warning: skipping unreadable {fp}: {exc}")
                    continue
                target_cols = ["target"] if "target" in table.column_names else [
                    f.name for f in table.schema
                    if f.name.lower() not in _NON_TARGET_COLS and _is_numeric_list_type(f.type)
                ]
                if not target_cols:
                    continue
                row_starts, row_dts = _extract_row_time_meta(table)
                raw_items_meta: list[tuple[np.ndarray, float, float]] = []
                if preserve_multivariate and len(target_cols) > 1:
                    col_lists = [_arrow_target_rows(table.column(c).combine_chunks()) for c in target_cols]
                    n_rows = min(len(cl) for cl in col_lists)
                    for r_i in range(n_rows):
                        vecs = [col_lists[c_i][r_i] for c_i in range(len(target_cols))]
                        st_r = row_starts[r_i] if r_i < len(row_starts) else float("nan")
                        dt_r = row_dts[r_i] if r_i < len(row_dts) else float("nan")
                        t0 = len(vecs[0])
                        if all(len(v) == t0 for v in vecs):
                            raw_items_meta.append((np.stack(vecs, axis=0), st_r, dt_r))
                        else:
                            for v in vecs:
                                raw_items_meta.append((v[None, :], st_r, dt_r))
                else:
                    for cname in target_cols:
                        col = table.column(cname).combine_chunks()
                        arr_items = _arrow_target_items(col, preserve_multivariate=preserve_multivariate)
                        if len(arr_items) == len(row_starts):
                            for r_i, mat in enumerate(arr_items):
                                raw_items_meta.append((mat, row_starts[r_i], row_dts[r_i]))
                        else:
                            dt0 = row_dts[0] if row_dts else float("nan")
                            st0 = row_starts[0] if row_starts else float("nan")
                            for mat in arr_items:
                                raw_items_meta.append((mat, st0, dt0))
                for mat, st_ep, dt_s in raw_items_meta:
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
                        if float(np.max(np.abs(vals))) > 1e11 or float(np.std(vals, dtype=np.float64)) < 1e-8:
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
                            starts_idx = np.linspace(0, T - max_length_per_series, n_seg, dtype=np.int64)
                            for st in starts_idx:
                                seg = np.ascontiguousarray(grp[:, st : st + max_length_per_series], dtype=np.float32)
                                seg_ep = (st_ep + float(st) * dt_s) if (np.isfinite(st_ep) and np.isfinite(dt_s)) else float("nan")
                                _reservoir_push(seg, seg_ep, dt_s)
                        else:
                            _reservoir_push(np.ascontiguousarray(grp, dtype=np.float32), st_ep, dt_s)

            if not collected:
                continue

            sid = len(subset_names)
            subset_names.append(subset_name)
            subset_counts[subset_name] = len(collected)
            for arr, st_ep, dt_s in collected:
                C_i, T_i = arr.shape
                arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32, copy=False)
                bin_f.write(arr.tobytes())
                offsets.append(cur_offset)
                lengths.append(T_i)
                n_channels_list.append(C_i)
                subset_ids.append(sid)
                start_epochs.append(st_ep)
                freq_secs.append(dt_s)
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
        start_epoch_s=np.asarray(start_epochs, dtype=np.float64),
        freq_seconds=np.asarray(freq_secs, dtype=np.float32),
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
        reverso_aug_prob: float = 0.0,
    ) -> None:
        self.packed_dir = Path(packed_dir)
        self.config = config
        self.seed = int(seed if seed is not None else config.get("seed", 0))
        self.real_tsmixup_prob = float(real_tsmixup_prob)
        self.family_weight_power = float(family_weight_power)
        self.subsample_prob = float(subsample_prob)
        self.mv_prob = float(mv_prob)
        self.max_mv_channels = int(max_mv_channels)
        self.reverso_aug_prob = float(reverso_aug_prob)
        self.emit_calendar = bool(config.get("calendar_features", False))

        idx = np.load(self.packed_dir / "index.npz", allow_pickle=False)
        self.offsets = idx["offsets"]
        self.lengths = idx["lengths"]
        self.n_channels = idx["n_channels"] if "n_channels" in idx else np.ones(len(self.offsets), dtype=np.int16)
        self.subset_ids = idx["subset_ids"]
        self.start_epoch_s = idx["start_epoch_s"] if "start_epoch_s" in idx else np.full(len(self.offsets), np.nan, dtype=np.float64)
        self.freq_seconds = idx["freq_seconds"] if "freq_seconds" in idx else np.full(len(self.offsets), np.nan, dtype=np.float32)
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

    def _slice_series(
        self, rng: np.random.Generator, si: int, L: int, H: int
    ) -> tuple[np.ndarray, int, int, int, int] | None:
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
            start = origin - L
            seg = self._read_channel_slice(si, ch, start, L + H)
        hist_fin = np.isfinite(seg[:L])
        fut_fin = np.isfinite(seg[L:])
        if int(hist_fin.sum()) < min(8, L) or not bool(fut_fin.any()):
            return None
        if float(np.std(seg[:L][hist_fin])) < 1e-8:
            return None
        return seg, L, H, start, stride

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
            seg, L, H, start_idx, stride_used = sliced
            mixup_used = False
            flipped_x = False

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

            # Reverso Algorithm 4 augmentations (arXiv:2602.17634): flip-x, amplitude modulation, censoring
            if self.reverso_aug_prob > 0.0:
                if rng.random() < 0.15 * self.reverso_aug_prob:
                    seg = seg[::-1].copy()
                    fin_all = np.isfinite(seg)
                    flipped_x = True
                if rng.random() < 0.25 * self.reverso_aug_prob:
                    T_seg = len(seg)
                    cp = int(rng.integers(max(1, T_seg // 5), max(2, 4 * T_seg // 5)))
                    y1, y2, y3 = np.clip(rng.normal(1.0, 0.35, 3), 0.3, 2.2)
                    env = np.interp(np.arange(T_seg), [0, cp, T_seg - 1], [y1, y2, y3]).astype(np.float32)
                    seg = np.where(fin_all, seg * env, np.nan).astype(np.float32)
                if rng.random() < 0.12 * self.reverso_aug_prob:
                    obs_vals = seg[fin_all]
                    if obs_vals.size >= 16:
                        if rng.random() < 0.5:
                            thr = float(np.quantile(obs_vals, rng.uniform(0.85, 0.98)))
                            seg = np.where(fin_all, np.minimum(seg, thr), np.nan).astype(np.float32)
                        else:
                            thr = float(np.quantile(obs_vals, rng.uniform(0.02, 0.15)))
                            seg = np.where(fin_all, np.maximum(seg, thr), np.nan).astype(np.float32)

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

            cal_feats = None
            if self.emit_calendar and not mixup_used and not flipped_x:
                st_ep = float(self.start_epoch_s[si])
                dt_s = float(self.freq_seconds[si])
                if np.isfinite(st_ep) and np.isfinite(dt_s) and dt_s > 0.0:
                    from tsfm.models.calendar import (
                        MIN_CALENDAR_DT_S,
                        MIN_REAL_EPOCH_S,
                        calendar_features_from_epoch_s,
                        calendar_features_monthly_steps,
                    )

                    eff_dt = dt_s * float(stride_used)
                    if st_ep >= MIN_REAL_EPOCH_S and MIN_CALENDAR_DT_S <= eff_dt < 360.0 * 86400.0:
                        if 27.0 * 86400.0 <= dt_s <= 32.0 * 86400.0:
                            cal_feats = calendar_features_monthly_steps(st_ep, start_idx, L + H, stride=stride_used)
                        else:
                            ep_vec = st_ep + (float(start_idx) + np.arange(L + H, dtype=np.float64) * float(stride_used)) * dt_s
                            cal_feats = calendar_features_from_epoch_s(ep_vec, eff_dt)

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
                calendar_features=cal_feats,
            )
            try:
                check_episode(ep)
                return ep
            except ContractError as err:
                last_err = err
        raise RuntimeError(f"real sample {sample_id}: failed after 12 attempts") from last_err
