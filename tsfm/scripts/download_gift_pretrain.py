"""Download a diverse, budget-capped slice of Salesforce/GiftEvalPretrain and pack it
into a memory-mapped binary corpus for fast zero-leak hybrid training.

    python scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain \
        --packed-dir data/gift_eval_pretrain_packed \
        --max-total-gb 10.0 --max-mb-per-subset 200 --max-shards-per-subset 2

Smallest subsets are selected first so every diverse real-world dataset across all 7 domains
and 13 frequencies is represented while huge climate grids (era5/cmip6) stay capped.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from tsfm.data.real_corpus import corpus_family, pack_arrow_corpus

REPO_ID = "Salesforce/GiftEvalPretrain"
CHRONOS_REPO_ID = "autogluon/chronos_datasets"

# Strictly verified zero-leak whitelist from autogluon/chronos_datasets (ZERO overlap with any
# of the 28 GIFT-Eval datasets, AND absent from Salesforce/GiftEvalPretrain).
CHRONOS_CLEAN_WHITELIST: tuple[str, ...] = (
    "dominick",
    "wiki_daily_100k",
    "ushcn_daily",
    "mexico_city_bikes",
    "ercot",
    "exchange_rate",
    "weatherbench_weekly",
    "weatherbench_daily",
)


def select_chronos_clean_shards(
    weather_daily_max_mb: float = 2500.0,
) -> tuple[list[str], dict[str, int]]:
    """Select parquet files from the strictly zero-leak CHRONOS_CLEAN_WHITELIST."""
    api = HfApi()
    by_sub: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sub in CHRONOS_CLEAN_WHITELIST:
        for item in api.list_repo_tree(CHRONOS_REPO_ID, path_in_repo=sub, repo_type="dataset", recursive=True):
            path = getattr(item, "path", "")
            size = int(getattr(item, "size", 0) or 0)
            if path.endswith(".parquet") and size > 0:
                by_sub[sub].append((path, size))

    selected: list[str] = []
    sub_bytes: dict[str, int] = {}
    cap_wd = int(weather_daily_max_mb * (1024**2))
    for sub in CHRONOS_CLEAN_WHITELIST:
        shards = sorted(by_sub.get(sub, []), key=lambda p: p[0])
        if not shards:
            continue
        if sub == "weatherbench_daily":
            # Spread picks evenly across shards up to cap_wd
            est_n = max(1, min(len(shards), int(cap_wd // max(1, shards[0][1]))))
            idxs = [int(round(i * (len(shards) - 1) / max(1, est_n - 1))) for i in range(est_n)]
            shards = [shards[i] for i in dict.fromkeys(idxs)]
        taken = 0
        for path, sz in shards:
            if sub == "weatherbench_daily" and taken > 0 and taken + sz > cap_wd:
                break
            selected.append(path)
            taken += sz
        sub_bytes[f"chronos_{sub}"] = taken
    tot_gb = sum(sub_bytes.values()) / (1024**3)
    print(f"selected {len(selected)} clean zero-leak chronos shards across {len(sub_bytes)} families ({tot_gb:.2f} GB)")
    return selected, sub_bytes


def select_shards(
    max_total_gb: float,
    max_mb_per_subset: float,
    max_shards_per_subset: int,
    climate_max_mb: float | None = None,
) -> tuple[list[str], dict[str, int]]:
    api = HfApi()
    by_family: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for item in api.list_repo_tree(REPO_ID, repo_type="dataset", recursive=True):
        path = getattr(item, "path", "")
        size = int(getattr(item, "size", 0) or 0)
        if not path.endswith(".arrow"):
            continue
        raw_subset = path.split("/", 1)[0] if "/" in path else "root"
        family = corpus_family(raw_subset)
        by_family[family].append((path, size))

    if not by_family:
        raise RuntimeError(f"no .arrow shards discovered in {REPO_ID}")

    # Sort canonical families by total size (non-climate first) so every diverse dataset
    # (energy, traffic, retail, finance, health, cloudops) gets 100% coverage before giant grids.
    family_order = sorted(
        by_family.items(),
        key=lambda kv: (kv[0] in ("cmip6", "era5"), sum(sz for _, sz in kv[1]), kv[0]),
    )
    max_total_bytes = int(max_total_gb * (1024**3))
    max_sub_bytes = int(max_mb_per_subset * (1024**2))
    clim_bytes = int(climate_max_mb * (1024**2)) if climate_max_mb is not None else max_sub_bytes

    selected: list[str] = []
    fam_bytes: dict[str, int] = {}
    total_bytes = 0

    for family, shards in family_order:
        cap_bytes = clim_bytes if family in ("cmip6", "era5") else max_sub_bytes
        # Spread picks across sorted shards (e.g. earliest & latest years for era5/cmip6/largest)
        shards.sort(key=lambda pair: pair[0])
        if len(shards) > max_shards_per_subset:
            idxs = [int(round(i * (len(shards) - 1) / max(1, max_shards_per_subset - 1)))
                    for i in range(max_shards_per_subset)]
            shards = [shards[i] for i in dict.fromkeys(idxs)]
        taken_sub = 0
        taken_cnt = 0
        for path, size in shards:
            if taken_cnt >= max_shards_per_subset:
                break
            if taken_cnt > 0 and taken_sub + size > cap_bytes:
                break
            if total_bytes + size > max_total_bytes:
                if taken_cnt > 0 or size > 32 * 1024 * 1024:
                    break
            selected.append(path)
            taken_sub += size
            taken_cnt += 1
            total_bytes += size
        if taken_cnt > 0:
            fam_bytes[family] = taken_sub

    print(
        f"selected {len(selected)} shards across {len(fam_bytes)}/{len(by_family)} families "
        f"({total_bytes / (1024**3):.2f} GB)"
    )
    return selected, fam_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrow-dir", default="data/gift_eval_pretrain")
    ap.add_argument("--packed-dir", default="data/gift_eval_pretrain_packed")
    ap.add_argument("--max-total-gb", type=float, default=10.0)
    ap.add_argument("--max-mb-per-subset", type=float, default=200.0)
    ap.add_argument("--max-shards-per-subset", type=int, default=2)
    ap.add_argument("--max-series-per-subset", type=int, default=25_000)
    ap.add_argument("--climate-max-mb", type=float, default=None,
                    help="separate per-family MB cap for giant climate grids (cmip6/era5)")
    ap.add_argument("--include-chronos-clean", action="store_true",
                    help="also download strictly zero-leak whitelisted subsets from autogluon/chronos_datasets")
    ap.add_argument("--chronos-weather-max-mb", type=float, default=2500.0,
                    help="MB cap for chronos weatherbench_daily when --include-chronos-clean is set")
    ap.add_argument("--preserve-multivariate", action="store_true",
                    help="keep native 2D [D, T] multivariate items intact instead of flattening")
    ap.add_argument("--max-group-channels", type=int, default=16)
    ap.add_argument("--delete-arrow-after-pack", action="store_true",
                    help="delete downloaded raw .arrow shards after packed memmap is written")
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    packed_dir = Path(args.packed_dir)
    if (packed_dir / "manifest.json").exists() and not args.force:
        print(f"packed corpus already exists at {packed_dir / 'manifest.json'}")
        return

    arrow_dir = Path(args.arrow_dir)
    if not args.pack_only:
        selected, sub_bytes = select_shards(
            max_total_gb=args.max_total_gb,
            max_mb_per_subset=args.max_mb_per_subset,
            max_shards_per_subset=args.max_shards_per_subset,
            climate_max_mb=args.climate_max_mb,
        )
        arrow_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            REPO_ID,
            repo_type="dataset",
            local_dir=str(arrow_dir),
            allow_patterns=selected,
        )
        chronos_bytes: dict[str, int] = {}
        if args.include_chronos_clean:
            c_sel, chronos_bytes = select_chronos_clean_shards(weather_daily_max_mb=args.chronos_weather_max_mb)
            c_root = arrow_dir / "_chronos_raw"
            c_root.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                CHRONOS_REPO_ID,
                repo_type="dataset",
                local_dir=str(c_root),
                allow_patterns=c_sel,
            )
            # Move each whitelisted folder to <arrow_dir>/chronos_<subname> so provenance is explicit!
            for sub in CHRONOS_CLEAN_WHITELIST:
                src_sub = c_root / sub
                if src_sub.exists():
                    dst_sub = arrow_dir / f"chronos_{sub}"
                    if dst_sub.exists():
                        shutil.rmtree(dst_sub)
                    shutil.move(str(src_sub), str(dst_sub))
            shutil.rmtree(c_root, ignore_errors=True)
        (arrow_dir / "download_manifest.json").write_text(
            json.dumps(
                {
                    "repo_id": REPO_ID,
                    "n_shards": len(selected),
                    "subsets": sub_bytes,
                    "chronos_clean_repo": CHRONOS_REPO_ID if args.include_chronos_clean else None,
                    "chronos_clean_subsets": chronos_bytes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    manifest = pack_arrow_corpus(
        arrow_root=arrow_dir,
        out_dir=packed_dir,
        max_series_per_subset=args.max_series_per_subset,
        preserve_multivariate=args.preserve_multivariate,
        max_group_channels=args.max_group_channels,
    )
    print(
        f"packed {manifest['n_series']:,} items ({manifest.get('n_mv_items', 0):,} multivariate) "
        f"across {manifest['n_subsets']} subsets ({manifest['size_mb']:.1f} MB) -> {packed_dir}"
    )
    if args.delete_arrow_after_pack and arrow_dir.exists():
        shutil.rmtree(arrow_dir)
        print(f"deleted raw arrow cache {arrow_dir}")


if __name__ == "__main__":
    main()
