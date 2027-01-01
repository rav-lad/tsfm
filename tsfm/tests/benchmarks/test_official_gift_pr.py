"""Unit tests for the official GIFT-Eval PR scorer & CSV/config hygiene validator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).parents[2] / "scripts"
REF_DIR = Path(__file__).parents[2] / "benchmarks" / "gift_eval" / "reference"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from score_gift_official_pr import (  # noqa: E402
    MED_LONG_DATASETS,
    OFFICIAL_CSV_HEADER,
    PRETTY_NAMES,
    QUANTILE_KEYS,
    SHORT_DATASETS,
    build_config_json,
    load_npz_predictions,
    load_reference_csv,
    official_config_name,
    validate_official_csv,
)


def test_official_97_config_names_match_seasonal_naive_reference_exact():
    props = json.loads((REF_DIR / "dataset_properties.json").read_text(encoding="utf-8"))
    snaive = load_reference_csv(REF_DIR / "Seasonal_Naive.csv")
    assert len(snaive) == 97

    all_pairs = [(ds, "short") for ds in SHORT_DATASETS]
    for ds in MED_LONG_DATASETS:
        all_pairs.append((ds, "medium"))
        all_pairs.append((ds, "long"))
    assert len(all_pairs) == 97

    built = set()
    for ds_name, term in all_pairs:
        base_key = ds_name.split("/", 1)[0]
        pretty_key = PRETTY_NAMES.get(base_key, base_key).lower()
        cfg = official_config_name(ds_name, props[pretty_key]["frequency"], term)
        built.add(cfg)

    assert built == set(snaive.keys()), f"Diff: {built ^ set(snaive.keys())}"


def test_npz_loading_alignment_and_strict_checks(tmp_path):
    npz_path = tmp_path / "ett1__H__short.npz"
    ids = np.array(["item0_dim0@100", "item0_dim1@100", "item0_dim0@148"])
    point = np.ones((3, 48), dtype=np.float32) * 2.0
    quantiles = np.tile(np.linspace(1.0, 3.0, 9, dtype=np.float32)[None, None, :], (3, 48, 1))
    np.savez_compressed(npz_path, ids=ids, point=point, quantiles=quantiles)

    by_id, pt, q = load_npz_predictions(npz_path)
    assert by_id == {"item0_dim0@100": 0, "item0_dim1@100": 1, "item0_dim0@148": 2}
    assert pt.shape == (3, 48) and q.shape == (3, 48, len(QUANTILE_KEYS))

    # Reject non-finite forecast arrays
    bad_q = quantiles.copy()
    bad_q[1, 3, 4] = np.nan
    bad_path = tmp_path / "bad.npz"
    np.savez_compressed(bad_path, ids=ids, point=point, quantiles=bad_q)
    with pytest.raises(ValueError, match="non-finite"):
        load_npz_predictions(bad_path)

    # Reject duplicate instance keys
    dup_path = tmp_path / "dup.npz"
    np.savez_compressed(dup_path, ids=np.array(["a@10", "a@10", "b@10"]), point=point, quantiles=quantiles)
    with pytest.raises(ValueError, match="duplicate"):
        load_npz_predictions(dup_path)


def test_validate_official_csv_and_config_json(tmp_path):
    snaive = load_reference_csv(REF_DIR / "Seasonal_Naive.csv")
    # Bundled Timestral-28M.csv MUST pass our strict PR validator!
    res = validate_official_csv(REF_DIR / "Timestral-28M.csv", expected_datasets=set(snaive.keys()))
    assert res == {"n_rows": 97, "n_cols": 15, "all_finite": True}

    # Missing a row MUST fail validator
    trunc_csv = tmp_path / "trunc.csv"
    with open(REF_DIR / "Timestral-28M.csv", encoding="utf-8") as src, open(trunc_csv, "w", newline="", encoding="utf-8") as dst:
        rows = list(csv.reader(src))
        csv.writer(dst).writerows(rows[:-1])
    with pytest.raises(ValueError, match="97"):
        validate_official_csv(trunc_csv, expected_datasets=set(snaive.keys()))

    cfg = build_config_json("TSFM-v8.2-10M", model_type="zero-shot", org="Independent")
    assert set(cfg.keys()) == {
        "model", "model_type", "model_dtype", "model_link",
        "code_link", "org", "testdata_leakage", "replication_code_available",
    }
    assert cfg["model_type"] == "zero-shot" and cfg["testdata_leakage"] == "No"
    assert len(OFFICIAL_CSV_HEADER) == 15
