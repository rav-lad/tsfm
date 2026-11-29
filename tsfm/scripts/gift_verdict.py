"""Verify a complete GIFT score file against the full-precision 5M reference."""
import argparse
import csv
import math
from pathlib import Path

from tsfm.benchmarks.gift_eval import load_reference


def verdict(path):
    reference = load_reference("Timestral-5M")
    naive = load_reference("Seasonal_Naive")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    scores = {r["dataset"]: float(r["MASE"]) for r in rows}
    if len(rows) != 97 or len(scores) != 97 or scores.keys() != reference.keys() or scores.keys() != naive.keys():
        raise ValueError("Expected one result for every official configuration")
    if not all(math.isfinite(v) and v > 0 for v in scores.values()):
        raise ValueError("Invalid MASE")
    def relative(values):
        return math.exp(math.fsum(math.log(values[k] / naive[k]["MASE"]) for k in sorted(scores)) / len(scores))
    result = relative(scores)
    target = relative({k: r["MASE"] for k, r in reference.items()})
    return result, target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    a = p.parse_args()
    result, target = verdict(a.file)
    print(f"candidate={result:.9f} Timestral-5M={target:.9f} ratio={result/target:.9f} wins={result < target}")
