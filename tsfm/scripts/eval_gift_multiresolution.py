"""Evaluate the frozen multiresolution candidate on GIFT with resumable per-config output."""
import argparse
import csv
from pathlib import Path

import torch

from eval_gift import FIELDS, _report
from tsfm.benchmarks.gift_eval import all_configs, run
from tsfm.benchmarks.multiresolution import multiresolution_predictor
from tsfm.benchmarks.predictor import model_predictor
from tsfm.training.trainer import load_model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path, help="unique output directory for this checkpoint")
    a = p.parse_args()
    torch.set_num_threads(4)
    predictor = multiresolution_predictor(model_predictor(load_model(a.checkpoint), batch_size=32,
                                           max_context=2048, full_horizon=True, symmetric=True))
    a.output.mkdir(parents=True, exist_ok=True)
    source = a.output / "checkpoint.txt"
    checkpoint = str(a.checkpoint.resolve())
    if source.exists() and source.read_text() != checkpoint:
        raise ValueError("Output belongs to another checkpoint")
    source.write_text(checkpoint)
    rows = []
    for cfg in all_configs():
        path = a.output / (cfg.config_name.replace("/", "_") + ".csv")
        if path.exists():
            with path.open(newline="") as f:
                row, = csv.DictReader(f)
            assert row["dataset"] == cfg.config_name
            row["MASE"] = float(row["MASE"])
        else:
            row, = run(a.root, predictor, [cfg])
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerow(row)
            tmp.replace(path)
        rows.append(row)
    assert len({r["dataset"] for r in rows}) == 97
    (a.output / "summary.md").write_text(_report("N3-long multiresolution", rows, False), encoding="utf-8")
