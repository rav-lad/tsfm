"""Cycle 15, step 1: inventory of the auxiliary information (past covariates and synchronized target
channels) in the GIFT-Eval data our harness reads, for the 97 configurations. Dev split only: test
labels are never read (the dev series stop before each series' test region, as in load_task).

    python scripts/c15_inventory.py        # -> reports/research/15_covariates/inventory.{md,json}

Per config:
- past_feat_dynamic_real: presence, dimension, length vs target, missing share in the dev contexts,
  share of channels that are constant over the dev context;
- target channels of the same record (fixed_size_list target, split by MultivariateToUnivariate into
  ``<item>_dim<d>``): number of channels, whether ids / start / length are shared (alignment);
- auxiliary history available at each dev origin: the auxiliary channels of a record have the same
  start and length as its target, so their history at an origin is the target's context length
  (reported: median, min) and its observed share.

Univariate-row datasets are not grouped: rows of a panel (electricity meters, sensors, stations,
shops ...) are separate systems. A grouping is accepted only when the record itself carries the
channels (one arrow row = one system).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.benchmarks.gift_eval import (  # noqa: E402
    DEV_MAX_WINDOW, DEV_MIN_CONTEXT, M4_PRED_LENGTH_MAP, MAX_WINDOW, PRED_LENGTH_MAP, TERMS, TEST_SPLIT,
    _rows, all_configs, parse_freq,
)

OUT = ROOT / "reports/research/15_covariates"
B_TEST = (0.7671160220, 0.5366484652)  # B mean test rel. MASE / WQL (gate_c14 thresholds, exact)


def table(cfg) -> pa.Table:
    files = sorted((ROOT / "data/gift_eval" / cfg.name).glob("data-*.arrow"))
    return pa.concat_tables(pa.ipc.open_stream(f).read_all() for f in files)


def dev_cuts(cfg, lengths: list[int], freq: str) -> tuple[int, list[list[int]]]:
    """Same arithmetic as load_task(split='dev'): per record, the dev origins (cut indices)."""
    _, base = parse_freq(freq)
    pl = TERMS[cfg.term] * (M4_PRED_LENGTH_MAP[base] if "m4" in cfg.name else PRED_LENGTH_MAP[base])
    min_len = min(lengths)
    w_test = 1 if "m4" in cfg.name else min(max(1, math.ceil(TEST_SPLIT * min_len / pl)), MAX_WINDOW)
    dev_len = [n - pl * w_test for n in lengths]
    dmin = min(dev_len)
    w = 1 if "m4" in cfg.name else min(max(1, math.ceil(TEST_SPLIT * dmin / pl)), DEV_MAX_WINDOW)
    cuts = [[n - pl * (w - k) for k in range(w)] if n - pl * w >= DEV_MIN_CONTEXT else [] for n in dev_len]
    return pl, cuts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    rows = []
    for cfg in all_configs():
        if cfg.name not in cache:
            t = table(cfg)
            tgt = t.column("target").combine_chunks()
            targets = _rows(tgt)
            n_ch = int(targets[0].shape[0]) if targets[0].ndim == 2 else 1
            pf = _rows(t.column("past_feat_dynamic_real").combine_chunks()) if "past_feat_dynamic_real" in t.schema.names else None
            lengths = [x.shape[-1] for x in targets]
            info = {"records": t.num_rows, "target_channels": n_ch, "freq": t.column("freq")[0].as_py(),
                    "past_feat_dim": int(pf[0].shape[0]) if pf is not None else 0,
                    "same_start": len(set(t.column("start").to_pylist())) == 1,
                    "targets": targets, "pf": pf, "lengths": lengths}
            if pf is not None:
                info["pf_len_equal"] = all(p.shape[-1] == n for p, n in zip(pf, lengths))
            cache[cfg.name] = info
        info = cache[cfg.name]
        pl, cuts = dev_cuts(cfg, info["lengths"], info["freq"])
        n_aux_tgt = info["target_channels"] - 1  # other channels of the same record, per evaluated series
        n_pf = info["past_feat_dim"]
        ctx_len, aux_obs, pf_const, n_inst = [], [], [], 0
        for r, cs in enumerate(cuts):
            for cut in cs:
                n_inst += info["target_channels"]
                ctx_len.append(cut)
                aux = []
                if n_aux_tgt:
                    x = info["targets"][r]
                    aux.append(x[:, :cut])
                if n_pf:
                    p = info["pf"][r][:, :cut]
                    aux.append(p)
                    sd = np.nanstd(p, axis=1)
                    pf_const.append(float(np.mean(~(sd > 0))))
                if aux:
                    a = np.concatenate(aux, 0)
                    aux_obs.append(float(np.isfinite(a).mean()))
        rows.append({
            "config": cfg.config_name, "term": cfg.term, "records": info["records"],
            "target_channels": info["target_channels"], "past_feat_dim": n_pf,
            "aux_per_target": n_aux_tgt + n_pf, "aligned": bool(info["same_start"] and info.get("pf_len_equal", True)),
            "pf_len_equal": info.get("pf_len_equal"), "prediction_length": pl, "dev_instances": n_inst,
            "dev_ctx_median": float(np.median(ctx_len)) if ctx_len else 0, "dev_ctx_min": int(min(ctx_len)) if ctx_len else 0,
            "aux_observed_share": float(np.mean(aux_obs)) if aux_obs else None,
            "pf_constant_share": float(np.mean(pf_const)) if pf_const else None,
        })
    n = len(rows)
    cov = [r for r in rows if r["aux_per_target"] > 0]
    mv = [r for r in rows if r["target_channels"] > 1]
    pfr = [r for r in rows if r["past_feat_dim"] > 0]
    ds = lambda rs: sorted({r["config"].rsplit("/", 2)[0] for r in rs})  # noqa: E731
    dsf = lambda rs: sorted({r["config"].rsplit("/", 1)[0] for r in rs})  # noqa: E731
    share = len(cov) / n
    scen = {f"{int(g * 100)}%": {"factor": (1 - g) ** share, "MASE": B_TEST[0] * (1 - g) ** share,
                                 "WQL": B_TEST[1] * (1 - g) ** share} for g in (0.10, 0.20)}
    summary = {"configs": n, "covered_configs": len(cov), "covered_share": share,
               "multichannel_target_configs": len(mv), "past_feat_configs": len(pfr),
               "covered_datasets": ds(cov), "covered_dataset_freqs": dsf(cov), "all_datasets": ds(rows),
               "covered_by_term": {t: sum(r["term"] == t for r in cov) for t in TERMS},
               "configs_by_term": {t: sum(r["term"] == t for r in rows) for t in TERMS},
               "scenarios_on_B_test_mean": scen}
    (OUT / "inventory.json").write_text(json.dumps({"summary": summary, "configs": rows}, indent=1), encoding="utf-8")

    L = ["# Cycle 15 — auxiliary information in the GIFT-Eval data of our harness", "",
         "Generated by `scripts/c15_inventory.py` (dev histories and metadata only; test labels not read).", "",
         "## Coverage", "",
         f"- configurations with auxiliary information: **{len(cov)} / {n}** = {share:.1%} of the aggregate "
         f"(geometric mean over configs, equal weights)",
         f"  - by term: " + ", ".join(f"{t} {summary['covered_by_term'][t]} / {summary['configs_by_term'][t]}" for t in TERMS),
         f"  - with several target channels of one record: {len(mv)} configs; with past_feat_dynamic_real: {len(pfr)} configs",
         f"- datasets: {len(ds(cov))} of {len(ds(rows))} ({', '.join(ds(cov))}); dataset/frequency pairs: "
         f"{len(dsf(cov))} of {len(dsf(rows))}",
         "- univariate-row datasets (electricity, solar, LOOP_SEATTLE, SZ_TAXI, M4, hospital, ...) are panels of "
         "separate systems: not grouped. kdd_cup_2018 and temperature_rain hold several variables per station in the "
         "source data, but the rows carry only `T<i>` ids and no station key: the grouping cannot be recovered, so "
         "they are counted as not covered.", "",
         "## Scenarios (arithmetic only, not a forecast of what a model would gain)", "",
         "A relative gain g on every covered config and none elsewhere multiplies the aggregate by "
         f"(1 - g)^{share:.4f}. Applied to B's mean test scores ({B_TEST[0]:.6f} / {B_TEST[1]:.6f}):", "",
         "| gain on covered configs | aggregate factor | rel. MASE | rel. WQL |", "|---:|---:|---:|---:|"]
    for k, v in scen.items():
        L.append(f"| {k} | {v['factor']:.4f} | {v['MASE']:.4f} | {v['WQL']:.4f} |")
    L += ["", "## Per configuration (dev)", "",
          "| config | records | target ch. | past feat | aux per target | aligned | pl | dev inst. | dev ctx median | "
          "dev ctx min | aux observed | past feat constant |", "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["aux_per_target"] == 0:
            continue
        f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        L.append(f"| {r['config']} | {r['records']} | {r['target_channels']} | {r['past_feat_dim']} | {r['aux_per_target']} "
                 f"| {'yes' if r['aligned'] else 'NO'} | {r['prediction_length']} | {r['dev_instances']} | "
                 f"{r['dev_ctx_median']:.0f} | {r['dev_ctx_min']} | {f(r['aux_observed_share'])} | {f(r['pf_constant_share'])} |")
    L += ["", f"Not covered ({n - len(cov)} configs): " + ", ".join(r["config"] for r in rows if r["aux_per_target"] == 0), ""]
    (OUT / "inventory.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:22]))


if __name__ == "__main__":
    main()
