#!/usr/bin/env bash
# Experiment 07a (docs/experience-07.md): practical ceiling of the two-teacher ensemble, no training.
#   Teachers = n3ctrl_long s0 / s1 of 06b (SHA in manifest.json). Builds the independent redraw holdout_v2b,
#   saves both teachers' symmetrized quantiles on holdout_v2 and holdout_v2b, checks them (checkpoint SHA,
#   reproduction of the 06b single-pass scores, disjoint draws), then scores the ensemble against each teacher
#   from the saved predictions (gate 07a, horizons, common-error diagnostic). Rerun to resume.
#     cd tsfm && PY=.venv/bin/python bash reports/research/07_distillation/run_07a.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-.venv/bin/python}
R=reports/research/07_distillation
A=runs/approach1
P=runs/07_distillation/preds
mkdir -p "$R" "$P"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$R/pipeline.log"; }
T0=$A/jepa_e0_n3_ctrl_long/best.pt
T1=$A/jepa_e0_n3_ctrl_long_s1/best.pt

for f in "$T0" "$T1"; do [ -f "$f" ] || { log "missing teacher $f"; exit 1; }; done
$PY scripts/build_holdouts.py --holdout configs/holdout_v2b.yaml --out data/holdouts/holdout_v2b | tee -a "$R/pipeline.log"
for draw in holdout_v2 holdout_v2b; do
    if [ -f "$P/$draw/teacher_s1.json" ]; then log "skip $draw: predictions present"; continue; fi
    log "dump quantiles $draw"
    $PY -u scripts/dump_quantiles.py --root "data/holdouts/$draw" --out "$P/$draw" \
        "teacher:0=$T0" "teacher:1=$T1" 2>&1 | tee -a "$R/pipeline.log" || { log "FAILED dump $draw"; exit 1; }
done

log "checks"
$PY - "$R" "$P" <<'EOF' | tee -a "$R/pipeline.log"
import csv, json, sys
from pathlib import Path
import numpy as np
R, P = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((R / "manifest.json").read_text())
checks = {}
for t in man["teachers"]:
    for draw in ("holdout_v2", "holdout_v2b"):
        meta = json.loads((P / draw / f"teacher_s{t['seed']}.json").read_text())
        checks[f"sha256_teacher_s{t['seed']}_{draw}"] = meta["sha256"] == t["sha256"]
# the single pass of dump_quantiles must reproduce the 06b per-series scores (eval_paired, same frozen files)
for s in (0, 1):
    ref = {(r["suite"], r["episode"], r["channel"]): float(r["mase"])
           for r in csv.DictReader(open(f"reports/research/06b_hebdo/long/series/n3ctrl_s{s}.csv"))}
    new = {(r["suite"], r["episode"], r["channel"]): float(r["mase"])
           for r in csv.DictReader(open(P / "holdout_v2" / f"teacher_s{s}_single.csv"))}
    same_keys = set(ref) == set(new)
    rel = max(abs(new[k] - ref[k]) / max(abs(ref[k]), 1e-12) for k in ref) if same_keys else float("inf")
    checks[f"reproduces_06b_series_s{s}"] = {"same_series": same_keys, "n": len(ref), "max_rel_diff": rel,
                                            "passed": bool(same_keys and rel < 1e-3)}
# the two draws are independent: different splits, seeds and contents for every suite
v2, v2b = Path("data/holdouts/holdout_v2"), Path("data/holdouts/holdout_v2b")
disjoint = {}
for d in sorted(p.name for p in v2.iterdir() if (p / "manifest.json").exists()):
    a, b = (json.loads((x / d / "manifest.json").read_text()) for x in (v2, v2b))
    disjoint[d] = {"split": [a["split"], b["split"]], "content": [a["content_sha256"][:12], b["content_sha256"][:12]],
                   "n": [a["n_episodes"], b["n_episodes"]],
                   "passed": a["split"] != b["split"] and a["content_sha256"] != b["content_sha256"] and a["n_episodes"] == b["n_episodes"]}
checks["independent_draws"] = disjoint
for draw in ("holdout_v2", "holdout_v2b"):
    tz = np.load(P / draw / "targets.npz")
    checks[f"series_{draw}"] = int(sum(len(tz[k]) for k in tz.files if k.endswith("/scale")))
ok = (all(v for k, v in checks.items() if k.startswith("sha256_"))
      and all(checks[f"reproduces_06b_series_s{s}"]["passed"] for s in (0, 1))
      and all(v["passed"] for v in disjoint.values()))
checks["all_passed"] = ok
(R / "checks.json").write_text(json.dumps(checks, indent=2))
print(json.dumps({k: v for k, v in checks.items() if k != "independent_draws"}, indent=1)); print("independent draws:", all(v["passed"] for v in disjoint.values()))
sys.exit(0 if ok else 1)
EOF
[ "${PIPESTATUS[0]}" = 0 ] || { log "checks FAILED: no analysis"; exit 1; }

log "analysis"
$PY -u scripts/analyze_ensemble.py --preds "holdout_v2=$P/holdout_v2" "holdout_v2b=$P/holdout_v2b" \
    --teachers teacher_s0 teacher_s1 --manifest "$R/manifest.json" --out "$R" 2>&1 | tee -a "$R/pipeline.log"
(cd "$P" && sha256sum */*.npz) > "$R/predictions.sha256"
log "07a done"
