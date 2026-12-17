#!/usr/bin/env bash
# Experiment 01, multi-origin supervision (docs/campagne-timestral-5m.md), end to end on one GPU VM:
#   seed 0: N3 control and N3 + multi-origin auxiliary (preset jepa_e0_n3_mo10), same init and stream
#   -> paired synthetic evaluation (holdout_v2) -> pilot gate -> seed 1 pair -> finalist gate
#   -> GIFT-Eval of both arms and seeds (context 2048, full-horizon queries, symmetric averaging).
# The gates are those of manifest.json, applied by scripts/campaign_gate.py. Rerun to resume:
# finished trainings are skipped (run_experiment.sh resumes from last.pt).
#     cd tsfm && PY=.venv/bin/python WORKERS=44 bash reports/research/01_multi_origines/run.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-.venv/bin/python}
export PY
R=reports/research/01_multi_origines
A=runs/approach1
mkdir -p "$R/series" "$R/gift"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$R/pipeline.log"; }

run_dir() { [ "$2" = 0 ] && echo "$A/$1" || echo "$A/$1_s$2"; }
train() {  # preset name seed
    local dir; dir=$(run_dir "$2" "$3")
    log "train $1 -> $dir (seed $3)"
    GIFT=0 SEED=$3 bash scripts/run_experiment.sh "$1" "$(basename "$dir")" > /dev/null 2>&1
    [ -f "$dir/eval.json" ] || { log "FAILED $dir"; return 1; }
}
evaluate() {  # seeds...
    local specs=()
    for s in "$@"; do
        specs+=("n3ctrl:$s=$(run_dir jepa_e0_n3_ctrl "$s")/best.pt" "mo10:$s=$(run_dir jepa_e0_n3_mo10 "$s")/best.pt")
    done
    specs+=("n3orig:0=$A/jepa_e0_n3/best.pt")  # reproducibility of the control (2026-11-26 run)
    $PY -u scripts/eval_paired.py --out "$R/series" "${specs[@]}" >> "$R/pipeline.log" 2>&1
    $PY -u scripts/compare_paired.py --series "$R/series" --control n3ctrl --arms mo10 n3orig --out "$R" \
        --targeted val2_ar val2_short_horizon | tee -a "$R/pipeline.log"
}
gift() {  # name seed
    local dir; dir=$(run_dir "$1" "$2")
    log "GIFT-Eval $dir"
    $PY -u scripts/eval_gift.py --model "$dir/best.pt" --max-context 2048 --full-horizon \
        --out-dir "$R/gift" --name "${1}_s$2_ctx2048_fh_sym" >> "$R/pipeline.log" 2>&1
    $PY scripts/gift_verdict.py "$R/gift/${1}_s$2_ctx2048_fh_sym.csv" | tee -a "$R/pipeline.log"
}

train jepa_e0_n3 jepa_e0_n3_ctrl 0 && train jepa_e0_n3_mo10 jepa_e0_n3_mo10 0 || exit 1
evaluate 0
if $PY scripts/campaign_gate.py "$R/paired.json" --arm mo10 --gate pilot --seeds 0 > "$R/gate_pilot.json"; then
    log "pilot gate passed: seed 1"
    train jepa_e0_n3 jepa_e0_n3_ctrl 1 && train jepa_e0_n3_mo10 jepa_e0_n3_mo10 1 || exit 1
    evaluate 0 1
    if $PY scripts/campaign_gate.py "$R/paired.json" --arm mo10 --gate finalist --seeds 0 1 > "$R/gate_finalist.json"; then
        log "finalist gate passed: GIFT-Eval"
        [ -d data/gift_eval ] || $PY scripts/eval_gift.py --download >> "$R/pipeline.log" 2>&1
        for s in 0 1; do gift jepa_e0_n3_mo10 $s; gift jepa_e0_n3_ctrl $s; done
    else
        log "finalist gate failed: no GIFT-Eval"
    fi
else
    log "pilot gate failed: no second seed"
fi
for d in "$A"/jepa_e0_n3_ctrl* "$A"/jepa_e0_n3_mo10*; do
    for f in best.pt last.pt; do [ -f "$d/$f" ] && sha256sum "$d/$f"; done
done > "$R/weights.sha256"
log "pipeline done"
