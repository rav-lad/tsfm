#!/usr/bin/env bash
# Experiment 03, two-resolution encoder (docs/campagne-timestral-5m.md, experiment 2), end to end on one GPU VM:
#   seed 0: preset jepa_e0_n3_tr512 from scratch (4M episodes of train_v6), control = N3 of experiment 01
#   (runs/approach1/jepa_e0_n3_ctrl: same commit stream, seed and initialization) -> paired synthetic
#   evaluation (holdout_v2) -> pilot gate -> seed 1 pair -> finalist gate -> long-context post-training
#   of both arms and seeds (N3-long recipe) -> paired evaluation -> GIFT-Eval (ctx 2048, full-horizon,
#   symmetric averaging). Gates of manifest.json, applied by scripts/campaign_gate.py. Rerun to resume.
#     cd tsfm && PY=.venv/bin/python WORKERS=44 bash reports/research/03_deux_resolutions/run.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-.venv/bin/python}
export PY
R=reports/research/03_deux_resolutions
A=runs/approach1
mkdir -p "$R/series" "$R/series_long" "$R/gift" "$R/long"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$R/pipeline.log"; }
TARGETED="val2_long_context val2_multi_seasonal"
GUARD="val2_short_context val2_random_walk"

run_dir() { [ "$2" = 0 ] && echo "$A/$1" || echo "$A/$1_s$2"; }
train() {  # preset name seed [episodes]: extra settings through DATA / INIT / LR / WARMUP
    local dir; dir=$(run_dir "$2" "$3")
    log "train $1 -> $dir (seed $3)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 30 >> "$R/gpu_mem_$(basename "$dir").log" 2>/dev/null &
    local smi=$!
    GIFT=0 SEED=$3 bash scripts/run_experiment.sh "$1" "$(basename "$dir")" ${4:-} > /dev/null 2>&1
    kill $smi 2>/dev/null
    [ -f "$dir/eval.json" ] || { log "FAILED $dir"; return 1; }
}
long() {  # preset name seed: N3-long recipe from best.pt of the 4M run
    DATA=configs/train_long.yaml INIT=$(run_dir "$2" "$3")/best.pt LR=3e-4 WARMUP=200 \
        train "$1" "$2_long" "$3" 1000000
}
evaluate() {  # suffix out seeds...
    local sfx=$1 out=$2; shift 2
    local specs=()
    for s in "$@"; do
        specs+=("n3ctrl:$s=$(run_dir "jepa_e0_n3_ctrl$sfx" "$s")/best.pt" "tr512:$s=$(run_dir "jepa_e0_n3_tr512$sfx" "$s")/best.pt")
    done
    $PY -u scripts/eval_paired.py --out "$out/series" "${specs[@]}" >> "$R/pipeline.log" 2>&1
    $PY -u scripts/compare_paired.py --series "$out/series" --control n3ctrl --arms tr512 --out "$out" \
        --targeted $TARGETED | tee -a "$R/pipeline.log"
}
gift() {  # name seed
    local dir; dir=$(run_dir "$1" "$2")
    log "GIFT-Eval $dir"
    $PY -u scripts/eval_gift.py --model "$dir/best.pt" --max-context 2048 --full-horizon \
        --out-dir "$R/gift" --name "${1}_s$2_ctx2048_fh_sym" >> "$R/pipeline.log" 2>&1
    $PY scripts/gift_verdict.py "$R/gift/${1}_s$2_ctx2048_fh_sym.csv" | tee -a "$R/pipeline.log"
}

[ -f "$A/jepa_e0_n3_ctrl/best.pt" ] || { log "missing control $A/jepa_e0_n3_ctrl/best.pt"; exit 1; }
train jepa_e0_n3_tr512 jepa_e0_n3_tr512 0 || exit 1
evaluate "" "$R" 0
if $PY scripts/campaign_gate.py "$R/paired.json" --arm tr512 --gate pilot --seeds 0 --guard $GUARD > "$R/gate_pilot.json"; then
    log "pilot gate passed: seed 1"
    train jepa_e0_n3 jepa_e0_n3_ctrl 1 && train jepa_e0_n3_tr512 jepa_e0_n3_tr512 1 || exit 1
    evaluate "" "$R" 0 1
    if $PY scripts/campaign_gate.py "$R/paired.json" --arm tr512 --gate finalist --seeds 0 1 --guard $GUARD > "$R/gate_finalist.json"; then
        log "finalist gate passed: long-context post-training, then GIFT-Eval"
        for s in 0 1; do long jepa_e0_n3 jepa_e0_n3_ctrl $s && long jepa_e0_n3_tr512 jepa_e0_n3_tr512 $s || exit 1; done
        evaluate _long "$R/long" 0 1
        [ -d data/gift_eval ] || $PY scripts/eval_gift.py --download >> "$R/pipeline.log" 2>&1
        for s in 0 1; do gift jepa_e0_n3_tr512_long $s; gift jepa_e0_n3_ctrl_long $s; done
    else
        log "finalist gate failed: no GIFT-Eval"
    fi
else
    log "pilot gate failed: no second seed"
fi
for d in "$A"/jepa_e0_n3_ctrl* "$A"/jepa_e0_n3_tr512*; do
    for f in best.pt last.pt; do [ -f "$d/$f" ] && sha256sum "$d/$f"; done
done > "$R/weights.sha256"
log "pipeline done"
