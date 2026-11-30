#!/usr/bin/env bash
# Experiment 06b, weekly-only intraday calendar alone (reports/research/06_un_cycle/verdict.md), end to end on one
#   GPU VM: seed 0: N3 trained from scratch on configs/train_v6_weekly.yaml (4M episodes), control = N3 of experiment 01
#   (runs/approach1/jepa_e0_n3_ctrl: train_v6, same seed, same stream except the weekly-only calendar records)
#   -> paired synthetic evaluation: holdout_v2 (R), val3_weekly_5t (T), both 06 suites (information) -> pilot gate
#   -> seed 1 pair -> finalist gate -> long-context post-training of both arms and seeds (N3-long recipe)
#   -> paired evaluation -> GIFT-Eval (ctx 2048, full-horizon, symmetric averaging). Gates of manifest.json,
#   applied by scripts/campaign_gate.py. Rerun to resume.
#     cd tsfm && PY=.venv/bin/python WORKERS=44 bash reports/research/06b_hebdo/run.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-.venv/bin/python}
export PY
R=reports/research/06b_hebdo
A=runs/approach1
T_ROOT=data/holdouts/holdout_weekly
INFO_ROOT=data/holdouts/holdout_onecycle
mkdir -p "$R/series" "$R/tsuite/series" "$R/onecycle/series" "$R/series_long" "$R/gift" "$R/long"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$R/pipeline.log"; }
TARGETED="val2_multi_seasonal val2_long_context"
GUARD="val2_short_context val2_random_walk"

run_dir() { [ "$2" = 0 ] && echo "$A/$1" || echo "$A/$1_s$2"; }
train() {  # preset name seed [episodes]: extra settings through DATA / INIT / LR / WARMUP
    local dir; dir=$(run_dir "$2" "$3")
    log "train $1 -> $dir (seed $3, ${DATA:-configs/train_v6.yaml})"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 30 >> "$R/gpu_mem_$(basename "$dir").log" 2>/dev/null &
    local smi=$!
    GIFT=0 SEED=$3 bash scripts/run_experiment.sh "$1" "$(basename "$dir")" ${4:-} > /dev/null 2>&1
    kill $smi 2>/dev/null
    [ -f "$dir/eval.json" ] || { log "FAILED $dir"; return 1; }
}
long() {  # name seed: N3-long recipe from best.pt of the 4M run (same train_long.yaml for both arms)
    DATA=configs/train_long.yaml INIT=$(run_dir "$1" "$2")/best.pt LR=3e-4 WARMUP=200 \
        train jepa_e0_n3 "$1_long" "$2" 1000000
}
evaluate() {  # suffix out seeds...
    local sfx=$1 out=$2; shift 2
    local specs=()
    for s in "$@"; do
        specs+=("n3ctrl:$s=$(run_dir "jepa_e0_n3_ctrl$sfx" "$s")/best.pt" "weekly:$s=$(run_dir "jepa_e0_n3_weekly$sfx" "$s")/best.pt")
    done
    $PY -u scripts/eval_paired.py --out "$out/series" "${specs[@]}" >> "$R/pipeline.log" 2>&1
    $PY -u scripts/compare_paired.py --series "$out/series" --control n3ctrl --arms weekly --out "$out" \
        --targeted $TARGETED | tee -a "$R/pipeline.log"
    $PY -u scripts/eval_paired.py --root "$T_ROOT" --out "$out/tsuite/series" "${specs[@]}" >> "$R/pipeline.log" 2>&1
    $PY -u scripts/compare_paired.py --series "$out/tsuite/series" --control n3ctrl --arms weekly --out "$out/tsuite" \
        | tee -a "$R/pipeline.log"
    # information only (not a gate): both suites of experiment 06, to compare with its arm
    $PY -u scripts/eval_paired.py --root "$INFO_ROOT" --out "$out/onecycle/series" "${specs[@]}" >> "$R/pipeline.log" 2>&1
    $PY -u scripts/compare_paired.py --series "$out/onecycle/series" --control n3ctrl --arms weekly --out "$out/onecycle" \
        | tee -a "$R/pipeline.log"
}
gate() {  # gate out seeds...
    local g=$1 out=$2; shift 2
    $PY scripts/campaign_gate.py "$out/paired.json" --t-paired "$out/tsuite/paired.json" --arm weekly \
        --gate "$g" --seeds "$@" --guard $GUARD --targeted-finalist > "$R/gate_$g.json"
}
gift() {  # name seed
    local dir; dir=$(run_dir "$1" "$2")
    log "GIFT-Eval $dir"
    $PY -u scripts/eval_gift.py --model "$dir/best.pt" --max-context 2048 --full-horizon \
        --out-dir "$R/gift" --name "${1}_s$2_ctx2048_fh_sym" >> "$R/pipeline.log" 2>&1
    $PY scripts/gift_verdict.py "$R/gift/${1}_s$2_ctx2048_fh_sym.csv" | tee -a "$R/pipeline.log"
}

[ -f "$A/jepa_e0_n3_ctrl/best.pt" ] || { log "missing control $A/jepa_e0_n3_ctrl/best.pt"; exit 1; }
$PY scripts/build_holdouts.py --holdout configs/holdout_onecycle.yaml --out "$T_ROOT" --suites val3_weekly_5t | tee -a "$R/pipeline.log"
$PY scripts/build_holdouts.py --holdout configs/holdout_onecycle.yaml --out "$INFO_ROOT" | tee -a "$R/pipeline.log"
DATA=configs/train_v6_weekly.yaml train jepa_e0_n3 jepa_e0_n3_weekly 0 || exit 1
evaluate "" "$R" 0
if gate pilot "$R" 0; then
    log "pilot gate passed: seed 1"
    train jepa_e0_n3 jepa_e0_n3_ctrl 1 && DATA=configs/train_v6_weekly.yaml train jepa_e0_n3 jepa_e0_n3_weekly 1 || exit 1
    evaluate "" "$R" 0 1
    if gate finalist "$R" 0 1; then
        log "finalist gate passed: long-context post-training, then GIFT-Eval"
        for s in 0 1; do long jepa_e0_n3_ctrl $s && long jepa_e0_n3_weekly $s || exit 1; done
        evaluate _long "$R/long" 0 1
        [ -d data/gift_eval ] || $PY scripts/eval_gift.py --download >> "$R/pipeline.log" 2>&1
        for s in 0 1; do
            gift jepa_e0_n3_weekly_long $s; gift jepa_e0_n3_ctrl_long $s
            $PY scripts/analyze_gift.py --compare "$R/gift/jepa_e0_n3_ctrl_long_s${s}_ctx2048_fh_sym.csv" \
                "$R/gift/jepa_e0_n3_weekly_long_s${s}_ctx2048_fh_sym.csv" | tee -a "$R/pipeline.log"
        done
    else
        log "finalist gate failed: no GIFT-Eval"
    fi
else
    log "pilot gate failed: no second seed"
fi
for d in "$A"/jepa_e0_n3_ctrl* "$A"/jepa_e0_n3_weekly*; do
    for f in best.pt last.pt; do [ -f "$d/$f" ] && sha256sum "$d/$f"; done
done > "$R/weights.sha256"
log "pipeline done"
