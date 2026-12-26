#!/usr/bin/env bash
# Phase A — TSFM v3 (7.9M params, patch=8, 10L x 8H unified asymmetric, dual-scale, 21Q, EMA, bf16).
# 12M total episodes (8M + 2M + 2M = 93,750 gradient steps at batch=128, matching B0's step count).
# With Stage-1 context bucketing + bf16 on L40S, runs in ~50-70 min (~$1.50-$2.50 spot).
#
# Run from tsfm/:
#   WORKERS=16 BATCH=128 SEED=0 bash scripts/run_v3_phaseA.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-16}
SEED=${SEED:-0}
BATCH=${BATCH:-128}
BASE="runs/v3_phaseA_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

run_stage() {
    local run_dir=$1 cfg=$2 episodes=$3; shift 3
    [ -f "$run_dir/eval.json" ] && return 0
    mkdir -p "$run_dir"
    $PY -u scripts/train.py \
        --model tsfm_v3 --data-config "$cfg" --run-dir "$run_dir" \
        --total-episodes "$episodes" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 "$@" \
        2>&1 | tee -a "$run_dir/train.log"
}

eval_dev() {
    local ckpt=$1 name=$2
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "${name}_raw" \
        --max-context 4096 --batch-size 128 --no-clip-nonnegative
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "${name}_clip0" \
        --max-context 4096 --batch-size 128 --clip-nonnegative
}

run_stage "$BASE/stage1" configs/v3_pretrain.yaml     8000000 --lr 1.2e-3 --warmup-steps 800
run_stage "$BASE/stage2" configs/v3_long_context.yaml 2000000 --init-from "$BASE/stage1/ema.pt" --lr 3e-4 --warmup-steps 300
run_stage "$BASE/stage3" configs/v3_finetune.yaml     2000000 --init-from "$BASE/stage2/ema.pt" --lr 3e-4 --warmup-steps 300

$PY -u scripts/probe_rw.py --model "$BASE/stage3/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage3/last.pt" --device cuda --no-full-horizon

eval_dev "$BASE/stage3/ema.pt"  "v3_phaseA_s${SEED}_ema"
eval_dev "$BASE/stage3/last.pt" "v3_phaseA_s${SEED}_last"
