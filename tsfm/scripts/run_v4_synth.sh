#!/usr/bin/env bash
# Option A (VM 1) — TSFM v4 (100% synthetic, 15.78M params: 12L x 10H, d=320, patch=8,
# dual-scale + diff velocity channel, 21Q, EMA 0.999, bf16).
# 18M total episodes (12M Stage 1 + 3M Stage 2 + 3M Stage 3) with fixed short-context bucket
# (32-128 = 16%) and upgraded V4 synthetic priors (solar_v2, damped RW, heavy-tail ETS,
# thermal EMA smoothing, 2-4 component TSMixup).
#
# Run from tsfm/:
#   WORKERS=14 SEED=0 bash scripts/run_v4_synth.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
BATCH_S1=${BATCH_S1:-128}
BATCH_LONG=${BATCH_LONG:-96}
BASE="runs/v4_synth_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

run_stage() {
    local run_dir=$1 cfg=$2 episodes=$3 batch=$4 eval_ev=$5; shift 5
    [ -f "$run_dir/eval.json" ] && return 0
    mkdir -p "$run_dir"
    $PY -u scripts/train.py \
        --model tsfm_v4 --data-config "$cfg" --run-dir "$run_dir" \
        --total-episodes "$episodes" --batch-size "$batch" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 --eval-every "$eval_ev" "$@" \
        2>&1 | tee -a "$run_dir/train.log"
}

run_stage "$BASE/stage1" configs/v4_pretrain.yaml     12000000 "$BATCH_S1"   5000 --lr 1.0e-3 --warmup-steps 1000
run_stage "$BASE/stage2" configs/v4_long_context.yaml  3000000 "$BATCH_LONG" 2500 --init-from "$BASE/stage1/ema.pt" --lr 2.5e-4 --warmup-steps 400
run_stage "$BASE/stage3" configs/v4_finetune.yaml      3000000 "$BATCH_LONG" 2500 --init-from "$BASE/stage2/ema.pt" --lr 2.5e-4 --warmup-steps 400

$PY -u scripts/probe_rw.py --model "$BASE/stage3/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage3/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 ctx=$3 bs=$4
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context "$ctx" --batch-size "$bs" --clip-nonnegative
}

eval_dev "$BASE/stage3/ema.pt"  "v4_synth_s${SEED}_ema_ctx4096_clip0"  4096 96
eval_dev "$BASE/stage3/ema.pt"  "v4_synth_s${SEED}_ema_ctx8192_clip0"  8192 64
eval_dev "$BASE/stage3/last.pt" "v4_synth_s${SEED}_last_ctx8192_clip0" 8192 64
