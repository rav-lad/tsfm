#!/usr/bin/env bash
# Option B (VM 2) — Hybrid fine-tune of Phase B champion (tsfm_v3_mv, 9.21M, 0.72530 dev_clean)
# on 50% upgraded V4 synthetic + 50% Salesforce/GiftEvalPretrain (leak-free real corpus,
# compact ~10 GB diverse slice across all subsets, memory-mapped).
#
# Run from tsfm/:
#   WORKERS=12 BATCH=96 SEED=0 INIT_CKPT=runs/v3_phaseB_s0/mv_finetune/ema.pt bash scripts/run_v3_hybrid.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH=${BATCH:-96}
EPISODES=${EPISODES:-2500000}
REAL_MIX=${REAL_MIX:-0.50}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-10.0}
INIT_CKPT=${INIT_CKPT:-runs/v3_phaseB_s0/mv_finetune/ema.pt}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_packed}
RUN_DIR="runs/v3_hybrid_s${SEED}/hybrid_finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 200 \
        --max-shards-per-subset 2 \
        --max-series-per-subset 25000
fi

if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v3_mv --data-config configs/v3_hybrid.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 --eval-every 2500 \
        --init-from "$INIT_CKPT" --lr 2e-4 --warmup-steps 400 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX" \
        2>&1 | tee -a "$RUN_DIR/train.log"
fi

$PY -u scripts/probe_rw.py --model "$RUN_DIR/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$RUN_DIR/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 ctx=$3 bs=$4 mv_flag=$5
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context "$ctx" --batch-size "$bs" --clip-nonnegative "$mv_flag"
}

# Measure pure ctx=8192 lift on Phase B baseline, then score hybrid model at 4096 & 8192
eval_dev "$INIT_CKPT"       "v3_phaseB_s${SEED}_ema_uni_ctx8192_clip0"  8192 64  "--no-multivariate-group"
eval_dev "$RUN_DIR/ema.pt"  "v3_hybrid_s${SEED}_ema_ctx4096_clip0"      4096 128 "--no-multivariate-group"
eval_dev "$RUN_DIR/ema.pt"  "v3_hybrid_s${SEED}_ema_ctx8192_clip0"      8192 64  "--no-multivariate-group"
eval_dev "$RUN_DIR/ema.pt"  "v3_hybrid_s${SEED}_ema_mv_ctx8192_clip0"   8192 64  "--multivariate-group"
eval_dev "$RUN_DIR/last.pt" "v3_hybrid_s${SEED}_last_ctx8192_clip0"     8192 64  "--no-multivariate-group"
