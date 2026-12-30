#!/usr/bin/env bash
# VM 2 — V4 Synth Long+ (100% synthetic): fine-tune tsfm_v4 (15.78M, 0.71991 dev_clean)
# with 57% long-horizon focus (336/720/1024), fixed solar_v2 overcast cap (0.93), and
# coupled VAR+seasonal univariate channels (2.5M pure synthetic episodes).
#
# Run from tsfm/:
#   WORKERS=14 BATCH=80 SEED=0 INIT_CKPT=runs/v4_synth_s0/stage3/ema.pt bash scripts/run_v4_synth_long.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
BATCH=${BATCH:-80}
EPISODES=${EPISODES:-2500000}
INIT_CKPT=${INIT_CKPT:-runs/v4_synth_s0/stage3/ema.pt}
RUN_DIR="runs/v4_synth_long_s${SEED}/finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v4 --data-config configs/v4_synth_long.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 --eval-every 2500 \
        --init-from "$INIT_CKPT" --lr 1.5e-4 --warmup-steps 400 \
        2>&1 | tee -a "$RUN_DIR/train.log"
fi

$PY -u scripts/probe_rw.py --model "$RUN_DIR/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$RUN_DIR/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 ctx=$3 bs=$4
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context "$ctx" --batch-size "$bs" --clip-nonnegative
}

eval_dev "$RUN_DIR/ema.pt"  "v4_synth_long_s${SEED}_ema_ctx4096_clip0"  4096 96
eval_dev "$RUN_DIR/ema.pt"  "v4_synth_long_s${SEED}_ema_ctx8192_clip0"  8192 64
eval_dev "$RUN_DIR/last.pt" "v4_synth_long_s${SEED}_last_ctx8192_clip0" 8192 64

# Also measure single-model multi-scale context averaging (1024, 4096, 8192) on ema.pt
NAME_ENS="v4_synth_long_s${SEED}_ema_ctxens_clip0"
if [ ! -f "reports/gift_eval/${NAME_ENS}_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$RUN_DIR/ema.pt" --split dev_clean --name "$NAME_ENS" \
        --context-ensemble 1024 4096 8192 --batch-size 64 --clip-nonnegative
fi
