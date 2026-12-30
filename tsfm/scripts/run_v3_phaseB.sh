#!/usr/bin/env bash
# Phase B — TSFM v3 MV (9.21M params: tsfm_v3 + zero-init gated GroupAttention every 2nd block).
# Initializes from Phase A champion (runs/v3_phaseA_s0/stage3/ema.pt, 0.73393 dev_clean) and
# fine-tunes on 1.2M mixed univariate/multivariate episodes (37,500 steps @ batch=32, ~4.5M
# channel trajectories) with differential LR (1.5e-4 backbone, 4.5e-4 group_attn) and EMA 0.999.
#
# Run from tsfm/:
#   WORKERS=14 BATCH=32 SEED=0 INIT_CKPT=runs/v3_phaseA_s0/stage3/ema.pt bash scripts/run_v3_phaseB.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
BATCH=${BATCH:-32}
EPISODES=${EPISODES:-1200000}
INIT_CKPT=${INIT_CKPT:-runs/v3_phaseA_s0/stage3/ema.pt}
BASE="runs/v3_phaseB_s${SEED}"
RUN_DIR="$BASE/mv_finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v3_mv --data-config configs/v3_mv_finetune.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 \
        --init-from "$INIT_CKPT" --allow-partial-init \
        --lr 1.5e-4 --new-param-lr-mult 3.0 --warmup-steps 500 \
        --eval-every 2500 \
        2>&1 | tee -a "$RUN_DIR/train.log"
fi

# Inspect learned GroupAttention gate magnitudes (|tanh(gate)|)
$PY -c "
import torch
for tag in ('ema.pt', 'last.pt'):
    ckpt = torch.load('$RUN_DIR/' + tag, map_location='cpu')
    print(f'=== GroupAttention gates ({tag}, step={ckpt.get(\"step\")}) ===')
    for k, v in ckpt['model'].items():
        if k.endswith('.group_attn.gate'):
            g = torch.tanh(v.float()).abs()
            print(f'  {k}: mean={g.mean():.4f} max={g.max():.4f} median={g.median():.4f}')
"

$PY -u scripts/probe_rw.py --model "$RUN_DIR/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$RUN_DIR/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 mv_flag=$3
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context 4096 --batch-size 128 --clip-nonnegative "$mv_flag"
}

eval_dev "$RUN_DIR/ema.pt"  "v3_phaseB_s${SEED}_ema_mv_clip0"  "--multivariate-group"
eval_dev "$RUN_DIR/ema.pt"  "v3_phaseB_s${SEED}_ema_uni_clip0" "--no-multivariate-group"
eval_dev "$RUN_DIR/last.pt" "v3_phaseB_s${SEED}_last_mv_clip0" "--multivariate-group"
