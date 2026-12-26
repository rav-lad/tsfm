#!/usr/bin/env bash
# VM 1 — V4 Hybrid Balanced: fine-tune tsfm_v4 (15.78M, 0.71991 dev_clean) on
# 50% V4 Synth Long+ + 50% family-balanced Salesforce/GiftEvalPretrain (cmip6/era5 collapsed
# to 1 family each, power-0.25 weighting across ~75 distinct real-world dataset families).
#
# Run from tsfm/:
#   WORKERS=12 BATCH=80 SEED=0 INIT_CKPT=runs/v4_synth_s0/stage3/ema.pt bash scripts/run_v4_hybrid_balanced.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH=${BATCH:-80}
EPISODES=${EPISODES:-2500000}
REAL_MIX=${REAL_MIX:-0.50}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-10.0}
INIT_CKPT=${INIT_CKPT:-runs/v4_synth_s0/stage3/ema.pt}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_balanced_packed}
RUN_DIR="runs/v4_hybrid_bal_s${SEED}/finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_balanced \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 250 \
        --max-shards-per-subset 2 \
        --max-series-per-subset 25000
fi

# Print family sampling share diagnostic before training
$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v4_hybrid_balanced.yaml'))
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'Balanced corpus: {len(pairs)} families, {len(c.offsets):,} series | cmip6+era5 weight={clim:.1%}')
print('Top 10 families:', [(n, round(p, 4)) for p, n in pairs[:10]])
"

if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v4 --data-config configs/v4_hybrid_balanced.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.999 --eval-every 2500 \
        --init-from "$INIT_CKPT" --lr 1.5e-4 --warmup-steps 400 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX" \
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

eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_bal_s${SEED}_ema_ctx4096_clip0"  4096 96
eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_bal_s${SEED}_ema_ctx8192_clip0"  8192 64
eval_dev "$RUN_DIR/last.pt" "v4_hybrid_bal_s${SEED}_last_ctx8192_clip0" 8192 64

# Also measure single-model multi-scale context averaging (1024, 4096, 8192) on ema.pt
NAME_ENS="v4_hybrid_bal_s${SEED}_ema_ctxens_clip0"
if [ ! -f "reports/gift_eval/${NAME_ENS}_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$RUN_DIR/ema.pt" --split dev_clean --name "$NAME_ENS" \
        --context-ensemble 1024 4096 8192 --batch-size 64 --clip-nonnegative
fi
