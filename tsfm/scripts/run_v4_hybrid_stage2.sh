#!/usr/bin/env bash
# V4 Hybrid Stage 2 (100% official Zero-Shot: V4 Synth Long+ + Salesforce/GiftEvalPretrain):
# Continues from V4 Hybrid Balanced champion (0.70257 MASE / 0.55653 WQL dev_clean) with:
# - Expanded family-balanced real corpus (16 GB cap, <=4 shards/family, <=50k series/family, cmip6+era5 ~2%)
# - Multi-scale temporal decimation (30% of real draws subsampled 2x/3x/4x/6x, point or block-mean)
# - 4M episodes (50,000 steps @ batch=80, REAL_MIX=0.60, lr=8e-5 -> 8e-6, EMA=0.9995, bf16)
#
# Run from tsfm/:
#   WORKERS=12 BATCH=80 SEED=1 INIT_CKPT=runs/v4_hybrid_bal_s0/finetune/ema.pt bash scripts/run_v4_hybrid_stage2.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-1}
BATCH=${BATCH:-80}
EPISODES=${EPISODES:-4000000}
REAL_MIX=${REAL_MIX:-0.60}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.30}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-16.0}
INIT_CKPT=${INIT_CKPT:-runs/v4_hybrid_bal_s0/finetune/ema.pt}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_s2_packed}
RUN_DIR="runs/v4_hybrid_s2_seed${SEED}/finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_s2 \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 400 \
        --max-shards-per-subset 4 \
        --max-series-per-subset 50000
fi

# Print family sampling share diagnostic before training
$PY -c "
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v4_hybrid_stage2.yaml'), subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'Stage 2 corpus: {len(pairs)} families, {len(c.offsets):,} series | cmip6+era5 weight={clim:.1%}')
print('Top 10 families:', [(n, round(p, 4)) for p, n in pairs[:10]])
"

if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v4 --data-config configs/v4_hybrid_stage2.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --linear-loss-weight 0.15 --ema-decay 0.9995 --eval-every 2500 \
        --init-from "$INIT_CKPT" --lr 8e-5 --min-lr-ratio 0.1 --warmup-steps 500 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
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

eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_s2_ema_ctx4096_clip0"  4096 96
eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_s2_ema_ctx8192_clip0"  8192 64
eval_dev "$RUN_DIR/last.pt" "v4_hybrid_s2_last_ctx8192_clip0" 8192 64
