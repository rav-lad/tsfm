#!/usr/bin/env bash
# TSFM v5 Day-2 Full 3-Stage Training (~10.13M params total / ~9.71M inference):
#   Stage 1: 6.0M episodes 100% synthetic (L <= 2048, balanced 44% long + DHF 0.35/0.15, 50% MV)
#   Stage 2: 3.5M episodes 55% real (18 GB family-balanced + native [D, T] MV 35%, 30% decimation,
#            FlashAttention-2 discrete context buckets <= 8192, 55% long + DHF 0.30/0.15)
#   Stage 3: 1.5M episodes low-LR hybrid polish (60% real, fresh seed, ema=0.9995, DHF 0.25/0.10)
#
# Run from tsfm/:
#   WORKERS=12 SEED=0 bash scripts/run_v5_full.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). 100% idempotent (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH_S1=${BATCH_S1:-64}
BATCH_S2=${BATCH_S2:-32}
BATCH_S3=${BATCH_S3:-32}
EP_S1=${EP_S1:-6000000}
EP_S2=${EP_S2:-3500000}
EP_S3=${EP_S3:-1500000}
REAL_MIX_S2=${REAL_MIX_S2:-0.55}
REAL_MIX_S3=${REAL_MIX_S3:-0.60}
REAL_MV=${REAL_MV:-0.35}
SUBSAMPLE_S2=${SUBSAMPLE_S2:-0.30}
SUBSAMPLE_S3=${SUBSAMPLE_S3:-0.35}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-18.0}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_v5_full_mv_packed}
BASE="runs/v5_full_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_v5_full_mv \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 500 \
        --max-shards-per-subset 5 \
        --max-series-per-subset 60000 \
        --preserve-multivariate \
        --max-group-channels 16
fi

# Print native multivariate & family share diagnostic
$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v5_stage2_hybrid.yaml'), mv_prob=$REAL_MV, subsample_prob=$SUBSAMPLE_S2)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
mv_pairs = sorted([(p, n) for p, n in zip(c._mv_subset_p.tolist(), c.subset_names) if p > 0], reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'V5 Full MV corpus: {len(pairs)} families, {man[\"n_series\"]:,} items ({man.get(\"n_mv_items\", 0):,} native MV), {man[\"size_mb\"]:.1f} MB | cmip6+era5={clim:.1%}')
print(f'Native MV families ({len(mv_pairs)}):', [(n, round(p, 3)) for p, n in mv_pairs])
"

# Stage 1: Full 100% synthetic pretrain (DHF + Context GroupAttention from scratch)
if [ ! -f "$BASE/stage1/eval.json" ]; then
    mkdir -p "$BASE/stage1"
    $PY -u scripts/train.py \
        --model tsfm_v5 --data-config configs/v5_stage1_synth.yaml --run-dir "$BASE/stage1" \
        --total-episodes "$EP_S1" --batch-size "$BATCH_S1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --lr 1.0e-3 --warmup-steps 1500 --linear-loss-weight 0.15 --ema-decay 0.999 \
        --dhf-loss-weight 0.35 --dhf-aux-weight 0.15 --eval-every 5000 \
        2>&1 | tee -a "$BASE/stage1/train.log"
fi

# Stage 2: Full Hybrid long-context + native real MV (FlashAttention-2 discrete buckets <= 8192)
if [ ! -f "$BASE/stage2/eval.json" ]; then
    mkdir -p "$BASE/stage2"
    $PY -u scripts/train.py \
        --model tsfm_v5 --data-config configs/v5_stage2_hybrid.yaml --run-dir "$BASE/stage2" \
        --total-episodes "$EP_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$BASE/stage1/ema.pt" \
        --lr 3.0e-4 --warmup-steps 1000 --linear-loss-weight 0.15 --ema-decay 0.999 \
        --dhf-loss-weight 0.30 --dhf-aux-weight 0.15 --eval-every 5000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S2" \
        --real-mv-prob "$REAL_MV" --real-subsample-prob "$SUBSAMPLE_S2" \
        2>&1 | tee -a "$BASE/stage2/train.log"
fi

# Stage 3: Low-LR Hybrid Polish (fresh seed, 60% real, ema=0.9995)
if [ ! -f "$BASE/stage3/eval.json" ]; then
    mkdir -p "$BASE/stage3"
    $PY -u scripts/train.py \
        --model tsfm_v5 --data-config configs/v5_stage3_polish.yaml --run-dir "$BASE/stage3" \
        --total-episodes "$EP_S3" --batch-size "$BATCH_S3" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 \
        --init-from "$BASE/stage2/ema.pt" \
        --lr 8.0e-5 --warmup-steps 500 --linear-loss-weight 0.15 --ema-decay 0.9995 \
        --dhf-loss-weight 0.25 --dhf-aux-weight 0.10 --eval-every 4000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S3" \
        --real-mv-prob "$REAL_MV" --real-subsample-prob "$SUBSAMPLE_S3" \
        2>&1 | tee -a "$BASE/stage3/train.log"
fi

# Inspect learned Context GroupAttention gates across all 3 stages
$PY -c "
import torch
for tag in ('stage1/ema.pt', 'stage2/ema.pt', 'stage3/ema.pt'):
    ckpt = torch.load('$BASE/' + tag, map_location='cpu')
    print(f'=== V5 Context GroupAttention gates ({tag}, step={ckpt.get(\"step\")}) ===')
    for k, v in ckpt['model'].items():
        if k.endswith('.group_attn.gate'):
            g = torch.tanh(v.float()).abs()
            print(f'  {k}: mean={g.mean():.4f} max={g.max():.4f} median={g.median():.4f}')
"

$PY -u scripts/probe_rw.py --model "$BASE/stage3/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage3/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 ctx=$3 bs=$4 mv_flag=$5
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context "$ctx" --batch-size "$bs" --clip-nonnegative "$mv_flag"
}

# Evaluate Stage 2 and Stage 3 (MV vs UNI, plus ctx=16384 inference test) strictly on dev_clean!
eval_dev "$BASE/stage2/ema.pt"  "v5_full_s${SEED}_s2_ema_mv_ctx8192_clip0"   8192  64 "--multivariate-group"
eval_dev "$BASE/stage3/ema.pt"  "v5_full_s${SEED}_s3_ema_mv_ctx8192_clip0"   8192  64 "--multivariate-group"
eval_dev "$BASE/stage3/ema.pt"  "v5_full_s${SEED}_s3_ema_uni_ctx8192_clip0"  8192  64 "--no-multivariate-group"
eval_dev "$BASE/stage3/ema.pt"  "v5_full_s${SEED}_s3_ema_mv_ctx16384_clip0" 16384  32 "--multivariate-group"
eval_dev "$BASE/stage3/last.pt" "v5_full_s${SEED}_s3_last_mv_ctx8192_clip0"  8192  64 "--multivariate-group"
