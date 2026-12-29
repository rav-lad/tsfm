#!/usr/bin/env bash
# Option A: Surgical V4 Hybrid Stage 3 upgrade from V4 Hybrid S2 (0.69863 dev_clean / 0.7064 test / +43.9% fev-bench).
# Tests three high-ROI levers simultaneously on our winning bidirectional V4 architecture (15.78M):
#   1) ~6x larger real GiftEvalPretrain corpus (~35 GB downloaded across all 87 families, climate capped)
#   2) Trained context up to 16,384 (discrete FlashAttention-2 buckets)
#   3) Rebalanced horizons (8..1024) + --short-horizon-weight 0.35 (near-horizon gradient boost on every batch)
#
# Expected uploaded checkpoint: ckpts/v4_hybrid_s2_ema.pt
# Evaluates ONLY on GIFT-Eval dev_clean (ctx 8192 & 16384) and independent fev-bench (100 tasks + 0-overlap).
# NEVER touches GIFT-Eval test! 100% idempotent (--resume + skip completed evals).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-2}
BATCH=${BATCH:-24}
EPISODES=${EPISODES:-4000000}
LR=${LR:-1.2e-4}
WARMUP=${WARMUP:-1000}
REAL_MIX=${REAL_MIX:-0.65}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.35}
SHORT_H_WEIGHT=${SHORT_H_WEIGHT:-0.35}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-40.0}
INIT_CKPT=${INIT_CKPT:-ckpts/v4_hybrid_s2_ema.pt}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_35gb_packed}
RUN_DIR="runs/v4_hybrid_s3_seed${SEED}/finetune"

if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: missing required init checkpoint: $INIT_CKPT" >&2
    exit 1
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_35gb \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 6000 \
        --max-shards-per-subset 16 \
        --max-series-per-subset 200000 \
        --climate-max-mb 1500 \
        --delete-arrow-after-pack
fi

# Print exact packed corpus size & family distribution diagnostic
$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v4_hybrid_stage3.yaml'), subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'V4 S3 Real Corpus: {len(pairs)} families, {man[\"n_series\"]:,} series, {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB packed | cmip6+era5={clim:.1%}')
print('Top 12 family draw probs:', [(n, round(p, 4)) for p, n in pairs[:12]])
"

# Stage 3 training: 4.0M episodes from V4 Hybrid S2 ema.pt
if [ ! -f "$RUN_DIR/eval.json" ]; then
    mkdir -p "$RUN_DIR"
    $PY -u scripts/train.py \
        --model tsfm_v4 --data-config configs/v4_hybrid_stage3.yaml --run-dir "$RUN_DIR" \
        --total-episodes "$EPISODES" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$INIT_CKPT" \
        --lr "$LR" --warmup-steps "$WARMUP" --linear-loss-weight 0.15 \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9995 --eval-every 5000 \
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

# Evaluate strictly on GIFT-Eval dev_clean at ctx=8192 and ctx=16384!
eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_s3_ema_ctx8192_clip0"   8192 128
eval_dev "$RUN_DIR/ema.pt"  "v4_hybrid_s3_ema_ctx16384_clip0" 16384  64
eval_dev "$RUN_DIR/last.pt" "v4_hybrid_s3_last_ctx16384_clip0" 16384  64

# Evaluate on independent fev-bench (100 tasks + strict 0-overlap) at ctx=8192 and ctx=16384!
for ctx_bs in "8192 128" "16384 64"; do
    read -r ctx bs <<< "$ctx_bs"
    name="v4_hybrid_s3_ema_ctx${ctx}"
    if [ ! -f "reports/fev_bench/${name}_report.md" ]; then
        uv run --no-sync --with fev python -u scripts/eval_fev.py \
            --model "$RUN_DIR/ema.pt" --name "$name" \
            --pretrain-manifest "$PACKED_DIR/manifest.json" \
            --max-context "$ctx" --batch-size "$bs" --clip-nonnegative
    fi
done

echo "=== V4 HYBRID STAGE 3 COMPLETE ==="
