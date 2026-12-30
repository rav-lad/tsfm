#!/usr/bin/env bash
# TSFM v6.1 (9.99M exact params = 9,985,094, 12L Pure-Univariate Bidirectional Multi-Patch)
# Dual-Model Full Run (~7h-8h30 on 1x L40S spot, 200 GiB disk):
#   Shared Stage 1: 8.0M episodes 100% pure synthetic (L <= 8192, linear=0.20, short_h=0.35)
#   Model A (TSFM-v6.1-Synth,  9.99M, 100% Synth):  +4.0M synth (L <= 32768) -> 12.0M total synth!
#   Model B (TSFM-v6.1-Hybrid, 9.99M, Zero-Shot):   +6.0M hybrid S2 + 2.5M hybrid S3 (~67GB raw / ~45-50GB packed 86/87 families, L <= 32768) -> 16.5M total!
#
# Strictly evaluates ONLY on GIFT-Eval dev_clean (96 configs) and independent fev-bench (100 tasks + 61 unseen).
# NEVER touches GIFT-Eval test! 100% idempotent (--resume + skip completed evals).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH_S1=${BATCH_S1:-64}
BATCH_S2=${BATCH_S2:-32}
EP_S1=${EP_S1:-8000000}
EP_SYNTH_S2=${EP_SYNTH_S2:-4000000}
EP_HYB_S2=${EP_HYB_S2:-6000000}
EP_HYB_S3=${EP_HYB_S3:-2500000}
REAL_MIX_S2=${REAL_MIX_S2:-0.65}
REAL_MIX_S3=${REAL_MIX_S3:-0.70}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.35}
LIN_WEIGHT=${LIN_WEIGHT:-0.20}
LIN_CLAMP=${LIN_CLAMP:-10.0}
SHORT_H_WEIGHT=${SHORT_H_WEIGHT:-0.35}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-95.0}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_v61_67gb_packed}
BASE="runs/v6_1_dual_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 1) Download & pack expanded ~67 GB raw (~45-50 GB packed, 86/87 families) pure-univariate GiftEvalPretrain
if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_v61_67gb \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 15000 \
        --max-shards-per-subset 48 \
        --max-series-per-subset 350000 \
        --climate-max-mb 2500 \
        --delete-arrow-after-pack
fi

$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v6_1_stage2_hybrid_32k.yaml'), subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'V6.1 Real Corpus: {len(pairs)} families, {man[\"n_series\"]:,} series, {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB packed | cmip6+era5={clim:.1%}')
print('Top 12 family draw probs:', [(n, round(p, 4)) for p, n in pairs[:12]])
"

# 2) Shared Stage 1: 8.0M episodes 100% pure synthetic (L <= 8192, multi-patch p={4,8,16})
if [ ! -f "$BASE/stage1_synth/eval.json" ]; then
    mkdir -p "$BASE/stage1_synth"
    $PY -u scripts/train.py \
        --model tsfm_v6_1 --data-config configs/v6_1_stage1_synth.yaml --run-dir "$BASE/stage1_synth" \
        --total-episodes "$EP_S1" --batch-size "$BATCH_S1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --lr 1.0e-3 --warmup-steps 1000 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.999 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage1_synth/train.log"
fi

# 3) Model A (TSFM-v6.1-Synth, 9.99M, 100% pure synthetic up to ctx=32,768)
if [ ! -f "$BASE/synth_s2/eval.json" ]; then
    mkdir -p "$BASE/synth_s2"
    $PY -u scripts/train.py \
        --model tsfm_v6_1 --data-config configs/v6_1_stage2_synth_32k.yaml --run-dir "$BASE/synth_s2" \
        --total-episodes "$EP_SYNTH_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --lr 2.5e-4 --warmup-steps 800 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9995 --eval-every 6000 \
        2>&1 | tee -a "$BASE/synth_s2/train.log"
fi

# 4) Model B Stage 2 (TSFM-v6.1-Hybrid, 9.99M, 65% real ~50GB packed + 35% synth, ctx <= 32,768)
if [ ! -f "$BASE/hybrid_s2/eval.json" ]; then
    mkdir -p "$BASE/hybrid_s2"
    $PY -u scripts/train.py \
        --model tsfm_v6_1 --data-config configs/v6_1_stage2_hybrid_32k.yaml --run-dir "$BASE/hybrid_s2" \
        --total-episodes "$EP_HYB_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --lr 3.0e-4 --warmup-steps 1000 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9995 --eval-every 6000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S2" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/hybrid_s2/train.log"
fi

# 5) Model B Stage 3 Polish (2.5M low-LR polish, 70% real + 30% synth, ctx <= 32,768)
if [ ! -f "$BASE/hybrid_s3/eval.json" ]; then
    mkdir -p "$BASE/hybrid_s3"
    $PY -u scripts/train.py \
        --model tsfm_v6_1 --data-config configs/v6_1_stage3_polish.yaml --run-dir "$BASE/hybrid_s3" \
        --total-episodes "$EP_HYB_S3" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 \
        --init-from "$BASE/hybrid_s2/ema.pt" \
        --lr 1.0e-4 --warmup-steps 600 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9995 --eval-every 5000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S3" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/hybrid_s3/train.log"
fi

# 6) Random-walk anchoring probes
$PY -u scripts/probe_rw.py --model "$BASE/synth_s2/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/hybrid_s3/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/hybrid_s3/last.pt" --device cuda --no-full-horizon

# 7) GIFT-Eval dev_clean ONLY (96 configs) — Model A (Synth) & Model B (Hybrid)
eval_dev_p8() {
    local ckpt=$1 name=$2
    if [ ! -f "reports/gift_eval/${name}_devclean.csv" ]; then
        $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
            --max-context 8192 --patch-size 8 --batch-size 96 --clip-nonnegative
    fi
}

eval_dev_mp() {
    local ckpt=$1 name=$2 smart_flag=$3
    if [ ! -f "reports/gift_eval/${name}_devclean.csv" ]; then
        $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
            --multi-patch 4:2048 8:8192 16:32768 "$smart_flag" --batch-size 64 --clip-nonnegative
    fi
}

# Model A (TSFM-v6.1-Synth, 100% Synth)
eval_dev_p8 "$BASE/synth_s2/ema.pt"  "v61_synth_s${SEED}_ema_p8_ctx8192_clip0"
eval_dev_mp "$BASE/synth_s2/ema.pt"  "v61_synth_s${SEED}_ema_smp_ctx32k_clip0"  --smart-multi-patch

# Model B (TSFM-v6.1-Hybrid): S2 vs S3, p8 vs smart-mp vs raw-mp, ema vs last
eval_dev_mp "$BASE/hybrid_s2/ema.pt" "v61_hyb_s${SEED}_s2_ema_smp_ctx32k_clip0" --smart-multi-patch
eval_dev_p8 "$BASE/hybrid_s3/ema.pt" "v61_hyb_s${SEED}_s3_ema_p8_ctx8192_clip0"
eval_dev_mp "$BASE/hybrid_s3/ema.pt" "v61_hyb_s${SEED}_s3_ema_smp_ctx32k_clip0" --smart-multi-patch
eval_dev_mp "$BASE/hybrid_s3/ema.pt" "v61_hyb_s${SEED}_s3_ema_rmp_ctx32k_clip0" --no-smart-multi-patch
eval_dev_mp "$BASE/hybrid_s3/last.pt" "v61_hyb_s${SEED}_s3_last_smp_ctx32k_clip0" --smart-multi-patch

# 8) Independent fev-bench (100 tasks + 61 strict 0-overlap) — BOTH models!
if [ ! -f "reports/fev_bench/v61_synth_s${SEED}_fev_smp_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/synth_s2/ema.pt" --name "v61_synth_s${SEED}_fev_smp" \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:2048 8:8192 16:32768 --smart-multi-patch --batch-size 64 --clip-nonnegative
fi

if [ ! -f "reports/fev_bench/v61_hyb_s${SEED}_s3_fev_smp_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/hybrid_s3/ema.pt" --name "v61_hyb_s${SEED}_s3_fev_smp" \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:2048 8:8192 16:32768 --smart-multi-patch --batch-size 64 --clip-nonnegative
fi

echo "=== TSFM V6.1 DUAL-MODEL RUN COMPLETE ==="
