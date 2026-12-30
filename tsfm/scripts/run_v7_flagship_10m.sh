#!/usr/bin/env bash
# TSFM v7-10M Flagship All-In Run (9.98M exact params = 9,981,918, 12L Pure-Univariate 41Q Multi-Patch)
# Target hardware: 1x H100 (80 GB) or H200 (141 GB) spot (~14-17h) [or L40S 48 GB fallback (~30-34h)], 280 GiB disk!
#
# Corpus (~121 GB raw -> ~78-85 GB packed, ~22-25B real pts, 100% zero-leak vs GIFT-Eval):
#   - 100% of Salesforce/GiftEvalPretrain non-climate (85 families, 111.2 GB) + ~4.5 GB spread era5/cmip6
#   - + 8 strictly whitelisted zero-leak families from autogluon/chronos_datasets (~5.5 GB:
#       dominick, wiki_daily_100k, ushcn_daily, mexico_city_bikes, ercot, exchange_rate,
#       weatherbench_weekly, weatherbench_daily capped at 2.5 GB)
#   - + Physical block-mean multi-frequency aggregation (x4,6,7,8,12,24,30) + 2/3-series Real-TSMixup
#
# 4-Stage Curriculum (65.0M total episodes = 4x v6.1, 2.6x V4 S3):
#   Stage 1: 15.0M pure synthetic (L <= 8192, lr=1.0e-3)
#   Stage 2: 30.0M broad hybrid (70% real, L <= 32768, p=4 up to 4K, p=8 up to 16K, p=16 up to 32K, lr=3.0e-4)
#   Stage 3: 15.0M short+medium balanced sharpness polish (75% real, lr=1.2e-4)
#   Stage 4:  5.0M low-LR cosine annealing (75% real, lr=5.0e-5 -> 5.0e-6, ema=0.9998)
#
# Strictly evaluates ONLY on GIFT-Eval dev_clean (96 configs) and independent fev-bench (100 tasks + 0-overlap).
# NEVER touches GIFT-Eval test! 100% idempotent (--resume + skip completed evals).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}

# Auto-scale batch size for H100/H200 (>=70 GiB VRAM) vs L40S (48 GiB VRAM) unless overridden
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    DEFAULT_BS1=128
    DEFAULT_BS2=64
else
    DEFAULT_BS1=64
    DEFAULT_BS2=32
fi
BATCH_S1=${BATCH_S1:-$DEFAULT_BS1}
BATCH_S2=${BATCH_S2:-$DEFAULT_BS2}
COMPILE=${COMPILE:-1}
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then
    COMPILE_FLAG="--compile-model"
fi

EP_S1=${EP_S1:-15000000}
EP_S2=${EP_S2:-30000000}
EP_S3=${EP_S3:-15000000}
EP_S4=${EP_S4:-5000000}
REAL_MIX_S2=${REAL_MIX_S2:-0.70}
REAL_MIX_S3=${REAL_MIX_S3:-0.75}
REAL_MIX_S4=${REAL_MIX_S4:-0.75}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.45}
LIN_WEIGHT=${LIN_WEIGHT:-0.20}
LIN_CLAMP=${LIN_CLAMP:-10.0}
SHORT_H_WEIGHT=${SHORT_H_WEIGHT:-0.40}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-120.0}
PACKED_DIR=${PACKED_DIR:-data/v7_multisource_85gb_packed}
BASE="runs/v7_10m_s${SEED}"

echo "=== TSFM v7-10M Flagship | GPU=${GPU_MIB} MiB | BS1=${BATCH_S1} BS2=${BATCH_S2} | COMPILE=${COMPILE} | WORKERS=${WORKERS} ==="

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 1) Download & reservoir-pack ~121 GB raw -> ~78-85 GB packed (100% zero-leak GiftEvalPretrain + Chronos whitelist)
if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/v7_multisource_raw \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 65000 \
        --max-shards-per-subset 150 \
        --max-series-per-subset 400000 \
        --climate-max-mb 2500 \
        --include-chronos-clean \
        --chronos-weather-max-mb 2500 \
        --delete-arrow-after-pack
fi

$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v7_stage2_hybrid_32k.yaml'), subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5', 'chronos_weatherbench_daily', 'chronos_weatherbench_weekly'))
chr_fams = [(n, round(p, 4)) for p, n in pairs if n.startswith('chronos_')]
print(f'V7 Multi-Source Corpus: {len(pairs)} families, {man[\"n_series\"]:,} series, {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB packed | climate_total={clim:.1%}')
print('Top 12 family draw probs:', [(n, round(p, 4)) for p, n in pairs[:12]])
print('Chronos clean families:', chr_fams)
"

# 2) Stage 1: 15.0M pure synthetic pretrain (L <= 8192, p={4,8,16})
if [ ! -f "$BASE/stage1_synth/eval.json" ]; then
    mkdir -p "$BASE/stage1_synth"
    $PY -u scripts/train.py \
        --model tsfm_v7_10m --data-config configs/v7_stage1_synth.yaml --run-dir "$BASE/stage1_synth" \
        --total-episodes "$EP_S1" --batch-size "$BATCH_S1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 $COMPILE_FLAG \
        --lr 1.0e-3 --warmup-steps 1200 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9995 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage1_synth/train.log"
fi

# 3) Stage 2: 30.0M broad hybrid (70% real, L <= 32768, block-mean x4..30 + 2/3-series Real-TSMixup)
if [ ! -f "$BASE/stage2_hybrid/eval.json" ]; then
    mkdir -p "$BASE/stage2_hybrid"
    $PY -u scripts/train.py \
        --model tsfm_v7_10m --data-config configs/v7_stage2_hybrid_32k.yaml --run-dir "$BASE/stage2_hybrid" \
        --total-episodes "$EP_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --lr 3.0e-4 --warmup-steps 1200 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9996 --eval-every 8000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S2" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/stage2_hybrid/train.log"
fi

# 4) Stage 3: 15.0M short+medium sharpness polish (75% real, higher short/D/W/M density)
if [ ! -f "$BASE/stage3_balanced/eval.json" ]; then
    mkdir -p "$BASE/stage3_balanced"
    $PY -u scripts/train.py \
        --model tsfm_v7_10m --data-config configs/v7_stage3_short_balanced.yaml --run-dir "$BASE/stage3_balanced" \
        --total-episodes "$EP_S3" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage2_hybrid/ema.pt" \
        --lr 1.2e-4 --warmup-steps 800 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9997 --eval-every 6000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S3" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/stage3_balanced/train.log"
fi

# 5) Stage 4: 5.0M low-LR cosine annealing across full 32..32768 spectrum (ema=0.9998)
if [ ! -f "$BASE/stage4_anneal/eval.json" ]; then
    mkdir -p "$BASE/stage4_anneal"
    $PY -u scripts/train.py \
        --model tsfm_v7_10m --data-config configs/v7_stage4_anneal.yaml --run-dir "$BASE/stage4_anneal" \
        --total-episodes "$EP_S4" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$((SEED + 2))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage3_balanced/ema.pt" \
        --lr 5.0e-5 --min-lr-ratio 0.1 --warmup-steps 500 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.9998 --eval-every 4000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX_S4" \
        --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/stage4_anneal/train.log"
fi

# 6) Random-walk anchoring probes
$PY -u scripts/probe_rw.py --model "$BASE/stage1_synth/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage4_anneal/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage4_anneal/last.pt" --device cuda --no-full-horizon

# 7) GIFT-Eval dev_clean ONLY (96 configs) — progression across stages + ablation of 4K/16K/32K multi-patch
eval_dev_mp() {
    local ckpt=$1 name=$2 spec1=$3 spec2=$4 spec3=$5
    if [ ! -f "reports/gift_eval/${name}_devclean.csv" ]; then
        $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
            --multi-patch "$spec1" "$spec2" "$spec3" --smart-multi-patch --batch-size 64 --clip-nonnegative
    fi
}

eval_dev_mp "$BASE/stage1_synth/ema.pt"    "v7_10m_s${SEED}_s1_synth_smp4k16k32k"  4:4096 8:16384 16:32768
eval_dev_mp "$BASE/stage2_hybrid/ema.pt"   "v7_10m_s${SEED}_s2_hyb_smp4k16k32k"    4:4096 8:16384 16:32768
eval_dev_mp "$BASE/stage3_balanced/ema.pt" "v7_10m_s${SEED}_s3_bal_smp4k16k32k"    4:4096 8:16384 16:32768
eval_dev_mp "$BASE/stage4_anneal/ema.pt"   "v7_10m_s${SEED}_s4_ema_smp4k16k32k"    4:4096 8:16384 16:32768
eval_dev_mp "$BASE/stage4_anneal/ema.pt"   "v7_10m_s${SEED}_s4_ema_smp2k8k32k"     4:2048 8:8192  16:32768
eval_dev_mp "$BASE/stage4_anneal/last.pt"  "v7_10m_s${SEED}_s4_last_smp4k16k32k"   4:4096 8:16384 16:32768

if [ ! -f "reports/gift_eval/v7_10m_s${SEED}_s4_ema_p8_ctx16k_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$BASE/stage4_anneal/ema.pt" --split dev_clean \
        --name "v7_10m_s${SEED}_s4_ema_p8_ctx16k" \
        --max-context 16384 --patch-size 8 --batch-size 64 --clip-nonnegative
fi

# 8) Independent fev-bench (100 tasks + strict 0-overlap against GiftEvalPretrain + Chronos whitelist!)
if [ ! -f "reports/fev_bench/v7_10m_s${SEED}_s4_fev_smp_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage4_anneal/ema.pt" --name "v7_10m_s${SEED}_s4_fev_smp" \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch --batch-size 64 --clip-nonnegative
fi

echo "=== TSFM V7-10M FLAGSHIP RUN COMPLETE ==="
