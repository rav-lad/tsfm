#!/usr/bin/env bash
# TSFM V8-Pro Flagship All-In Run (~9.95M <= 10.0M total: 8.3M Core + 1.65M CovariateAdapterV8)
# Target hardware: 1x H100 (80 GB) spot (~16-20h with torch.compile=1, ~$35-$45), 280 GiB disk!
#
# Stage 1: 15.0M pure synth (NorMuon + WSD plateau + Full-Sequence Tiled DHF + Value Residual)
# Stage 2: 30.0M hybrid 32K (NorMuon + WSD plateau + Authentic Real Calendar + Reverso Aug, 70% real)
# Stage 3: 15.0M short+medium sharpness + WSD linear decay tail (75% real, ema=0.9998)
# Stage 4: 12.0M CovSynth (frozen 8.3M core -> 1.65M CovariateAdapterV8, 0.000% univariate drift!)
# Eval:    dev_clean + (optional EVAL_OFFICIAL_TEST=1 for final GIFT-Eval test + Datadog BOOM + fev-bench U51)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
EVAL_OFFICIAL_TEST=${EVAL_OFFICIAL_TEST:-0}

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    BS1=${BS1:-128}
    BS2=${BS2:-64}
    BS_AD=${BS_AD:-64}
    BS_EVAL=${BS_EVAL:-128}
else
    BS1=${BS1:-64}
    BS2=${BS2:-32}
    BS_AD=${BS_AD:-32}
    BS_EVAL=${BS_EVAL:-64}
fi

COMPILE=${COMPILE:-1}
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then
    COMPILE_FLAG="--compile-model"
fi

PACKED_DIR=${PACKED_DIR:-data/v8_multisource_85gb_packed}
BASE="runs/v8_10m_s${SEED}"

echo "=== TSFM V8-10M Flagship | GPU=${GPU_MIB} MiB | BS1=${BS1} BS2=${BS2} | COMPILE=${COMPILE} ==="

$PY -m pytest -q tests/models/test_v8_architecture.py tests/benchmarks/test_p0_eval_tools.py

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 1) Full ~121 GB leak-free corpus (GiftEvalPretrain + Chronos whitelist incl. rescued ushcn_daily + real timestamps)
if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/v8_multisource_raw \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb 120.0 \
        --max-mb-per-subset 65000 \
        --max-shards-per-subset 150 \
        --max-series-per-subset 400000 \
        --climate-max-mb 2500 \
        --include-chronos-clean \
        --chronos-weather-max-mb 2500 \
        --delete-arrow-after-pack
fi

$PY -c "
import json, numpy as np
from pathlib import Path
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
idx = np.load('$PACKED_DIR/index.npz', allow_pickle=False)
ts_cov = float(np.isfinite(idx['start_epoch_s']).mean()) if 'start_epoch_s' in idx else 0.0
ushcn = man.get('subset_counts', {}).get('chronos_ushcn_daily', 0)
print(f'V8 Flagship Corpus: {man[\"n_subsets\"]} families, {man[\"n_series\"]:,} series, {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB | real_timestamps={ts_cov:.1%} | chronos_ushcn_daily={ushcn:,}')
"

# 2) Stage 1: 15.0M pure synth (NorMuon + WSD plateau)
if [ ! -f "$BASE/stage1_synth/eval.json" ]; then
    mkdir -p "$BASE/stage1_synth"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage1_synth.yaml --run-dir "$BASE/stage1_synth" \
        --total-episodes 15000000 --batch-size "$BS1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 $COMPILE_FLAG \
        --optimizer normuon --muon-lr-mult 1.5 --lr 1.0e-3 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.0 --warmup-steps 1200 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9995 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage1_synth/train.log"
fi

# 3) Stage 2: 30.0M hybrid 32K (NorMuon + WSD plateau + Real Calendar + Reverso Aug)
if [ ! -f "$BASE/stage2_hybrid/eval.json" ]; then
    mkdir -p "$BASE/stage2_hybrid"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage2_hybrid_32k.yaml --run-dir "$BASE/stage2_hybrid" \
        --total-episodes 30000000 --batch-size "$BS2" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 4.0e-4 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.0 --warmup-steps 1200 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9996 --eval-every 8000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.70 \
        --real-subsample-prob 0.45 --reverso-aug-prob 1.0 \
        2>&1 | tee -a "$BASE/stage2_hybrid/train.log"
fi

# 4) Stage 3: 15.0M short+medium sharpness + WSD linear decay tail (ema=0.9998)
if [ ! -f "$BASE/stage3_anneal/eval.json" ]; then
    mkdir -p "$BASE/stage3_anneal"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage3_anneal.yaml --run-dir "$BASE/stage3_anneal" \
        --total-episodes 15000000 --batch-size "$BS2" --num-workers "$WORKERS" \
        --seed "$((SEED + 2))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage2_hybrid/ema.pt" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 2.5e-4 --min-lr-ratio 0.02 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.35 --warmup-steps 600 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9998 --eval-every 6000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.75 \
        --real-subsample-prob 0.45 --reverso-aug-prob 0.75 \
        2>&1 | tee -a "$BASE/stage3_anneal/train.log"
fi

# 5) Stage 4 (V8-Pro ~9.95M): Frozen V8-Core + 12.0M CovSynth for 1.65M CovariateAdapterV8
if [ ! -f "$BASE/stage4_pro_adapter/eval.json" ]; then
    mkdir -p "$BASE/stage4_pro_adapter"
    $PY -u scripts/train.py \
        --model tsfm_v8_pro --data-config configs/v8_stage4_adapter_covsynth.yaml --run-dir "$BASE/stage4_pro_adapter" \
        --total-episodes 12000000 --batch-size "$BS_AD" --num-workers "$WORKERS" \
        --seed "$((SEED + 3))" --resume --amp-bf16 \
        --init-from "$BASE/stage3_anneal/ema.pt" --allow-partial-init --freeze-backbone-for-adapter \
        --optimizer adamw --lr 4.0e-4 --min-lr-ratio 0.05 --weight-decay 0.01 \
        --lr-schedule cosine --warmup-steps 800 \
        --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --real-corpus-dir "$PACKED_DIR" --covsynth-prob 1.0 --ema-decay 0.9996 --eval-every 8000 \
        2>&1 | tee -a "$BASE/stage4_pro_adapter/train.log"
fi

# 6) Random-walk probe + GIFT-Eval dev_clean (96 configs)
$PY -u scripts/probe_rw.py --model "$BASE/stage3_anneal/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage4_pro_adapter/ema.pt" --device cuda --no-full-horizon

for stage_pair in "s2:$BASE/stage2_hybrid/ema.pt" "s3:$BASE/stage3_anneal/ema.pt" "s4pro:$BASE/stage4_pro_adapter/ema.pt"; do
    tag="${stage_pair%%:*}"
    ckpt="${stage_pair#*:}"
    if [ ! -f "reports/gift_eval/v8_10m_${tag}_smp_devclean.csv" ]; then
        $PY -u scripts/eval_gift.py \
            --model "$ckpt" --split dev_clean --name "v8_10m_${tag}_smp" \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL"
    fi
done

# 7) fev-bench (with & without covariates + fixed U51 strict 0-overlap audit)
if [ ! -f "reports/fev_bench/v8_10m_pro_fev_withcov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage4_pro_adapter/ema.pt" --name v8_10m_pro_fev_withcov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --use-covariates --batch-size "$BS_EVAL"
fi

# 8) Optional final official GIFT-Eval test + Datadog BOOM (enable ONLY on final approved flagship!)
if [ "$EVAL_OFFICIAL_TEST" = "1" ]; then
    if [ ! -f "reports/gift_eval/v8_10m_official_test.csv" ]; then
        $PY -u scripts/eval_gift.py \
            --model "$BASE/stage4_pro_adapter/ema.pt" --split test --name v8_10m_official_test \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL"
    fi
    $PY -u scripts/analyze_gift.py --summary reports/gift_eval/v8_10m_official_test.csv
    if [ ! -f "data/boom/.download_complete" ]; then
        $PY -u scripts/eval_boom.py --download --root data/boom
    fi
    if [ ! -f "reports/boom/v8_10m_official_boom.md" ]; then
        $PY -u scripts/eval_boom.py \
            --model "$BASE/stage4_pro_adapter/ema.pt" --root data/boom --name v8_10m_official_boom \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL" --resume
    fi
fi

echo "=== TSFM V8-10M FLAGSHIP COMPLETE ==="
