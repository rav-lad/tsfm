#!/usr/bin/env bash
# TSFM V8-10M Fast Validation Pilot (~1.5-2h on 1x H100 spot, ~$3-$4, 100 GiB disk)
# Validates EVERY V8 upgrade before committing to the full flagship run:
#   1. GPU pytest gate including torch.compile(dynamic=True) + bf16 AMP + NorMuon + CovariateAdapterV8
#   2. Multi-source real slice (~12 GB incl. rescued ushcn_daily + real timestamps)
#   3. Core V8 (~8.3M): 3.0M synth + 5.0M hybrid with NorMuon + WSD + Full-Sequence Tiled DHF + Calendar + compile=1
#   4. Adapter V8-Pro (~9.95M): 1.5M CovSynth episodes on frozen V8-Core (~10 min)
#   5. Evaluates ONLY on GIFT-Eval dev_clean (96 configs) + fev-bench (base vs with-covariates!)
#      NEVER touches GIFT-Eval test!
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    BS1=${BS1:-128}
    BS2=${BS2:-64}
    BS_AD=${BS_AD:-64}
else
    BS1=${BS1:-64}
    BS2=${BS2:-32}
    BS_AD=${BS_AD:-32}
fi

COMPILE=${COMPILE:-1}
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then
    COMPILE_FLAG="--compile-model"
fi

PACKED_DIR=${PACKED_DIR:-data/v8_pilot_12gb_packed}
BASE="runs/v8_pilot_s${SEED}"

echo "=== TSFM V8-10M Validation Pilot | GPU=${GPU_MIB} MiB | BS1=${BS1} BS2=${BS2} | COMPILE=${COMPILE} ==="

# 1) Full V8 + compile + P0 pytest gate on GPU!
$PY -m pytest -q tests/models/test_v8_architecture.py tests/benchmarks/test_p0_eval_tools.py

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 2) Download & pack diverse ~12 GB real slice with authentic timestamps + rescued ushcn_daily
if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/v8_pilot_raw \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb 12.0 \
        --max-mb-per-subset 300 \
        --max-shards-per-subset 4 \
        --max-series-per-subset 40000 \
        --climate-max-mb 300 \
        --include-chronos-clean \
        --chronos-weather-max-mb 300 \
        --delete-arrow-after-pack
fi

$PY -c "
import json, numpy as np
from pathlib import Path
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
idx = np.load('$PACKED_DIR/index.npz', allow_pickle=False)
ts_cov = float(np.isfinite(idx['start_epoch_s']).mean()) if 'start_epoch_s' in idx else 0.0
ushcn = man.get('subset_counts', {}).get('chronos_ushcn_daily', 0)
print(f'V8 Pilot Corpus: {man[\"n_subsets\"]} families, {man[\"n_series\"]:,} series, {man[\"size_mb\"]/1024:.2f} GB | real_timestamps={ts_cov:.1%} | chronos_ushcn_daily={ushcn:,}')
"

# 3) Core Stage 1: 3.0M pure synth (NorMuon + WSD flat plateau + Tiled DHF + compile)
if [ ! -f "$BASE/stage1_synth/eval.json" ]; then
    mkdir -p "$BASE/stage1_synth"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage1_synth.yaml --run-dir "$BASE/stage1_synth" \
        --total-episodes 3000000 --batch-size "$BS1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 $COMPILE_FLAG \
        --optimizer normuon --muon-lr-mult 1.5 --lr 1.0e-3 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.0 --warmup-steps 500 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9995 --eval-every 4000 \
        2>&1 | tee -a "$BASE/stage1_synth/train.log"
fi

# 4) Core Stage 2: 5.0M hybrid 32K (NorMuon + WSD 20% linear decay + Calendar + Reverso Aug)
if [ ! -f "$BASE/stage2_hybrid/eval.json" ]; then
    mkdir -p "$BASE/stage2_hybrid"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage2_hybrid_32k.yaml --run-dir "$BASE/stage2_hybrid" \
        --total-episodes 5000000 --batch-size "$BS2" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 4.0e-4 --min-lr-ratio 0.05 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.20 --warmup-steps 400 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9996 --eval-every 5000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.70 \
        --real-subsample-prob 0.45 --reverso-aug-prob 1.0 \
        2>&1 | tee -a "$BASE/stage2_hybrid/train.log"
fi

# 5) Adapter Stage 3 (V8-Pro ~9.95M): Freeze V8-Core, train 1.65M CovariateAdapterV8 on 1.5M CovSynth
if [ ! -f "$BASE/stage3_adapter/eval.json" ]; then
    mkdir -p "$BASE/stage3_adapter"
    $PY -u scripts/train.py \
        --model tsfm_v8_pro --data-config configs/v8_stage4_adapter_covsynth.yaml --run-dir "$BASE/stage3_adapter" \
        --total-episodes 1500000 --batch-size "$BS_AD" --num-workers "$WORKERS" \
        --seed "$((SEED + 2))" --resume --amp-bf16 \
        --init-from "$BASE/stage2_hybrid/ema.pt" --allow-partial-init --freeze-backbone-for-adapter \
        --optimizer adamw --lr 5.0e-4 --min-lr-ratio 0.05 --weight-decay 0.01 \
        --lr-schedule cosine --warmup-steps 300 \
        --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --real-corpus-dir "$PACKED_DIR" --covsynth-prob 1.0 --ema-decay 0.9995 --eval-every 5000 \
        2>&1 | tee -a "$BASE/stage3_adapter/train.log"
fi

# 6) Probes + GIFT-Eval dev_clean ONLY (with calendar vs no-calendar check!)
$PY -u scripts/probe_rw.py --model "$BASE/stage2_hybrid/ema.pt" --device cuda --no-full-horizon

if [ ! -f "reports/gift_eval/v8_pilot_core_smp_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$BASE/stage2_hybrid/ema.pt" --split dev_clean --name v8_pilot_core_smp \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS2"
fi

# 7) fev-bench: verify CovariateAdapterV8 lift (no-cov vs with-cov on the exact same V8-Pro checkpoint!)
if [ ! -f "reports/fev_bench/v8_pilot_pro_nocov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage3_adapter/ema.pt" --name v8_pilot_pro_nocov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --no-use-covariates --batch-size "$BS2"
fi

if [ ! -f "reports/fev_bench/v8_pilot_pro_withcov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage3_adapter/ema.pt" --name v8_pilot_pro_withcov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --use-covariates --batch-size "$BS2"
fi

echo "=== TSFM V8-10M VALIDATION PILOT COMPLETE ==="
