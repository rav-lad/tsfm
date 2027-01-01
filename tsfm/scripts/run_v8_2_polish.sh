#!/usr/bin/env bash
# TSFM V8.2-Pro Surgical Polish (~3.5-4h on 1x H100 spot, ~$7-$8, 280 GiB disk)
# Reuses existing V8.1 stage3_anneal/ema.pt (31 MB uploaded to INIT_CORE_CKPT) — ZERO wasted Stages 1-2!
#
#   0. GPU pytest gate + instant zero-retraining calendar ablation on V8.1 s3 (nocal / cal>=60s / cal>=1D)
#   1. Download & pack 52 GB 91-family real corpus (leak-free GiftEvalPretrain + Chronos whitelist)
#   2. V8.2 Stage 4 (6.0M balanced full-spectrum 32..32K + H=8..1024 low-LR polish, regularized cal_proj)
#   3. V8.2 Stage 5 (5.0M CovSynth V8.2 with non-stationary shift distractors + smooth-bounded d_med p=4)
#   4. Evaluate ONLY on GIFT-Eval dev_clean (cal60s / cal1d / nocal) + fev-bench (nocov vs KF-only withcov)
#      NEVER touches GIFT-Eval test or Datadog BOOM!
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
INIT_CORE_CKPT=${INIT_CORE_CKPT:-runs/v8_1_init/stage3_anneal/ema.pt}

if [ ! -f "$INIT_CORE_CKPT" ]; then
    echo "ERROR: Missing INIT_CORE_CKPT at $INIT_CORE_CKPT (upload local nebius_v8_1_flagship/.../stage3_anneal/ema.pt first!)"
    exit 1
fi

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    BS_CORE=${BS_CORE:-128}
    BS_AD=${BS_AD:-128}
    BS_EVAL=${BS_EVAL:-128}
else
    BS_CORE=${BS_CORE:-64}
    BS_AD=${BS_AD:-64}
    BS_EVAL=${BS_EVAL:-64}
fi

COMPILE=${COMPILE:-1}
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then
    COMPILE_FLAG="--compile-model"
fi

PACKED_DIR=${PACKED_DIR:-data/v8_multisource_85gb_packed}
BASE="runs/v8_2_10m_s${SEED}"

echo "=== TSFM V8.2-10M Surgical Polish | GPU=${GPU_MIB} MiB | BS_CORE=${BS_CORE} BS_AD=${BS_AD} | INIT=${INIT_CORE_CKPT} ==="

# 0) GPU pytest gate (runs once before Stage 4 exists)
if [ ! -d "$BASE/stage4_balanced" ]; then
    $PY -m pytest -q tests/models/test_v8_architecture.py tests/benchmarks/test_p0_eval_tools.py
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 0b) Zero-retraining calendar ablation on existing V8.1 stage3_anneal/ema.pt (~14 min total on H100!)
if [ ! -f "reports/gift_eval/v8_1_s3_nocal_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$INIT_CORE_CKPT" --split dev_clean --name v8_1_s3_nocal \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --no-calendar --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/gift_eval/v8_1_s3_cal60s_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$INIT_CORE_CKPT" --split dev_clean --name v8_1_s3_cal60s \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 60 --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/gift_eval/v8_1_s3_cal1d_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$INIT_CORE_CKPT" --split dev_clean --name v8_1_s3_cal1d \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 86400 --batch-size "$BS_EVAL"
fi

# 1) Full 91-family 52 GB packed real corpus (same leak-free GiftEvalPretrain + Chronos whitelist)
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

# 2) V8.2 Stage 4: 6.0M Balanced Full-Spectrum Annealing (32..32K + H=8..1024, regularized cal_proj!)
if [ ! -f "$BASE/stage4_balanced/eval.json" ]; then
    mkdir -p "$BASE/stage4_balanced"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_2_stage4_balanced_anneal.yaml --run-dir "$BASE/stage4_balanced" \
        --total-episodes 6000000 --batch-size "$BS_CORE" --num-workers "$WORKERS" \
        --seed "$((SEED + 10))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$INIT_CORE_CKPT" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 1.2e-4 --min-lr-ratio 0.05 --weight-decay 0.02 \
        --lr-schedule wsd --wsd-decay-frac 0.40 --warmup-steps 400 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.15 --ema-decay 0.9998 --eval-every 6000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.72 \
        --real-subsample-prob 0.45 --reverso-aug-prob 0.75 \
        2>&1 | tee -a "$BASE/stage4_balanced/train.log"
fi

# 3) V8.2 Stage 5: 5.0M CovSynth V8.2 (non-stationary shift distractors + bounded tanh d_med p=4)
if [ ! -f "$BASE/stage5_pro_adapter/eval.json" ]; then
    mkdir -p "$BASE/stage5_pro_adapter"
    $PY -u scripts/train.py \
        --model tsfm_v8_pro --data-config configs/v8_stage4_adapter_covsynth.yaml --run-dir "$BASE/stage5_pro_adapter" \
        --total-episodes 5000000 --batch-size "$BS_AD" --num-workers "$WORKERS" \
        --seed "$((SEED + 11))" --resume --amp-bf16 \
        --init-from "$BASE/stage4_balanced/ema.pt" --allow-partial-init --freeze-backbone-for-adapter \
        --optimizer adamw --lr 4.5e-4 --min-lr-ratio 0.05 --weight-decay 0.01 \
        --lr-schedule cosine --warmup-steps 400 \
        --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --real-corpus-dir "$PACKED_DIR" --covsynth-prob 1.0 --ema-decay 0.9996 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage5_pro_adapter/train.log"
fi

# 4) Probes + GIFT-Eval dev_clean (cal60s, cal1d, nocal + s5pro zero-drift check)
$PY -u scripts/probe_rw.py --model "$BASE/stage4_balanced/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage5_pro_adapter/ema.pt" --device cuda --no-full-horizon

if [ ! -f "reports/gift_eval/v8_2_s4_cal60s_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$BASE/stage4_balanced/ema.pt" --split dev_clean --name v8_2_s4_cal60s \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 60 --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/gift_eval/v8_2_s4_cal1d_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$BASE/stage4_balanced/ema.pt" --split dev_clean --name v8_2_s4_cal1d \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 86400 --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/gift_eval/v8_2_s4_nocal_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$BASE/stage4_balanced/ema.pt" --split dev_clean --name v8_2_s4_nocal \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --no-calendar --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/gift_eval/v8_2_s5pro_cal60s_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$BASE/stage5_pro_adapter/ema.pt" --split dev_clean --name v8_2_s5pro_cal60s \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 60 --batch-size "$BS_EVAL"
fi

# 5) fev-bench (nocov vs KF-only withcov on V8.2-Pro!)
if [ ! -f "reports/fev_bench/v8_2_pro_fev_nocov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage5_pro_adapter/ema.pt" --name v8_2_pro_fev_nocov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 60 --no-use-covariates --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/fev_bench/v8_2_pro_fev_withcov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage5_pro_adapter/ema.pt" --name v8_2_pro_fev_withcov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds 60 --use-covariates --covariate-require-known-future --batch-size "$BS_EVAL"
fi

echo "=== TSFM V8.2-10M SURGICAL POLISH COMPLETE ==="
