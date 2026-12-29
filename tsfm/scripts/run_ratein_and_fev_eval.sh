#!/usr/bin/env bash
# GPU validation suite for:
#   1) Parameter-free RateIN causal multi-rate + multi-context backtest on ALL 96 GIFT-Eval dev_clean configs
#      (STRICTLY dev_clean -- NEVER touches GIFT-Eval test!)
#   2) Independent external benchmark fev-bench (100 tasks + strict 0-overlap unseen breakdown)
#      comparing Base vs RateIN across our Hybrid (V4 & V5 10M) and 100% Pure Synthetic (V4 Synth Long+) tracks.
#
# Expected uploaded checkpoints (under ckpts/ inside tsfm/):
#   ckpts/v4_hybrid_s2_ema.pt    (15.78M, bidirectional hybrid champion)
#   ckpts/v4_synth_long_last.pt  (15.78M, 100% pure synthetic champion)
#   ckpts/v5_full_s3_ema.pt      (10.13M, causal DHF + GroupAttention hybrid)
#
# 100% idempotent (skips any already completed report CSV).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
CKPT_V4H=${CKPT_V4H:-ckpts/v4_hybrid_s2_ema.pt}
CKPT_V4S=${CKPT_V4S:-ckpts/v4_synth_long_last.pt}
CKPT_V5=${CKPT_V5:-ckpts/v5_full_s3_ema.pt}

for f in "$CKPT_V4H" "$CKPT_V4S" "$CKPT_V5"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing required checkpoint: $f" >&2
        exit 1
    fi
done

[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

eval_dev_ratein() {
    local ckpt=$1 name=$2 bs=$3 mv_flag=$4
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    echo "=== GIFT-Eval dev_clean RateIN: $name ==="
    $PY -u scripts/eval_gift.py \
        --model "$ckpt" --split dev_clean --name "$name" \
        --max-context 8192 --batch-size "$bs" --clip-nonnegative \
        "$mv_flag" --ratein --ratein-tau 0.08 --ratein-base-bonus 0.05 --ratein-windows 2
}

eval_fev() {
    local ckpt=$1 name=$2 bs=$3 mv_flag=$4 ratein_flag=$5
    if [ -f "reports/fev_bench/${name}_report.md" ]; then
        echo "skipping existing reports/fev_bench/${name}_report.md"
        return 0
    fi
    echo "=== fev-bench (100 tasks + strict 0-overlap): $name ==="
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$ckpt" --name "$name" \
        --max-context 8192 --batch-size "$bs" --clip-nonnegative \
        "$mv_flag" "$ratein_flag"
}

# --- PART 1: GIFT-Eval dev_clean (96 configs) with RateIN ---
eval_dev_ratein "$CKPT_V4H" "v4_hybrid_s2_ema_ratein_ctx8192_clip0"  128 "--no-multivariate-group"
eval_dev_ratein "$CKPT_V4S" "v4_synth_long_last_ratein_ctx8192_clip0" 128 "--no-multivariate-group"
eval_dev_ratein "$CKPT_V5"  "v5_full_s3_ema_mv_ratein_ctx8192_clip0"   64 "--multivariate-group"

# --- PART 2: Independent fev-bench (100 tasks, Base vs RateIN) ---
eval_fev "$CKPT_V4H" "v4_hybrid_s2_base"    128 "--no-multivariate-group" "--no-ratein"
eval_fev "$CKPT_V4H" "v4_hybrid_s2_ratein"  128 "--no-multivariate-group" "--ratein"
eval_fev "$CKPT_V4S" "v4_synth_long_base"   128 "--no-multivariate-group" "--no-ratein"
eval_fev "$CKPT_V4S" "v4_synth_long_ratein" 128 "--no-multivariate-group" "--ratein"
eval_fev "$CKPT_V5"  "v5_full_s3_mv_base"    64 "--multivariate-group"    "--no-ratein"
eval_fev "$CKPT_V5"  "v5_full_s3_mv_ratein"  64 "--multivariate-group"    "--ratein"

echo "=== ALL RATEIN + FEV-BENCH EVALUATIONS COMPLETE ==="
