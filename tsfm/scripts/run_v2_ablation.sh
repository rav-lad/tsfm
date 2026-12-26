#!/usr/bin/env bash
# Budget-conscious Nebius L40S ablation queue for TSFM v2 (100% synthetic, ~5.7M params).
#
# Run from tsfm/:
#   bash scripts/run_v2_ablation.sh bf16_check    # ~6-8 min (~$0.30): verify bf16 speed + RW anchoring gate
#   bash scripts/run_v2_ablation.sh v2_data       # ~20-25 min (~$1.00): B arch + v2 data
#   bash scripts/run_v2_ablation.sh v2_arch       # ~20-25 min (~$1.00): tsfm_v2 arch + B data
#   bash scripts/run_v2_ablation.sh v2_full       # ~25-30 min (~$1.20): tsfm_v2 arch + v2 data + hybrid loss
#   bash scripts/run_v2_ablation.sh all           # run bf16_check, then all three arms sequentially
#
# All arms evaluate ONLY on dev_clean (never touches GIFT-Eval test) with --clip-nonnegative.
# Re-running any command safely resumes from last.pt (preemptible-VM friendly).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-16}
SEED=${SEED:-0}
BATCH=${BATCH:-128}
MODE=${1:-bf16_check}
AMP_FLAGS=${AMP_FLAGS:---amp-bf16}

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

run_stage() {
    local run_dir=$1 cfg=$2 model=$3 episodes=$4; shift 4
    [ -f "$run_dir/eval.json" ] && return 0
    mkdir -p "$run_dir"
    $PY -u scripts/train.py \
        --model "$model" --data-config "$cfg" --run-dir "$run_dir" \
        --total-episodes "$episodes" --batch-size "$BATCH" --num-workers "$WORKERS" \
        --seed "$SEED" --resume $AMP_FLAGS "$@" \
        2>&1 | tee -a "$run_dir/train.log"
}

eval_dev() {
    local ckpt=$1 name=$2; shift 2
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "${name}_raw" \
        --max-context 4096 --no-clip-nonnegative "$@"
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "${name}_clip0" \
        --max-context 4096 --clip-nonnegative "$@"
}

run_bf16_check() {
    local dir="runs/v2_ablation_s${SEED}/bf16_check"
    run_stage "$dir" configs/pretrain.yaml tsfm 500000 --lr 1e-3 --warmup-steps 200 --no-final-eval
    $PY -u scripts/probe_rw.py --model "$dir/last.pt" --device cuda --max-ratio 1.08
    echo "bf16_check PASSED (anchoring intact)."
}

run_three_stage() {
    local arm=$1 model=$2 c1=$3 c2=$4 c3=$5; shift 5
    local base="runs/v2_ablation_s${SEED}/${arm}"
    run_stage "$base/stage1" "$c1" "$model" 4000000 --lr 1e-3 --warmup-steps 500 "$@"
    run_stage "$base/stage2" "$c2" "$model" 1000000 --init-from "$base/stage1/last.pt" --lr 3e-4 --warmup-steps 200 "$@"
    run_stage "$base/stage3" "$c3" "$model" 1000000 --init-from "$base/stage2/last.pt" --lr 3e-4 --warmup-steps 200 "$@"
    $PY -u scripts/probe_rw.py --model "$base/stage3/last.pt" --device cuda
    local fh_flag=""
    [ "$model" = "tsfm" ] && fh_flag="--full-horizon"
    eval_dev "$base/stage3/last.pt" "${arm}_s${SEED}" $fh_flag
}

case "$MODE" in
    bf16_check)
        run_bf16_check
        ;;
    v2_data)
        run_three_stage v2_data tsfm configs/v2_pretrain.yaml configs/v2_long_context.yaml configs/v2_finetune.yaml
        ;;
    v2_arch)
        run_three_stage v2_arch tsfm_v2 configs/pretrain.yaml configs/long_context.yaml configs/finetune.yaml \
            --linear-loss-weight 0.30
        ;;
    v2_full)
        run_three_stage v2_full tsfm_v2 configs/v2_pretrain.yaml configs/v2_long_context.yaml configs/v2_finetune.yaml \
            --linear-loss-weight 0.30
        ;;
    all)
        run_bf16_check
        run_three_stage v2_data tsfm configs/v2_pretrain.yaml configs/v2_long_context.yaml configs/v2_finetune.yaml
        run_three_stage v2_arch tsfm_v2 configs/pretrain.yaml configs/long_context.yaml configs/finetune.yaml \
            --linear-loss-weight 0.30
        run_three_stage v2_full tsfm_v2 configs/v2_pretrain.yaml configs/v2_long_context.yaml configs/v2_finetune.yaml \
            --linear-loss-weight 0.30
        ;;
    *)
        echo "Unknown mode: $MODE (use bf16_check | v2_data | v2_arch | v2_full | all)" >&2
        exit 2
        ;;
esac
