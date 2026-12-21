#!/usr/bin/env bash
# Train the reported model and score it on GIFT-Eval. Run from tsfm/; rerun to resume.
#
#     bash scripts/reproduce.sh          # seed 0
#     SEED=1 bash scripts/reproduce.sh   # seed 1
#
# Three stages, each starting from the last checkpoint of the previous one:
#   1. pretrain      4M episodes, lr 1e-3
#   2. long_context  1M episodes, lr 3e-4, contexts up to 8192
#   3. finetune      1M episodes, lr 3e-4, more calendar cycles
# Needs a GPU (about 1 h of training on one L40S). PY overrides the interpreter, WORKERS the
# number of data workers (about one per spare vCPU).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
RUNS=runs/seed$SEED

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

stage() {  # name episodes [extra train flags...]
    local name=$1 episodes=$2; shift 2
    [ -f "$RUNS/$name/eval.json" ] && return 0
    mkdir -p "$RUNS/$name"
    $PY -u scripts/train.py --data-config "configs/$name.yaml" --run-dir "$RUNS/$name" \
        --total-episodes "$episodes" --num-workers "$WORKERS" --seed "$SEED" --resume "$@" \
        2>&1 | tee -a "$RUNS/$name/train.log"
}

stage pretrain     4000000
stage long_context 1000000 --init-from "$RUNS/pretrain/last.pt" --lr 3e-4 --warmup-steps 200
stage finetune     1000000 --init-from "$RUNS/long_context/last.pt" --lr 3e-4 --warmup-steps 200

$PY -u scripts/eval_gift.py --model "$RUNS/finetune/last.pt" --name "tsfm_seed$SEED" \
    --max-context 4096 --full-horizon
