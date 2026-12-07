#!/usr/bin/env bash
# Research 08 (reports/research/08_synthetic_generators): one generator experiment, resumable.
#
#     bash scripts/run_research08.sh <name> <data-config> [episodes] [seed]
#     FINAL=1 bash scripts/run_research08.sh ...   # stage C: + long post-training + GIFT test
#
# Same model (tsfm preset, 4.25M), objective, optimizer, schedule and batch size as the
# baseline recipe (scripts/run_experiment.sh); only the data config changes. Every comparison
# uses last.pt (best.pt is picked on val_id, which is drawn from the *baseline* generator and
# would bias the comparison). Screening and ablations are scored on the GIFT-Eval dev split
# (windows before the test region); the test split is only run with FINAL=1.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-44}
NAME=${1:?run name}
DATA=${2:?data config}
EPISODES=${3:-2000000}
SEED=${4:-0}
DIR=runs/r08/$NAME
OUT=reports/research/08_synthetic_generators/gift
mkdir -p "$DIR" "$OUT"

if [ ! -f "$DIR/eval.json" ]; then
    $PY -u scripts/train.py --model tsfm --data-config "$DATA" --run-dir "$DIR" --total-episodes "$EPISODES" \
        --batch-size 64 --num-workers "$WORKERS" --seed "$SEED" --resume 2>&1 | tee -a "$DIR/train.log"
fi
gift() {  # ckpt name split
    local f=$2; [ "$3" = dev ] && f=${2}_dev
    [ -f "$OUT/$f.csv" ] || $PY -u scripts/eval_gift.py --model "$1" --name "$2" --split "$3" --out-dir "$OUT" \
        --max-context 2048 --full-horizon 2>&1 | tail -14 | tee "$DIR/gift_$3_$(basename "$2").log"
}
gift "$DIR/last.pt" "$NAME" dev

if [ "${FINAL:-0}" = 1 ]; then
    gift "$DIR/last.pt" "$NAME" test
    LDIR=runs/r08/${NAME}_long
    LDATA=${LONG_DATA:-${DATA%.yaml}_long.yaml}
    if [ ! -f "$LDIR/eval.json" ]; then
        $PY -u scripts/train.py --model tsfm --data-config "$LDATA" --run-dir "$LDIR" --total-episodes 1000000 \
            --batch-size 64 --num-workers "$WORKERS" --seed "$SEED" --init-from "$DIR/last.pt" --lr 3e-4 \
            --warmup-steps 200 --resume 2>&1 | tee -a "$LDIR/train.log"
    fi
    gift "$LDIR/last.pt" "${NAME}_long" dev
    gift "$LDIR/last.pt" "${NAME}_long" test
fi
touch "$DIR/DONE"
