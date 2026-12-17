#!/usr/bin/env bash
# Research 08 (reports/research/08_synthetic_generators): one generator experiment, resumable.
#
#     bash scripts/run_research08.sh <name> <data-config> [episodes] [seed]
#     FINAL=1 bash scripts/run_research08.sh ...   # stage C: + long post-training + GIFT test
#     RUN_ROOT=runs/r09 OUT_DIR=reports/research/09_ratio_horizon_contexte/gift ...   # other experiment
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
RUN_ROOT=${RUN_ROOT:-runs/r08}
DIR=$RUN_ROOT/$NAME
OUT=${OUT_DIR:-reports/research/08_synthetic_generators/gift}
mkdir -p "$DIR" "$OUT"

guarded() {  # run_dir cmd... : retry (with --resume) up to 3 times; kill the trainer if its log is silent > 10 min
    local d=$1; shift
    for attempt in 1 2 3; do
        [ -f "$d/eval.json" ] && return 0
        ( while sleep 60; do
              [ -f "$d/train.log" ] && [ $(( $(date +%s) - $(stat -c %Y "$d/train.log") )) -gt 600 ] || continue
              echo "stall guard: no log output for 10 min, killing trainer ($(date -u))" >> "$d/train.log"
              pkill -f -- "--run-dir $d " || true
          done ) &
        local g=$!
        if "$@" 2>&1 | tee -a "$d/train.log"; then kill $g 2>/dev/null || true; return 0; fi
        kill $g 2>/dev/null || true
        echo "train attempt $attempt failed ($(date -u)), resuming" >> "$d/train.log"
    done
    return 1
}
# A DataLoader worker that loses a batch (e.g. its /dev/shm file removed under it) makes the main
# process wait forever: the guard turns that into a resume from the last checkpoint.
[ -f "$DIR/eval.json" ] || guarded "$DIR" $PY -u scripts/train.py --model tsfm --data-config "$DATA" --run-dir "$DIR" \
    --total-episodes "$EPISODES" --batch-size 64 --num-workers "$WORKERS" --seed "$SEED" --resume
gift() {  # ckpt name split
    local f=$2; [ "$3" = dev ] && f=${2}_dev
    [ -f "$OUT/$f.csv" ] || $PY -u scripts/eval_gift.py --model "$1" --name "$2" --split "$3" --out-dir "$OUT" \
        --max-context 2048 --full-horizon 2>&1 | tail -14 | tee "$DIR/gift_$3_$(basename "$2").log"
}
gift "$DIR/last.pt" "$NAME" dev

if [ "${FINAL:-0}" = 1 ]; then
    gift "$DIR/last.pt" "$NAME" test
    LDIR=$RUN_ROOT/${NAME}_long
    LDATA=${LONG_DATA:-${DATA%.yaml}_long.yaml}
    mkdir -p "$LDIR"
    [ -f "$LDIR/eval.json" ] || guarded "$LDIR" $PY -u scripts/train.py --model tsfm --data-config "$LDATA" \
        --run-dir "$LDIR" --total-episodes 1000000 --batch-size 64 --num-workers "$WORKERS" --seed "$SEED" \
        --init-from "$DIR/last.pt" --lr 3e-4 --warmup-steps 200 --resume
    gift "$LDIR/last.pt" "${NAME}_long" dev
    gift "$LDIR/last.pt" "${NAME}_long" test
fi
touch "$DIR/DONE"
