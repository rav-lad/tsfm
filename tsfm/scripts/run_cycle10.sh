#!/usr/bin/env bash
# Cycle 10 (reports/research/10_cycle_ctx2): inference-context evaluations and continuation runs
# from the ctx2 long checkpoints. Resumable: every step is skipped when its output exists.
#
#     bash scripts/run_cycle10.sh eval <checkpoint> <name> <dev|test> <max_context>
#     bash scripts/run_cycle10.sh cont <name> <data-config> <seed> <init checkpoint> [extra train flags...]
#
# eval: scripts/eval_gift.py --full-horizon (symmetric averaging on, as for every reported score),
#       forecasts saved for the test split (--save-preds), full log kept (time, peak GPU memory).
# cont: continuation with the long post-training procedure of research 08/09: 1M episodes,
#       batch 64, lr 3e-4, warmup 200, cosine to 0.1, new optimizer, --init-from the checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-44}
# OUT / RUNS may be overridden (cycle 11 reuses this driver with its own output folders)
RUNS=${RUNS:-runs/c10}
OUT=${OUT:-reports/research/10_cycle_ctx2/gift}
PRED=${PRED:-$RUNS/preds}
mkdir -p "$OUT" "$PRED" "$RUNS"

case "$1" in
eval)
    ckpt=$2; name=$3; split=$4; ctx=$5
    f=$name; [ "$split" = dev ] && f=${name}_dev
    [ -f "$OUT/$f.csv" ] && exit 0
    extra=(); [ "$split" = test ] && extra=(--save-preds "$PRED/$name")
    $PY -u scripts/eval_gift.py --model "$ckpt" --name "$name" --split "$split" --out-dir "$OUT" \
        --max-context "$ctx" --full-horizon --batch-size 256 "${extra[@]}" > "$OUT/$f.log" 2>&1
    tail -3 "$OUT/$f.log"
    ;;
cont)
    name=$2; data=$3; seed=$4; init=$5; shift 5
    d=$RUNS/$name
    mkdir -p "$d"
    for attempt in 1 2 3; do
        [ -f "$d/eval.json" ] && break
        ( while sleep 60; do  # stall guard: lost DataLoader batch -> kill, resume from checkpoint
              [ -f "$d/train.log" ] && [ $(( $(date +%s) - $(stat -c %Y "$d/train.log") )) -gt 600 ] || continue
              echo "stall guard: killing trainer ($(date -u))" >> "$d/train.log"
              pkill -f -- "--run-dir $d " || true
          done ) &
        g=$!
        $PY -u scripts/train.py --model tsfm --data-config "$data" --run-dir "$d" --total-episodes 1000000 \
            --batch-size 64 --num-workers "$WORKERS" --seed "$seed" --init-from "$init" --lr 3e-4 \
            --warmup-steps 200 --resume "$@" 2>&1 | tee -a "$d/train.log" || true
        kill $g 2>/dev/null || true
    done
    [ -f "$d/eval.json" ]
    ;;
*) echo "usage: $0 eval|cont ..."; exit 2 ;;
esac
