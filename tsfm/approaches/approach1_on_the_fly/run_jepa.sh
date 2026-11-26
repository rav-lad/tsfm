#!/usr/bin/env bash
# JEPA forecaster ablations (E0 = no JEPA, E1 = + EMA-target JEPA loss) on the local GPU, fp32.
#
#     bash approaches/approach1_on_the_fly/run_jepa.sh jepa_e0 [name] [episodes]   # from tsfm/; rerun to resume
#     bash approaches/approach1_on_the_fly/run_jepa.sh jepa_e1
#
# Default: 4M episodes (the v1_long budget: GIFT rel. MASE 0.963 sym), horizons up
# to 1024 (train_v2.yaml), pinball averaged per series. Then GIFT-Eval (symmetric
# averaging, 2048-point contexts, full-horizon queries) and the anchoring probe.
# PY overrides the interpreter (the venv launcher may be blocked by Windows Application Control),
# WORKERS the number of data workers (default 12; ~1 per spare vCPU on a cloud VM),
# DATA the training distribution (default configs/train_v2.yaml), LOSSW the loss weightings
# (e.g. inv_sqrt; default none), SEED the training seed (default 0), INIT a checkpoint to start
# from (post-training stage), LR / WARMUP the peak learning rate / warmup steps, MAXCTX the
# GIFT-Eval context length (default 2048).
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PY:-.venv-rocm/Scripts/python.exe}
WORKERS=${WORKERS:-12}
DATA=${DATA:-configs/train_v2.yaml}
MAXCTX=${MAXCTX:-2048}
MODEL=${1:?model preset: jepa_e0 | jepa_e1}
NAME=${2:-$MODEL}
EPISODES=${3:-4000000}
DIR=runs/approach1/$NAME
OUT=reports/gift_eval/approach1
mkdir -p "$DIR"

$PY -u scripts/train.py --model "$MODEL" --data-config "$DATA" --run-dir "$DIR" \
    --total-episodes "$EPISODES" --batch-size 64 --num-workers "$WORKERS" --no-amp --loss-reduction series ${LOSSW:+--loss-weighting $LOSSW} ${SEED:+--seed $SEED} ${INIT:+--init-from $INIT} ${LR:+--lr $LR} ${WARMUP:+--warmup-steps $WARMUP} \
    --resume 2>&1 | tee -a "$DIR/train.log"
if [ -f "$DIR/eval.json" ]; then
    $PY -u scripts/eval_gift.py --model "$DIR/best.pt" --out-dir "$OUT" --max-context "$MAXCTX" --full-horizon 2>&1 | tee "$DIR/gift_eval.log"
    if [ -d data/holdouts/holdout_v2 ]; then  # capability suites (roadmap §13)
        $PY -u scripts/eval_suites.py --models "$DIR/best.pt" --name "$NAME" 2>&1 | tail -16 | tee "$DIR/suites.log"
    fi
    $PY -u scripts/probe_anchoring.py --model "$DIR/best.pt" --full-horizon --out "$DIR/probe.json" 2>&1 | tee "$DIR/probe.log"
fi
