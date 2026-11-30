#!/usr/bin/env bash
# One experiment, end to end: training (fp32, pinball averaged per series), then GIFT-Eval
# (symmetric averaging, full-horizon queries), the capability suites and the anchoring probe.
#
#     bash scripts/run_experiment.sh jepa_e0_n3 [name] [episodes]      # from tsfm/; rerun to resume
#     SEED=1 bash scripts/run_experiment.sh jepa_e0_n3 jepa_e0_n3_s1
#     # best model: long-context post-training of N3 (1M episodes, lr 3e-4)
#     DATA=configs/train_long.yaml INIT=runs/approach1/jepa_e0_n3/best.pt LR=3e-4 WARMUP=200 \
#         bash scripts/run_experiment.sh jepa_e0_n3 jepa_e0_n3_long 1000000
#
# Default: 4M episodes of configs/train_v6.yaml. PY overrides the interpreter (default
# .venv/bin/python), WORKERS the number of data workers (default 12; ~1 per spare vCPU on a cloud
# VM), DATA the training distribution, SEED the training seed (default 0), INIT a checkpoint to
# start from (post-training stage), LR / WARMUP the peak learning rate / warmup steps, MAXCTX the
# GIFT-Eval context length (default 2048). GIFT=0 skips GIFT-Eval and the anchoring probe (synthetic
# selection runs: GIFT is kept for frozen finalists, docs/campagne-timestral-5m.md).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
DATA=${DATA:-configs/train_v6.yaml}
MAXCTX=${MAXCTX:-2048}
GIFT=${GIFT:-1}
MODEL=${1:?model preset, see tsfm.models.MODEL_PRESETS (best: jepa_e0_n3)}
NAME=${2:-$MODEL}
EPISODES=${3:-4000000}
DIR=runs/approach1/$NAME
OUT=reports/gift_eval/approach1
mkdir -p "$DIR"

$PY -u scripts/train.py --model "$MODEL" --data-config "$DATA" --run-dir "$DIR" \
    --total-episodes "$EPISODES" --batch-size 64 --num-workers "$WORKERS" ${SEED:+--seed $SEED} ${INIT:+--init-from $INIT} ${LR:+--lr $LR} ${WARMUP:+--warmup-steps $WARMUP} \
    --resume 2>&1 | tee -a "$DIR/train.log"
if [ -f "$DIR/eval.json" ]; then
    if [ "$GIFT" = 1 ]; then
        $PY -u scripts/eval_gift.py --model "$DIR/best.pt" --out-dir "$OUT" --max-context "$MAXCTX" --full-horizon 2>&1 | tee "$DIR/gift_eval.log"
    fi
    if [ -d data/holdouts/holdout_v2 ]; then  # capability suites (roadmap §13)
        $PY -u scripts/eval_suites.py --models "$DIR/best.pt" --name "$NAME" 2>&1 | tail -16 | tee "$DIR/suites.log"
    fi
    if [ "$GIFT" = 1 ]; then
        $PY -u scripts/probe_anchoring.py --model "$DIR/best.pt" --full-horizon --out "$DIR/probe.json" 2>&1 | tee "$DIR/probe.log"
    fi
fi
