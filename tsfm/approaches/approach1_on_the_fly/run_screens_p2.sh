#!/usr/bin/env bash
# Phase-2 screens (see docs/research/research_report.md, section F). Each run = 4M episodes,
# batch 64, lr 1e-3, local GPU in fp32, then GIFT-Eval with symmetric averaging.
#
#     bash approaches/approach1_on_the_fly/run_screens_p2.sh            # from tsfm/; rerun to resume
#     bash approaches/approach1_on_the_fly/run_screens_p2.sh horizon    # one group only
#
# Groups, in order:
#   seeds    v1 baseline with 3 init seeds: the noise floor every other run is read against
#            (the data stream is the same for all seeds; only the weight init differs)
#   horizon  is the rollout the cause of the weak medium / long scores?
#              v2_h1024  : V2 (future tokens), train_v1 contexts, horizons to 1024
#              v2        : V2, train_v2 (adds 2048 contexts), scored at 1024 and 2048 context
#   screens  one change each on top of the v1 baseline:
#              q_period   : calendar periods no longer removed by the holdout band
#              q_signflip : every episode negated with probability 0.5
#              q_asinh    : asinh on inputs, loss in asinh space
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PY:-.venv-rocm/Scripts/python.exe}
EPISODES=${EPISODES:-4000000}
OUT=reports/gift_eval/approach1_p2
GROUPS_TO_RUN=${*:-seeds horizon screens}

run() {  # name, model, data config, extra train flags...
    local name=$1 model=$2 data=$3; shift 3
    local dir=runs/approach1_p2/$name
    mkdir -p "$dir"
    "$PY" -u scripts/train.py --model "$model" --data-config "$data" --run-dir "$dir" \
        --total-episodes "$EPISODES" --batch-size 64 --num-workers 12 --no-amp --resume "$@" 2>&1 | tee -a "$dir/train.log"
}

score() {  # name, extra eval flags...
    local name=$1; shift
    local dir=runs/approach1_p2/$name
    local report=${name}_best_sym
    for a in "$@"; do [ "$a" = 2048 ] && report=${name}_ctx2048_best_sym; done
    if [ -f "$dir/eval.json" ] && [ ! -f "$OUT/$report.md" ]; then
        "$PY" -u scripts/eval_gift.py --model "$dir/best.pt" --out-dir "$OUT" --name "$report" "$@" 2>&1 \
            | tee "$dir/gift_eval_$report.log"
    fi
}

for group in $GROUPS_TO_RUN; do
    case $group in
    seeds)
        for s in 0 1 2; do
            run base_s$s v1 configs/train_v1.yaml --seed "$s"
            score base_s$s
        done ;;
    horizon)
        run v2_h1024 v2 configs/train_v2_h1024.yaml
        score v2_h1024
        run v2 v2 configs/train_v2.yaml
        score v2
        score v2 --max-context 2048 ;;
    screens)
        run q_period v1 configs/train_v1_period.yaml
        score q_period
        run q_signflip v1 configs/train_v1.yaml --sign-flip-prob 0.5
        score q_signflip
        score_single=runs/approach1_p2/q_signflip
        if [ -f "$score_single/eval.json" ] && [ ! -f "$OUT/q_signflip_best_single.md" ]; then
            "$PY" -u scripts/eval_gift.py --model "$score_single/best.pt" --out-dir "$OUT" \
                --name q_signflip_best_single --no-symmetric 2>&1 | tee "$score_single/gift_eval_single.log"
        fi
        run q_asinh v1_asinh configs/train_v1.yaml
        score q_asinh ;;
    *) echo "unknown group: $group (seeds | horizon | screens)" >&2; exit 2 ;;
    esac
done
