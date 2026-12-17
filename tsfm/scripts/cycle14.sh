#!/usr/bin/env bash
# Cycle 14 (reports/research/14_inference_context/PLAN.md): inference-context rules on the existing B
# checkpoints (runs/c11/c11_B_s{0,1}/last.pt), no training. Each GPU pass is scripts/eval_gift.py at one
# max context (--full-horizon, symmetric averaging, batch 256) with its forecasts saved; the rules are
# scored on CPU from the saved forecasts (scripts/c14_combine.py); gates in scripts/gate_c14.py.
# Pilot (B0 dev, 1024 / 4096 / 8192) -> confirmation (B1 dev, contexts of the selected rule) -> test (both
# seeds). A step starts only if its estimate (+ 2 min) fits before runs/DEADLINE - 2 min (watcher cut);
# otherwise it is written to runs/c14/PENDING.txt with its estimate. Resumable (a pass is skipped when
# its csv exists).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
RUNS=runs/c14; PRED=runs/c14preds; OUT=reports/research/14_inference_context/gift
G=$RUNS/gate.log
mkdir -p "$RUNS" "$PRED" "$OUT"
left() { echo $(( ${DEADLINE:-$(cat runs/DEADLINE 2>/dev/null || echo 9999999999)} - $(date +%s) )); }
# minutes per pass on one L40S (PLAN.md: measured 4096 / 8192 timings of this architecture, 1024 bounded
# by 4096), and per CPU combination
est() { case "$1_$2" in dev_1024) echo 120;; dev_4096) echo 132;; dev_8192) echo 162;;
        test_1024) echo 210;; test_4096) echo 276;; test_8192) echo 390;; esac; }
COMB_DEV=60; COMB_TEST=120
csvf() { f=$OUT/c14_B$1_c$3; [ "$2" = dev ] && f=${f}_dev; echo "$f"; }
ev() {  # seed split ctx
    local f; f=$(csvf "$1" "$2" "$3")
    [ -f "$f.csv" ] && return 0
    echo "pass B$1 $2 c$3 start $(date -u +%T)" >> "$G"
    $PY -u scripts/eval_gift.py --model "runs/c11/c11_B_s$1/last.pt" --name "c14_B$1_c$3" --split "$2" \
        --out-dir "$OUT" --max-context "$3" --full-horizon --batch-size 256 --save-preds "$PRED/B$1_$2_c$3" \
        > "$f.log" 2>&1
    echo "pass B$1 $2 c$3 end $(date -u +%T): $(grep 'configs in' "$f.log")" >> "$G"
}
need() {  # split rule seeds... -> seconds still needed (passes without csv + combinations)
    local split=$1 rule=$2; shift 2; local t=0 s n
    for s in "$@"; do
        for n in $(echo "${rule#?}" | tr _ ' '); do [ -f "$(csvf "$s" "$split" "$n").csv" ] || t=$(( t + $(est "$split" "$n") )); done
        t=$(( t + $([ "$split" = dev ] && echo $COMB_DEV || echo $COMB_TEST) ))
    done
    echo $t
}
fits() { [ "$(left)" -ge $(( $1 + 4 * 60 )) ]; }  # + 2 min margin + 2 min watcher cut before DEADLINE

for n in 1024 4096 8192; do ev 0 dev $n; done
$PY scripts/c14_combine.py --seed 0 --split dev --rules c1024 c8192 a1024_4096 a1024_4096_8192 c4096 >> "$G" 2>&1
rule=$($PY scripts/gate_c14.py pilot 2>> "$G")
if [ "$rule" != stop ]; then
    t=$(need dev "$rule" 1)
    if ! fits "$t"; then
        echo "confirmation not run: needs ~$(( t / 60 )) min (+4), $(( $(left) / 60 )) min left -> pending" >> "$G"
        echo "confirm $rule on B1 dev: ~$(( t / 60 )) min of L40S (+ setup / pull)" > $RUNS/PENDING.txt
    else
        for n in $(echo "${rule#?}" | tr _ ' '); do ev 1 dev "$n"; done
        $PY scripts/c14_combine.py --seed 1 --split dev --rules "$rule" >> "$G" 2>&1
        c=$($PY scripts/gate_c14.py confirm 2>> "$G")
        if [ "$c" = test ]; then
            t=$(need test "$rule" 0 1)
            if ! fits "$t"; then
                echo "test not run: needs ~$(( t / 60 )) min (+4), $(( $(left) / 60 )) min left -> pending" >> "$G"
                echo "test $rule on B0 and B1: ~$(( t / 60 )) min of L40S (+ setup / pull)" > $RUNS/PENDING.txt
            else
                for s in 0 1; do
                    for n in $(echo "${rule#?}" | tr _ ' '); do ev $s test "$n"; done
                    $PY scripts/c14_combine.py --seed $s --split test --rules "$rule" >> "$G" 2>&1
                done
                $PY scripts/gate_c14.py retain 2>> "$G" >/dev/null
            fi
        fi
    fi
fi
mkdir -p $RUNS/results && cp $OUT/c14_* $RUNS/results/
cat "$G"
touch $RUNS/DONE
