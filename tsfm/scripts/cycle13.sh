#!/usr/bin/env bash
# Cycle 13 (reports/research/13_calendar_diagnostic/PLAN.md): ablation N = B without the 10S frequency
# of the calendar generator. Controls B (cycle 11) and T (cycle 10) reused, not retrained.
# N0 (train + dev) -> pilot gate; N1 (train + dev) only if SEED1=1 (budget authorization) -> confirm
# (classification + replacement rule); test of N0 / N1 only if the replacement rule passes and >= 15 min
# remain before runs/DEADLINE. Same driver, init, budget and evaluation as T / B / D / E. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export RUNS=runs/c13 OUT=reports/research/13_calendar_diagnostic/gift
CTX=4096
S=scripts/run_cycle10.sh
G=$RUNS/gate.log
CFG=configs/train_c13_N.yaml
mkdir -p "$RUNS" "$OUT"
init() { echo "runs/r09/r09_ctx2_s$1_long/last.pt"; }
left() { echo $(( ${DEADLINE:-$(cat runs/DEADLINE 2>/dev/null || echo 9999999999)} - $(date +%s) )); }

bash $S cont c13_N_s0 $CFG 0 "$(init 0)"
bash $S eval $RUNS/c13_N_s0/last.pt c13_N_s0 dev $CTX
p=$($PY scripts/gate_cycle13.py pilot 2>> "$G")
if [ "$p" = seed1 ] && [ "${SEED1:-0}" = 1 ] && [ "$(left)" -lt $(( 14 * 60 )) ]; then
    # budget guard: N1 train + dev (11.2 min) + pull (2.1 min) must end before runs/DEADLINE
    echo "seed 1 not run: $(( $(left) / 60 )) min left before the budget deadline, 14 needed -> classification pending" >> "$G"
elif [ "$p" = seed1 ] && [ "${SEED1:-0}" = 1 ]; then
    bash $S cont c13_N_s1 $CFG 1 "$(init 1)"
    bash $S eval $RUNS/c13_N_s1/last.pt c13_N_s1 dev $CTX
    c=$($PY scripts/gate_cycle13.py confirm 2>> "$G")
    if [ "$c" = replace ]; then
        if [ "$(left)" -ge $(( 15 * 60 )) ]; then
            for s in 0 1; do bash $S eval $RUNS/c13_N_s$s/last.pt c13_N_s$s test $CTX; done
            $PY scripts/gate_cycle13.py retain 2>> "$G" >/dev/null
        else
            echo "retain: replacement rule passed on dev; test NOT run ($(( $(left) / 60 )) min left, 15 needed) -> pending" >> "$G"
            touch $RUNS/TEST_PENDING
        fi
    fi
elif [ "$p" = seed1 ]; then
    echo "seed 1 not run: SEED1 != 1 (not authorized within the budget) -> classification pending" >> "$G"
fi
cat "$G"
touch $RUNS/DONE
