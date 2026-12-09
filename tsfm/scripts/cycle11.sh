#!/usr/bin/env bash
# Cycle 11 (reports/research/11_calendar25/PLAN.md): arm B (calendar_seasonal 25 %) against the
# cycle-10 controls T0 / T1. Pilot B0 -> dev -> gate; only if it passes: B1 -> dev -> confirm; only
# if that passes: test of B0 and B1 -> retention. Resumable (each step skips existing outputs).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export RUNS=runs/c11 OUT=reports/research/11_calendar25/gift
CTX=4096
DATA=configs/train_c10_cal25.yaml
S=scripts/run_cycle10.sh
G=$RUNS/gate.log
mkdir -p "$RUNS" "$OUT"
init() { echo "runs/r09/r09_ctx2_s$1_long/last.pt"; }

bash $S cont c11_B_s0 $DATA 0 "$(init 0)"
bash $S eval $RUNS/c11_B_s0/last.pt c11_B_s0 dev $CTX
v=$($PY scripts/gate_cycle11.py pilot 2>> "$G")
if [ "$v" = pass ]; then
    bash $S cont c11_B_s1 $DATA 1 "$(init 1)"
    bash $S eval $RUNS/c11_B_s1/last.pt c11_B_s1 dev $CTX
    v=$($PY scripts/gate_cycle11.py confirm 2>> "$G")
    if [ "$v" = pass ]; then
        for s in 0 1; do bash $S eval $RUNS/c11_B_s$s/last.pt c11_B_s$s test $CTX; done
        $PY scripts/gate_cycle11.py retain 2>> "$G" >/dev/null
    fi
fi
cat "$G"
touch $RUNS/DONE
