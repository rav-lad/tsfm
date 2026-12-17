#!/usr/bin/env bash
# Cycle 12 (reports/research/12_substitutions/PLAN.md): mix substitutions D and E against the
# reference B (cycle 11), controls T (cycle 10) and B reused without retraining.
# Pilot D0 + E0 (dev) -> gate; only the selected variant V runs seed 1 (dev) -> confirm; only if
# that passes: test of V0 and V1 -> retention. Same driver, init, budget and evaluation as T / B.
# Resumable (each step skips existing outputs).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export RUNS=runs/c12 OUT=reports/research/12_substitutions/gift
CTX=4096
S=scripts/run_cycle10.sh
G=$RUNS/gate.log
mkdir -p "$RUNS" "$OUT"
init() { echo "runs/r09/r09_ctx2_s$1_long/last.pt"; }
cfg() { echo "configs/train_c12_$1.yaml"; }

for v in D E; do
    bash $S cont c12_${v}_s0 "$(cfg $v)" 0 "$(init 0)"
    bash $S eval $RUNS/c12_${v}_s0/last.pt c12_${v}_s0 dev $CTX
done
V=$($PY scripts/gate_cycle12.py pilot 2>> "$G")
echo "$V" > $RUNS/selected
if [ "$V" != none ]; then
    bash $S cont c12_${V}_s1 "$(cfg $V)" 1 "$(init 1)"
    bash $S eval $RUNS/c12_${V}_s1/last.pt c12_${V}_s1 dev $CTX
    c=$($PY scripts/gate_cycle12.py confirm $V 2>> "$G")
    if [ "$c" = pass ]; then
        # budget guard (PLAN.md §6): the two test evaluations (~9 min) and the pull (~5 min) must end
        # before the VM deadline (runs/DEADLINE, epoch s, written at launch from the 4 L40S-h cap)
        left=$(( ${DEADLINE:-$(cat runs/DEADLINE 2>/dev/null || echo 9999999999)} - $(date +%s) ))
        if [ "$left" -ge $(( 15 * 60 )) ]; then
            for s in 0 1; do bash $S eval $RUNS/c12_${V}_s$s/last.pt c12_${V}_s$s test $CTX; done
            $PY scripts/gate_cycle12.py retain $V 2>> "$G" >/dev/null
        else
            echo "retain: $V confirmed on dev; test NOT run ($(( left / 60 )) min left before the budget deadline, 15 needed) -> pending" >> "$G"
            touch $RUNS/TEST_PENDING
        fi
    fi
fi
cat "$G"
touch $RUNS/DONE
