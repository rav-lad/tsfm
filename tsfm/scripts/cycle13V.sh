#!/usr/bin/env bash
# Cycle 13, arm V (reports/research/13_calendar_diagnostic/PLAN_V.md): arm M with the drift kept only where
# the history holds >= 2 anchors. Control B (cycle 11) reused, not retrained (compat_V_ref.json, check_compat_c13V.py).
# V0 (train + dev) -> pilot gate; V1 (train + dev) only if the pilot passes, SEED1=1 and >= 16 min remain
# before runs/DEADLINE -> confirm; test of V0 / V1 only if the replacement rule passes, TEST=1 and >= 13 min
# remain. Same driver, init, budget and evaluation as T / B / N. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export GATE13_ARM=V RUNS=runs/c13V OUT=reports/research/13_calendar_diagnostic/gift
CTX=4096
S=scripts/run_cycle10.sh
G=$RUNS/gate.log
CFG=configs/train_c13_V.yaml
mkdir -p "$RUNS" "$OUT"
init() { echo "runs/r09/r09_ctx2_s$1_long/last.pt"; }
left() { echo $(( ${DEADLINE:-$(cat runs/DEADLINE 2>/dev/null || echo 9999999999)} - $(date +%s) )); }

bash $S cont c13_V_s0 $CFG 0 "$(init 0)"
bash $S eval $RUNS/c13_V_s0/last.pt c13_V_s0 dev $CTX
p=$($PY scripts/gate_cycle13M.py pilot 2>> "$G")
if [ "$p" != seed1 ]; then
    :
elif [ "${SEED1:-0}" != 1 ]; then
    echo "seed 1 not run: SEED1 != 1 (not authorized) -> confirmation pending" >> "$G"
elif [ "$(left)" -lt $(( 16 * 60 )) ]; then
    echo "seed 1 not run: $(( $(left) / 60 )) min left before the budget deadline, 16 needed -> confirmation pending" >> "$G"
else
    bash $S cont c13_V_s1 $CFG 1 "$(init 1)"
    bash $S eval $RUNS/c13_V_s1/last.pt c13_V_s1 dev $CTX
    c=$($PY scripts/gate_cycle13M.py confirm 2>> "$G")
    if [ "$c" = replace ]; then
        if [ "${TEST:-0}" = 1 ] && [ "$(left)" -ge $(( 13 * 60 )) ]; then
            for s in 0 1; do bash $S eval $RUNS/c13_V_s$s/last.pt c13_V_s$s test $CTX; done
            $PY scripts/gate_cycle13M.py retain 2>> "$G" >/dev/null
        else
            echo "retain: replacement rule passed on dev; test NOT run (TEST=${TEST:-0}, $(( $(left) / 60 )) min left) -> pending" >> "$G"
            touch $RUNS/TEST_PENDING
        fi
    fi
fi
cat "$G"
touch $RUNS/DONE
