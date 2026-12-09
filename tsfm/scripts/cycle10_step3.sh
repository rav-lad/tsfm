#!/usr/bin/env bash
# Cycle 10 step 3 after the pilot trainings (T0, C0 queued before; A chosen by the step-2 rule:
# c* = 4096 > 2048). Pilot: A0, dev of T0 / C0 / A0 at c*, gate, then seed 1 of the confirmed arm and
# its control T1, and test at c* for T0, T1 and the confirmed arm (PLAN.md). Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
CTX=4096
R=bash; S=scripts/run_cycle10.sh
init() { echo "runs/r09/r09_ctx2_s$1_long/last.pt"; }
arm_args() {  # arm -> data config + extra flags
    case $1 in
        T) echo "configs/train_r09_ctx2_long.yaml" ;;
        C) echo "configs/train_r09_ctx2_long.yaml --loss-space affine" ;;
        A) echo "configs/train_c10_longctx.yaml" ;;
    esac
}
$R $S cont c10_A_s0 $(arm_args A | cut -d' ' -f1) 0 "$(init 0)"
for a in T C A; do $R $S eval runs/c10/c10_${a}_s0/last.pt c10_${a}_s0 dev $CTX; done
arm=$($PY scripts/gate_cycle10.py C A 2> runs/c10/gate.log)
cat runs/c10/gate.log; echo "gate -> $arm" | tee -a runs/c10/gate.log
$R $S eval runs/c10/c10_T_s0/last.pt c10_T_s0 test $CTX
if [ "$arm" != none ]; then  # no promising variant: no seed-1 run (PLAN.md)
    $R $S cont c10_T_s1 configs/train_r09_ctx2_long.yaml 1 "$(init 1)"
    $R $S eval runs/c10/c10_T_s1/last.pt c10_T_s1 dev $CTX
    $R $S eval runs/c10/c10_T_s1/last.pt c10_T_s1 test $CTX
    read -r data extra <<< "$(arm_args "$arm")"
    $R $S cont c10_${arm}_s1 $data 1 "$(init 1)" $extra
    $R $S eval runs/c10/c10_${arm}_s1/last.pt c10_${arm}_s1 dev $CTX
    for s in 0 1; do $R $S eval runs/c10/c10_${arm}_s${s}/last.pt c10_${arm}_s${s} test $CTX; done
fi
touch runs/c10/STEP3_DONE
