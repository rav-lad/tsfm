#!/usr/bin/env bash
# Cycle 19 on the existing Nebius L40S (idempotent; resumes after a preemption). Plan: reports/research/19_median_readout/PLAN.md
#   seed 0: theta_B0 (trained on synthetic data before the move to the VM, uploaded), smoke on m4_hourly,
#   full clean-dev evaluation of B, A, M, B+C16, A+C16, M+C16, aggregation and decision.
#   seed 1 only if seed 0 passes: B1 dev forecasts, synthetic training of theta_B1, dev evaluation, decision.
#   GIFT test is never run.
set -uo pipefail
cd ~/tsfm
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src C19_DEVICE=cuda
D=reports/research/19_median_readout
mkdir -p $D runs/c19
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $D/vm_queue.log; }
field() { $PY -c "import json; print(json.load(open('$1'))$2)"; }
preds() {
  r=$1; c=$([ $r = B0 ] && echo runs/c11/c11_B_s0/last.pt || echo runs/c11/c11_B_s1/last.pt)
  if [ ! -f runs/c16/preds/$r/DONE ]; then
    log "eval_gift $r start"; rm -rf runs/c16/preds/$r
    $PY scripts/eval_gift.py --model $c --split dev_clean --max-context 4096 --full-horizon --device cuda \
      --batch-size 256 --name c19_$r --out-dir $D/gift_gpu --save-preds runs/c16/preds/$r > $D/eval_gift_$r.log 2>&1 \
      && touch runs/c16/preds/$r/DONE || { log "eval_gift $r FAILED"; return 1; }
    log "eval_gift $r end: $(grep -m1 'configs in' $D/eval_gift_$r.log)"
  fi
}
dev() {
  r=$1
  if [ ! -f $D/dev_$r.json ]; then
    log "dev $r start"
    $PY scripts/c19_dev.py --run $r --threads 8 >> $D/dev_$r.log 2>&1 || { log "dev $r FAILED"; tail -5 $D/dev_$r.log | tee -a $D/vm_queue.log; return 1; }
    $PY scripts/c19_report.py --run $r > $D/report_$r.log 2>&1 || { log "report $r FAILED"; tail -5 $D/report_$r.log | tee -a $D/vm_queue.log; return 1; }
    log "dev $r end"
  fi
  log "$r: $(field $D/dev_$r.json "['decision']")"
}
mkdir -p $D/gift_gpu
preds B0 || { log "stopped after an error"; exit 1; }
if [ ! -f runs/c19/SMOKE_OK ]; then
  log "smoke start"
  $PY scripts/c19_dev.py --run B0 --threads 8 --datasets m4_hourly > $D/smoke_dev.log 2>&1 \
    || { log "smoke FAILED"; tail -15 $D/smoke_dev.log | tee -a $D/vm_queue.log; exit 1; }
  touch runs/c19/SMOKE_OK; log "smoke ok: $(grep -m1 m4_hourly $D/smoke_dev.log)"
fi
dev B0 || { log "stopped after an error"; exit 1; }
if [ "$(field $D/dev_B0.json "['decision']['candidate_pass']")" = True ]; then
  preds B1 || { log "stopped after an error"; exit 1; }
  if [ ! -f runs/c19/theta_B1.npz ]; then
    log "train B1 start"
    $PY scripts/c19_train.py --run B1 --workers 40 > $D/train_B1.log 2>&1 || { log "train B1 FAILED"; tail -5 $D/train_B1.log | tee -a $D/vm_queue.log; exit 1; }
    log "train B1 end"
  fi
  dev B1 || { log "stopped after an error"; exit 1; }
else
  log "seed 0 fails a criterion: C16 kept, seed 1 not run"
fi
log "c19 queue done"
