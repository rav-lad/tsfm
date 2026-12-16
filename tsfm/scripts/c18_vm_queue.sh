#!/usr/bin/env bash
# Cycle 18 on one Nebius L40S (idempotent; resumes after a preemption). Plan: reports/research/18_past_weight/PLAN.md
#   1. B0 dev_clean forecasts on GPU (--save-preds), 2. c18_dev.py B0 (C16 selector instrumented, inputs frozen,
#   no label read), 3. c18_eval.py B0 + gate. Only if B0 passes: the same for B1, unchanged. GIFT test never run.
set -uo pipefail
cd ~/tsfm
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src
D=reports/research/18_past_weight
mkdir -p $D/gift_gpu runs/c16/preds runs/c18
declare -A CKPT=([B0]=runs/c11/c11_B_s0/last.pt [B1]=runs/c11/c11_B_s1/last.pt)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $D/vm_queue.log; }
field() { $PY -c "import json; print(json.load(open('$1'))$2)"; }
seed() {
  r=$1
  if [ ! -f runs/c16/preds/$r/DONE ]; then
    log "eval_gift $r start"; rm -rf runs/c16/preds/$r
    $PY scripts/eval_gift.py --model ${CKPT[$r]} --split dev_clean --max-context 4096 --full-horizon \
      --device cuda --batch-size 256 --name c18_$r --out-dir $D/gift_gpu --save-preds runs/c16/preds/$r \
      > $D/eval_gift_$r.log 2>&1 || { log "eval_gift $r FAILED"; return 1; }
    touch runs/c16/preds/$r/DONE; log "eval_gift $r end: $(grep -m1 'configs in' $D/eval_gift_$r.log)"
  fi
  if [ ! -f runs/c18/dev/$r/DONE ]; then
    log "dev $r start"
    $PY scripts/c18_dev.py --run $r --device cuda > $D/dev_$r.log 2>&1 || { log "dev $r FAILED"; tail -5 $D/dev_$r.log | tee -a $D/vm_queue.log; return 1; }
    cp runs/c18/dev/$r/SUMMARY.json $D/dev_summary_$r.json; touch runs/c18/dev/$r/DONE; log "dev $r end"
  fi
  if [ ! -f $D/eval_$r.json ]; then
    log "eval $r start"
    $PY scripts/c18_eval.py --run $r > $D/eval_$r.log 2>&1 || { log "eval $r FAILED"; tail -5 $D/eval_$r.log | tee -a $D/vm_queue.log; return 1; }
    log "eval $r end"
  fi
  log "$r: C16 $(field $D/eval_$r.json "['rel_MASE_C16']") C18 $(field $D/eval_$r.json "['rel_MASE_C18']") gate $(field $D/eval_$r.json "['gate']")"
}
if [ ! -f runs/c18/SMOKE_OK ]; then
  log "smoke start"
  if [ ! -f runs/c16/preds/B0/DONE ]; then
    rm -rf runs/c16/preds/B0
    $PY scripts/eval_gift.py --model ${CKPT[B0]} --split dev_clean --max-context 4096 --full-horizon --device cuda \
      --batch-size 256 --name c18_B0 --out-dir $D/gift_gpu --save-preds runs/c16/preds/B0 > $D/eval_gift_B0.log 2>&1 \
      && touch runs/c16/preds/B0/DONE || { log "eval_gift B0 FAILED"; exit 1; }
    log "eval_gift B0 end: $(grep -m1 'configs in' $D/eval_gift_B0.log)"
  fi
  $PY scripts/c18_dev.py --run B0 --device cuda --datasets m4_hourly > $D/smoke_dev.log 2>&1 \
    && $PY scripts/c18_eval.py --run B0 --datasets m4_hourly --tag _smoke > $D/smoke_eval.log 2>&1 \
    || { log "smoke FAILED"; tail -15 $D/smoke_*.log | tee -a $D/vm_queue.log; exit 1; }
  touch runs/c18/SMOKE_OK; log "smoke ok: $(grep -m1 C18 $D/smoke_eval.log)"
fi
seed B0 || { log "stopped after an error"; exit 1; }
if [ "$(field $D/eval_B0.json "['pass']")" = True ]; then
  seed B1 || { log "stopped after an error"; exit 1; }
else
  log "pilot B0 failed: B1 not run"
fi
log "c18 queue done"
