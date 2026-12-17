#!/usr/bin/env bash
# Cycle 17 on one Nebius L40S (idempotent: a preemption restart resumes at the first missing output).
#   1. B0, B1 dev_clean forecasts on GPU (--save-preds), compared with the CPU reference CSVs.
#   2. C16 rebuild + per-window export (c17_dev.py) for B0 and B1.
#   3. Margin check (offline bound, both seeds). Stop if bound > C16 - 0.003 on either seed.
#   4. Pilot B0: synthetic data + fit (c17_synth.py), dev scoring (c17_eval.py --mode c17). Gate.
#   5. Only if the pilot passes: same for B1. GIFT test is never run.
set -uo pipefail
cd ~/tsfm
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src
D=reports/research/17_seasonal_weight
G=reports/research/16_diagnostic/gift_gpu
mkdir -p $D $G runs/c16/preds runs/c17
declare -A CKPT=([B0]=runs/c11/c11_B_s0/last.pt [B1]=runs/c11/c11_B_s1/last.pt)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $D/vm_queue.log; }

ref() {
  r=$1
  if [ ! -f runs/c16/preds/$r/DONE ]; then
    log "eval $r start"
    rm -rf runs/c16/preds/$r
    $PY scripts/eval_gift.py --model ${CKPT[$r]} --split dev_clean --max-context 4096 --full-horizon \
      --device cuda --batch-size 256 --name c17_$r --out-dir $D/gift_gpu --save-preds runs/c16/preds/$r \
      > $D/eval_$r.log 2>&1 || { log "eval $r FAILED"; return 1; }
    touch runs/c16/preds/$r/DONE
    log "eval $r end: $(grep -m1 'configs in' $D/eval_$r.log)"
  fi
}
dev() {
  r=$1
  if [ ! -f runs/c17/dev/$r/DONE ]; then
    log "dev $r start"
    $PY scripts/c17_dev.py --run $r --device cuda > $D/dev_$r.log 2>&1 || { log "dev $r FAILED"; tail -5 $D/dev_$r.log; return 1; }
    touch runs/c17/dev/$r/DONE; log "dev $r end: $(tail -1 $D/dev_$r.log)"
  fi
}
ev() {  # run mode
  if [ ! -f $D/$2_$1.json ]; then
    log "$2 $1 start"
    $PY scripts/c17_eval.py --run $1 --mode $2 > $D/$2_$1.log 2>&1 || { log "$2 $1 FAILED"; tail -5 $D/$2_$1.log; return 1; }
    log "$2 $1 end"
  fi
}
synth() {
  r=$1
  if [ ! -f runs/c17/weights_$r.npz ]; then
    log "synth $r start"
    $PY scripts/c17_synth.py --run $r --device cuda --workers 40 > $D/synth_$r.log 2>&1 || { log "synth $r FAILED"; tail -5 $D/synth_$r.log; return 1; }
    cp runs/c17/synth_$r.json $D/; log "synth $r end"
  fi
}
field() { $PY -c "import json,sys; print(json.load(open('$1'))$2)"; }

mkdir -p $D/gift_gpu
smoke() {  # small end-to-end check of the new scripts before the full queue; trial weights are deleted
  [ -f runs/c17/SMOKE_OK ] && return 0
  log "smoke start"
  ref B0 || return 1
  mkdir -p runs/c17/dev/B0
  $PY scripts/c17_dev.py --run B0 --device cuda --datasets m4_quarterly > $D/smoke_dev.log 2>&1 \
    && $PY scripts/c17_eval.py --run B0 --mode bound --datasets m4_quarterly > $D/smoke_bound.log 2>&1 \
    && $PY scripts/c17_synth.py --run B0 --device cuda --workers 40 --episodes 512 > $D/smoke_synth.log 2>&1 \
    && $PY scripts/c17_eval.py --run B0 --mode c17 --datasets m4_quarterly > $D/smoke_c17.log 2>&1
  rc=$?
  rm -f runs/c17/weights_B0.npz runs/c17/synth_B0.json $D/c17_B0_part.* $D/bound_B0_part.*
  [ $rc -eq 0 ] || { log "smoke FAILED"; tail -15 $D/smoke_*.log | tee -a $D/vm_queue.log; return 1; }
  touch runs/c17/SMOKE_OK; log "smoke ok: $(grep -m1 'C16' $D/smoke_dev.log)"
}
smoke || { log "stopped after the smoke test"; exit 1; }
for r in B0 B1; do ref $r && dev $r && ev $r bound || { log "stopped after an error"; exit 1; }; done
for r in B0 B1; do
  log "margin $r: C16 $(field $D/bound_$r.json "['rel_MASE_C16']") bound $(field $D/bound_$r.json "['rel_MASE_bound']") threshold $(field $D/bound_$r.json "['threshold']") ok $(field $D/bound_$r.json "['margin_ok']")"
done
if [ "$(field $D/bound_B0.json "['margin_ok']")" != True ] || [ "$(field $D/bound_B1.json "['margin_ok']")" != True ]; then
  log "margin insufficient: no training"; log "c17 queue done"; exit 0
fi
synth B0 && ev B0 c17 || { log "stopped after an error"; exit 1; }
P=$(field $D/c17_B0.json "['pass']"); log "pilot B0: $P $(field $D/c17_B0.json "['gate']")"
if [ "$P" = True ]; then
  synth B1 && ev B1 c17 || { log "stopped after an error"; exit 1; }
  log "confirmation B1: $(field $D/c17_B1.json "['pass']") $(field $D/c17_B1.json "['gate']")"
else
  log "pilot failed: B1 not trained"
fi
log "c17 queue done"
