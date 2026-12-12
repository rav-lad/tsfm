#!/usr/bin/env bash
# Cycle 16, step 4 on one Nebius L40S (the user's PC is off: the VM works alone, then powers off).
# Idempotent: a preemption restart resumes at the first missing output.
#   1. B0 (then B1) on dev_clean, GPU, --save-preds -> runs/c16/preds/<run>/ ; the GPU CSV goes to gift_gpu/
#      and is compared with the CPU reference CSV (gift/, uploaded; the gate thresholds come from it).
#   2. probe B0 (clip/round/support + seasonal), pilot gate: rel. MASE(seasonal) <= rel. MASE(B0 CPU) - 0.003.
#   3. Only if the pilot passes: same for B1 (confirmation, rule unchanged).
set -uo pipefail
cd ~/tsfm
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src
D=reports/research/16_diagnostic
mkdir -p $D/gift_gpu $D/probe runs/c16/preds
declare -A CKPT=([B0]=runs/c11/c11_B_s0/last.pt [B1]=runs/c11/c11_B_s1/last.pt)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $D/probe/vm_queue.log; }

ref() {  # run -> GPU forecasts + check against the CPU reference
  r=$1
  if [ ! -f $D/gift_gpu/c16_${r}_devclean.csv ]; then
    log "eval $r start"
    rm -rf runs/c16/preds/$r
    $PY scripts/eval_gift.py --model ${CKPT[$r]} --split dev_clean --max-context 4096 --full-horizon \
      --device cuda --batch-size 256 --name c16_$r --out-dir $D/gift_gpu --save-preds runs/c16/preds/$r \
      > $D/gift_gpu/c16_${r}_devclean.log 2>&1 || { log "eval $r FAILED"; return 1; }
    log "eval $r end: $(grep -m1 'configs in' $D/gift_gpu/c16_${r}_devclean.log)"
  fi
  $PY - "$r" <<'EOF' | tee -a $D/probe/vm_queue.log
import csv, sys
r = sys.argv[1]
cpu = {x["dataset"]: float(x["MASE"]) for x in csv.DictReader(open(f"reports/research/16_diagnostic/gift/c16_{r}_devclean.csv"))}
gpu = {x["dataset"]: float(x["MASE"]) for x in csv.DictReader(open(f"reports/research/16_diagnostic/gift_gpu/c16_{r}_devclean.csv"))}
assert cpu.keys() == gpu.keys(), "config sets differ"
print(f"{r}: GPU vs CPU reference, max relative MASE difference {max(abs(gpu[k] - cpu[k]) / cpu[k] for k in cpu):.2e}")
EOF
}

probe() {
  r=$1
  if [ ! -f $D/probe/probe_$r.json ]; then
    log "probe $r start"
    $PY scripts/c16_probe.py --run $r --device cuda > $D/probe/probe_$r.log 2>&1 || { log "probe $r FAILED"; tail -5 $D/probe/probe_$r.log; return 1; }
    log "probe $r end"
  fi
}

gate() {  # prints PASS or FAIL; threshold from the CPU reference CSV (PLAN.md section 5)
  $PY - "$1" <<'EOF'
import csv, json, math, sys
r = sys.argv[1]
rows = list(csv.DictReader(open(f"reports/research/16_diagnostic/gift/c16_{r}_devclean.csv")))
ref = math.exp(sum(math.log(float(x["MASE"]) / float(x["snaive_MASE"])) for x in rows) / len(rows))
s = json.load(open(f"reports/research/16_diagnostic/probe/probe_{r}.json"))["seasonal"]["rel_MASE"]
ok = s <= ref - 0.003
print(f"{r}: seasonal {s:.6f} vs reference {ref:.6f} - 0.003 = {ref - 0.003:.6f} -> {'PASS' if ok else 'FAIL'}",
      file=sys.stderr)
print("PASS" if ok else "FAIL")
EOF
}

ref B0 && probe B0 || { log "stopped after an error"; exit 1; }
G=$(gate B0 2>>$D/probe/vm_queue.log); log "pilot gate B0: $G"
if [ "$G" = PASS ]; then
  ref B1 && probe B1 || { log "stopped after an error"; exit 1; }
  G1=$(gate B1 2>>$D/probe/vm_queue.log); log "confirmation gate B1: $G1"
else
  log "pilot failed: B1 not run (PLAN.md section 5)"
fi
log "c16 queue done"
