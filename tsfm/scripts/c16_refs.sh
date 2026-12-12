#!/usr/bin/env bash
# Cycle 16: clean-dev references B0, B1, T0, T1 on local CPU (PLAN.md section 2), one after the other.
# Forecasts -> runs/c16/preds/<run>/, scores -> reports/research/16_diagnostic/gift/c16_<run>_devclean.csv.
# Before each run, waits until WSL has >= 6 GB available (a foreign workload shares this WSL VM).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/tsfm-venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=${THREADS:-6} MKL_NUM_THREADS=${THREADS:-6}
declare -A CKPT=([B0]=runs/c11/c11_B_s0/last.pt [B1]=runs/c11/c11_B_s1/last.pt
                 [T0]=runs/c10/c10_T_s0/last.pt [T1]=runs/c10/c10_T_s1/last.pt)
OUT=reports/research/16_diagnostic/gift
mkdir -p "$OUT" runs/c16/preds
for r in ${RUNS:-B0 B1 T0 T1}; do
  if [[ -f $OUT/c16_${r}_devclean.csv ]]; then echo "$(date -u +%FT%TZ) $r already done"; continue; fi
  while (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) < 6 )); do
    echo "$(date -u +%FT%TZ) waiting for memory"; sleep 60
  done
  echo "$(date -u +%FT%TZ) start $r"
  nice -n 10 "$PY" scripts/eval_gift.py --model "${CKPT[$r]}" --split dev_clean --max-context 4096 \
    --full-horizon --device cpu --batch-size 256 --name "c16_$r" --out-dir "$OUT" \
    --save-preds "runs/c16/preds/$r" > "$OUT/c16_${r}_devclean.log" 2>&1
  echo "$(date -u +%FT%TZ) end $r: $(grep -m1 'configs in' "$OUT/c16_${r}_devclean.log")"
done
