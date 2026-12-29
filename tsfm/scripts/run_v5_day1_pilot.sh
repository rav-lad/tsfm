#!/usr/bin/env bash
# TSFM v5 Day-1 Fast Validation Pilot (~10.1M params: Causal DHF + Context GroupAttention).
# Proves DHF + native real/synthetic multivariate learning cleanly on dev_clean in ~60-75 min
# BEFORE committing to Day-2's full 6-hour training!
#
# Stage 1 pilot: 1.2M episodes 100% synthetic (L <= 2048, DHF multi-origin + MV from scratch)
# Stage 2 pilot: 0.8M episodes 55% real (family-balanced + native [D, T] MV!) + 45% synth (L <= 8192)
#
# Run from tsfm/:
#   WORKERS=12 SEED=0 bash scripts/run_v5_day1_pilot.sh
#
# Evaluates ONLY on dev_clean (never touches GIFT-Eval test). Safe to re-run (--resume).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH_S1=${BATCH_S1:-64}
BATCH_S2=${BATCH_S2:-28}
EP_S1=${EP_S1:-1200000}
EP_S2=${EP_S2:-800000}
REAL_MIX=${REAL_MIX:-0.55}
REAL_MV=${REAL_MV:-0.40}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.30}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-12.0}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_v5_mv_packed}
BASE="runs/v5_pilot_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_v5_mv \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 300 \
        --max-shards-per-subset 3 \
        --max-series-per-subset 35000 \
        --preserve-multivariate \
        --max-group-channels 16
fi

# Print native multivariate & family share diagnostic
$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v5_stage2_hybrid.yaml'), mv_prob=$REAL_MV, subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
mv_pairs = sorted([(p, n) for p, n in zip(c._mv_subset_p.tolist(), c.subset_names) if p > 0], reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'V5 MV corpus: {len(pairs)} families, {man[\"n_series\"]:,} items ({man.get(\"n_mv_items\", 0):,} native MV) | cmip6+era5={clim:.1%}')
print(f'Native MV families ({len(mv_pairs)}):', [(n, round(p, 3)) for p, n in mv_pairs[:12]])
"

# Stage 1: Synthetic DHF + Context GroupAttention pretrain pilot
if [ ! -f "$BASE/stage1/eval.json" ]; then
    mkdir -p "$BASE/stage1"
    $PY -u scripts/train.py \
        --model tsfm_v5 --data-config configs/v5_stage1_synth.yaml --run-dir "$BASE/stage1" \
        --total-episodes "$EP_S1" --batch-size "$BATCH_S1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --lr 1.0e-3 --warmup-steps 600 --linear-loss-weight 0.15 --ema-decay 0.999 \
        --dhf-loss-weight 0.50 --dhf-aux-weight 0.25 --eval-every 2500 \
        2>&1 | tee -a "$BASE/stage1/train.log"
fi

# Stage 2: Hybrid long-context + native real MV pilot
if [ ! -f "$BASE/stage2/eval.json" ]; then
    mkdir -p "$BASE/stage2"
    $PY -u scripts/train.py \
        --model tsfm_v5 --data-config configs/v5_stage2_hybrid.yaml --run-dir "$BASE/stage2" \
        --total-episodes "$EP_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$BASE/stage1/ema.pt" \
        --lr 3.0e-4 --warmup-steps 400 --linear-loss-weight 0.15 --ema-decay 0.999 \
        --dhf-loss-weight 0.50 --dhf-aux-weight 0.25 --eval-every 2500 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX" \
        --real-mv-prob "$REAL_MV" --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/stage2/train.log"
fi

# Inspect learned Context GroupAttention gates
$PY -c "
import torch
for tag in ('stage1/ema.pt', 'stage2/ema.pt'):
    ckpt = torch.load('$BASE/' + tag, map_location='cpu')
    print(f'=== V5 Context GroupAttention gates ({tag}, step={ckpt.get(\"step\")}) ===')
    for k, v in ckpt['model'].items():
        if k.endswith('.group_attn.gate'):
            g = torch.tanh(v.float()).abs()
            print(f'  {k}: mean={g.mean():.4f} max={g.max():.4f} median={g.median():.4f}')
"

$PY -u scripts/probe_rw.py --model "$BASE/stage2/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage2/last.pt" --device cuda --no-full-horizon

eval_dev() {
    local ckpt=$1 name=$2 ctx=$3 bs=$4 mv_flag=$5
    if [ -f "reports/gift_eval/${name}_devclean.csv" ]; then
        echo "skipping existing reports/gift_eval/${name}_devclean.csv"
        return 0
    fi
    $PY -u scripts/eval_gift.py --model "$ckpt" --split dev_clean --name "$name" \
        --max-context "$ctx" --batch-size "$bs" --clip-nonnegative "$mv_flag"
}

# Evaluate both MV-grouped and univariate on dev_clean to measure exact GroupAttention lift!
eval_dev "$BASE/stage2/ema.pt"  "v5_pilot_s${SEED}_ema_mv_ctx8192_clip0"  8192 64 "--multivariate-group"
eval_dev "$BASE/stage2/ema.pt"  "v5_pilot_s${SEED}_ema_uni_ctx8192_clip0" 8192 64 "--no-multivariate-group"
eval_dev "$BASE/stage2/last.pt" "v5_pilot_s${SEED}_last_mv_ctx8192_clip0" 8192 64 "--multivariate-group"
