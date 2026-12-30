#!/usr/bin/env bash
# TSFM v6 (9.99M exact params = 9,994,310) Fast Validation Pilot (~2h30 on 1x L40S spot):
#   Stage 1 pilot: 2.0M episodes 100% synthetic (L <= 8192, multi-patch p={4,8,16}, linear=0.65, short_h=0.35, MV + KNOWN_FUTURE)
#   Stage 2 pilot: 1.5M episodes 60% real (~36 GB native-MV GiftEvalPretrain) + 40% synth (L <= 32768!)
#
# Strict Go/No-Go Gate BEFORE full dual-model training:
#   - Measures exact Multi-Patch (4:2048 8:8192 16:32768) lift over single-patch p=8 on dev_clean
#   - Measures exact Bidirectional GroupAttention (mv vs uni) lift on dev_clean
#   - Measures exact Covariate (--use-covariates vs --no-use-covariates) lift on fev-bench (100 tasks + 61 unseen)
#   - NEVER touches GIFT-Eval test! 100% idempotent (--resume + skip existing evals).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-12}
SEED=${SEED:-0}
BATCH_S1=${BATCH_S1:-48}
BATCH_S2=${BATCH_S2:-16}
EP_S1=${EP_S1:-2000000}
EP_S2=${EP_S2:-1500000}
REAL_MIX=${REAL_MIX:-0.60}
REAL_MV=${REAL_MV:-0.35}
SUBSAMPLE_PROB=${SUBSAMPLE_PROB:-0.35}
LIN_WEIGHT=${LIN_WEIGHT:-0.65}
LIN_CLAMP=${LIN_CLAMP:-15.0}
SHORT_H_WEIGHT=${SHORT_H_WEIGHT:-0.35}
MAX_TOTAL_GB=${MAX_TOTAL_GB:-40.0}
PACKED_DIR=${PACKED_DIR:-data/gift_eval_pretrain_v6_35gb_mv_packed}
BASE="runs/v6_pilot_s${SEED}"

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/gift_eval_pretrain_v6_35gb_mv \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb "$MAX_TOTAL_GB" \
        --max-mb-per-subset 6000 \
        --max-shards-per-subset 16 \
        --max-series-per-subset 200000 \
        --climate-max-mb 1500 \
        --preserve-multivariate \
        --max-group-channels 16 \
        --delete-arrow-after-pack
fi

# Print native multivariate & family share diagnostic
$PY -c "
import json
from pathlib import Path
from tsfm.data import load_config
from tsfm.data.real_corpus import RealPackedCorpus
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
c = RealPackedCorpus('$PACKED_DIR', load_config('configs/v6_stage2_hybrid_32k.yaml'), mv_prob=$REAL_MV, subsample_prob=$SUBSAMPLE_PROB)
pairs = sorted(zip(c._subset_p.tolist(), c.subset_names), reverse=True)
mv_pairs = sorted([(p, n) for p, n in zip(c._mv_subset_p.tolist(), c.subset_names) if p > 0], reverse=True)
clim = sum(p for p, n in pairs if n in ('cmip6', 'era5'))
print(f'V6 MV corpus: {len(pairs)} families, {man[\"n_series\"]:,} items ({man.get(\"n_mv_items\", 0):,} native MV), {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB | cmip6+era5={clim:.1%}')
print(f'Native MV families ({len(mv_pairs)}):', [(n, round(p, 3)) for p, n in mv_pairs[:12]])
"

# Stage 1 pilot: 100% synthetic Multi-Patch + Bidirectional GroupAttn + KNOWN_FUTURE
if [ ! -f "$BASE/stage1/eval.json" ]; then
    mkdir -p "$BASE/stage1"
    $PY -u scripts/train.py \
        --model tsfm_v6 --data-config configs/v6_stage1_synth.yaml --run-dir "$BASE/stage1" \
        --total-episodes "$EP_S1" --batch-size "$BATCH_S1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --lr 1.0e-3 --warmup-steps 800 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.999 --eval-every 4000 \
        2>&1 | tee -a "$BASE/stage1/train.log"
fi

# Stage 2 pilot: Hybrid up to ctx=32,768 + native MV real corpus
if [ ! -f "$BASE/stage2/eval.json" ]; then
    mkdir -p "$BASE/stage2"
    $PY -u scripts/train.py \
        --model tsfm_v6 --data-config configs/v6_stage2_hybrid_32k.yaml --run-dir "$BASE/stage2" \
        --total-episodes "$EP_S2" --batch-size "$BATCH_S2" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 \
        --init-from "$BASE/stage1/ema.pt" \
        --lr 3.0e-4 --warmup-steps 600 \
        --linear-loss-weight "$LIN_WEIGHT" --linear-loss-clamp "$LIN_CLAMP" \
        --short-horizon-weight "$SHORT_H_WEIGHT" --ema-decay 0.999 --eval-every 4000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob "$REAL_MIX" \
        --real-mv-prob "$REAL_MV" --real-subsample-prob "$SUBSAMPLE_PROB" \
        2>&1 | tee -a "$BASE/stage2/train.log"
fi

# Inspect learned Bidirectional GroupAttention gates (stage1 vs stage2)
$PY -c "
import torch
for tag in ('stage1/ema.pt', 'stage2/ema.pt'):
    ckpt = torch.load('$BASE/' + tag, map_location='cpu', weights_only=False)
    print(f'=== V6 Bidirectional GroupAttention gates ({tag}, step={ckpt.get(\"step\")}) ===')
    for k, v in ckpt['model'].items():
        if k.endswith('.group_attn.gate'):
            g = torch.tanh(v.float()).abs()
            print(f'  {k}: mean={g.mean():.4f} max={g.max():.4f} median={g.median():.4f}')
"

$PY -u scripts/probe_rw.py --model "$BASE/stage2/ema.pt"  --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage2/last.pt" --device cuda --no-full-horizon

# --- GIFT-Eval dev_clean ONLY (96 configs) ---
if [ ! -f "reports/gift_eval/v6_pilot_s${SEED}_ema_p8_mv_ctx8192_clip0_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$BASE/stage2/ema.pt" --split dev_clean \
        --name "v6_pilot_s${SEED}_ema_p8_mv_ctx8192_clip0" \
        --max-context 8192 --patch-size 8 --batch-size 64 --clip-nonnegative --multivariate-group
fi

if [ ! -f "reports/gift_eval/v6_pilot_s${SEED}_ema_mp_mv_ctx32k_clip0_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$BASE/stage2/ema.pt" --split dev_clean \
        --name "v6_pilot_s${SEED}_ema_mp_mv_ctx32k_clip0" \
        --multi-patch 4:2048 8:8192 16:32768 --batch-size 48 --clip-nonnegative --multivariate-group
fi

if [ ! -f "reports/gift_eval/v6_pilot_s${SEED}_ema_mp_uni_ctx32k_clip0_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py --model "$BASE/stage2/ema.pt" --split dev_clean \
        --name "v6_pilot_s${SEED}_ema_mp_uni_ctx32k_clip0" \
        --multi-patch 4:2048 8:8192 16:32768 --batch-size 48 --clip-nonnegative --no-multivariate-group
fi

# --- Independent fev-bench (100 tasks + strict 0-overlap): WITHOUT vs WITH covariates! ---
if [ ! -f "reports/fev_bench/v6_pilot_s${SEED}_fev_mp_nocov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage2/ema.pt" --name "v6_pilot_s${SEED}_fev_mp_nocov" \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:2048 8:8192 16:32768 --batch-size 48 --clip-nonnegative \
        --multivariate-group --no-use-covariates
fi

if [ ! -f "reports/fev_bench/v6_pilot_s${SEED}_fev_mp_cov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage2/ema.pt" --name "v6_pilot_s${SEED}_fev_mp_cov" \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:2048 8:8192 16:32768 --batch-size 48 --clip-nonnegative \
        --multivariate-group --use-covariates
fi

echo "=== TSFM V6 PILOT COMPLETE ==="
