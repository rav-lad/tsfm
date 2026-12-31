#!/usr/bin/env bash
# TSFM V8.1-Pro Flagship All-In Run (9.91M <= 10.0M total: 8.16M Core + 1.75M CovariateAdapterV8 p=4)
# Target hardware: 1x H100 (80 GB) spot (~11-15h with batched NorMuon + dhf=128 + BS2=128, ~$24-$34), 280 GiB disk!
#
# Built-in Fast GPU Gate (~3 min before 120 GB download):
#   - Full pytest gate on GPU (compile fullgraph=True, batched NorMuon, sub-Nyquist calendar, p=4 adapter)
#   - Real-scale VRAM & speed check at BS2=128, L=32768, H=1024 + BS_AD=128, C=8 (fails fast on OOM/NaN!)
#
# Stage 1: 15.0M pure synth (Batched NorMuon + WSD plateau + Balanced Tiled DHF + Value Residual)
# Stage 2: 30.0M hybrid 32K (Batched NorMuon + WSD plateau + Clean Sub-Nyquist Calendar + Reverso Aug, 70% real)
# Stage 3: 15.0M short+medium sharpness + WSD linear decay tail (75% real, ema=0.9998)
# Stage 4: 10.0M CovSynth V8.1 (frozen 8.16M core -> 1.75M p=4 isolated CovariateAdapterV8, 26% control!)
# Eval:    dev_clean + fev-bench (nocov AND withcov, vectorized <10 min!)
#          (optional EVAL_OFFICIAL_TEST=1 for final GIFT-Eval test + Datadog BOOM; default 0!)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-14}
SEED=${SEED:-0}
RUN_FAST_GATE=${RUN_FAST_GATE:-1}
EVAL_OFFICIAL_TEST=${EVAL_OFFICIAL_TEST:-0}

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    BS1=${BS1:-192}
    BS2=${BS2:-128}
    BS_AD=${BS_AD:-128}
    BS_EVAL=${BS_EVAL:-128}
else
    BS1=${BS1:-96}
    BS2=${BS2:-64}
    BS_AD=${BS_AD:-64}
    BS_EVAL=${BS_EVAL:-64}
fi

COMPILE=${COMPILE:-1}
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then
    COMPILE_FLAG="--compile-model"
fi

PACKED_DIR=${PACKED_DIR:-data/v8_multisource_85gb_packed}
BASE="runs/v8_1_10m_s${SEED}"

echo "=== TSFM V8.1-10M Flagship | GPU=${GPU_MIB} MiB | BS1=${BS1} BS2=${BS2} BS_AD=${BS_AD} | COMPILE=${COMPILE} ==="

# 0) Built-in Fast GPU Gate: unit tests + real-scale BS2=128 L=32K VRAM/speed check BEFORE download!
if [ "$RUN_FAST_GATE" = "1" ] && [ ! -d "$BASE/stage1_synth" ]; then
    $PY -m pytest -q tests/models/test_v8_architecture.py tests/benchmarks/test_p0_eval_tools.py
    echo "=== FAST GPU GATE: Checking BS2=${BS2} L=32768 + BS_AD=${BS_AD} C=8 VRAM & throughput ==="
    $PY -u -c "
import time, torch
from tsfm.models import MODEL_PRESETS, build_model
from tsfm.data import Role
from tsfm.training.optim import make_normuon_optimizer

dev = torch.device('cuda')
torch.cuda.reset_peak_memory_stats(dev)

# 1) Core V8.1 at worst-case L=32768, H=1024, p=16, BS=${BS2} with compile + batched NorMuon!
m = build_model(MODEL_PRESETS['tsfm_v8_core']).to(dev).train()
if '${COMPILE}' == '1':
    m.compile_backbone(dynamic=True, fullgraph=True)
opt = make_normuon_optimizer(m, lr=4e-4, weight_decay=0.01, muon_lr_mult=1.5)
B, L, H = ${BS2}, 32768, 1024
x = torch.randn(B, 1, L + H, device=dev)
mask = torch.ones(B, 1, L + H, device=dev, dtype=torch.bool); mask[:, :, L:] = False
pad = torch.ones(B, 1, L + H, device=dev, dtype=torch.bool)
roles = torch.full((B, 1), Role.TARGET, device=dev, dtype=torch.int8)
lens = torch.tensor([[L, H]] * B, device=dev, dtype=torch.int32)
cal = torch.zeros(B, L + H, 14, device=dev)
for step in range(4):
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out = m(x, mask, pad, roles, lens, horizon=H, patch_size=16, origin=L, calendar_features=cal)
        loss = out['quantiles_model'].pow(2).mean()
        if 'tiled_dhf_pack' in out:
            loss = loss + 0.5 * out['tiled_dhf_pack']['q_m'].pow(2).mean()
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if step == 3:
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f'GATE CORE OK: L=32768 BS={B} steady_dt={dt*1000:.1f}ms ({B/dt:.0f} ep/s) peak_vram={peak_gb:.2f} GiB')
        assert torch.isfinite(loss), 'Non-finite loss in core gate!'
        assert peak_gb < 72.0, f'Core peak VRAM too high: {peak_gb:.2f} GiB'

del m, opt, x, mask, pad, roles, lens, cal, out, loss
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(dev)

# 2) Pro V8.1 p=4 Adapter at worst-case L=1024, H=288, C=8, BS=${BS_AD}!
mp = build_model(MODEL_PRESETS['tsfm_v8_pro']).to(dev).train()
for n, p in mp.named_parameters():
    p.requires_grad = n.startswith('adapter.')
opt_a = torch.optim.AdamW([p for p in mp.parameters() if p.requires_grad], lr=4e-4)
Ba, La, Ha, Ca = ${BS_AD}, 1024, 288, 8
xa = torch.randn(Ba, Ca, La + Ha, device=dev)
ma = torch.ones(Ba, Ca, La + Ha, device=dev, dtype=torch.bool); ma[:, 0, La:] = False
pa = torch.ones(Ba, Ca, La + Ha, device=dev, dtype=torch.bool)
ra = torch.full((Ba, Ca), Role.KNOWN_FUTURE, device=dev, dtype=torch.int8); ra[:, 0] = Role.TARGET
la = torch.tensor([[La, Ha]] * Ba, device=dev, dtype=torch.int32)
for step in range(3):
    t0 = time.perf_counter()
    opt_a.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out = mp(xa, ma, pa, ra, la, horizon=Ha, patch_size=8, origin=La)
        loss = out['quantiles_model'].pow(2).mean()
    loss.backward()
    opt_a.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if step == 2:
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f'GATE ADAPTER OK: L=1024 C=8 p=4 BS={Ba} steady_dt={dt*1000:.1f}ms ({Ba/dt:.0f} ep/s) peak_vram={peak_gb:.2f} GiB')
        assert torch.isfinite(loss), 'Non-finite loss in adapter gate!'
        assert peak_gb < 65.0, f'Adapter peak VRAM too high: {peak_gb:.2f} GiB'
print('=== ALL FAST GPU GATES PASSED ===')
"
fi

[ -d data/holdouts/holdout_v1 ] || $PY scripts/build_holdouts.py
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 1) Full ~121 GB leak-free corpus (GiftEvalPretrain + Chronos whitelist incl. rescued ushcn_daily + real timestamps)
if [ ! -f "$PACKED_DIR/manifest.json" ]; then
    $PY -u scripts/download_gift_pretrain.py \
        --arrow-dir data/v8_multisource_raw \
        --packed-dir "$PACKED_DIR" \
        --max-total-gb 120.0 \
        --max-mb-per-subset 65000 \
        --max-shards-per-subset 150 \
        --max-series-per-subset 400000 \
        --climate-max-mb 2500 \
        --include-chronos-clean \
        --chronos-weather-max-mb 2500 \
        --delete-arrow-after-pack
fi

$PY -c "
import json, numpy as np
from pathlib import Path
man = json.loads(Path('$PACKED_DIR/manifest.json').read_text())
idx = np.load('$PACKED_DIR/index.npz', allow_pickle=False)
ts_cov = float(np.isfinite(idx['start_epoch_s']).mean()) if 'start_epoch_s' in idx else 0.0
ushcn = man.get('subset_counts', {}).get('chronos_ushcn_daily', 0)
print(f'V8.1 Flagship Corpus: {man[\"n_subsets\"]} families, {man[\"n_series\"]:,} series, {man[\"total_points\"]/1e9:.2f}B pts, {man[\"size_mb\"]/1024:.2f} GB | real_timestamps={ts_cov:.1%} | chronos_ushcn_daily={ushcn:,}')
"

# 2) Stage 1: 15.0M pure synth (Batched NorMuon + WSD plateau)
if [ ! -f "$BASE/stage1_synth/eval.json" ]; then
    mkdir -p "$BASE/stage1_synth"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage1_synth.yaml --run-dir "$BASE/stage1_synth" \
        --total-episodes 15000000 --batch-size "$BS1" --num-workers "$WORKERS" \
        --seed "$SEED" --resume --amp-bf16 $COMPILE_FLAG \
        --optimizer normuon --muon-lr-mult 1.5 --lr 1.0e-3 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.0 --warmup-steps 1000 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.25 --ema-decay 0.9995 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage1_synth/train.log"
fi

# 3) Stage 2: 30.0M hybrid 32K (Batched NorMuon + WSD plateau + Clean Sub-Nyquist Calendar + Reverso Aug)
if [ ! -f "$BASE/stage2_hybrid/eval.json" ]; then
    mkdir -p "$BASE/stage2_hybrid"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage2_hybrid_32k.yaml --run-dir "$BASE/stage2_hybrid" \
        --total-episodes 30000000 --batch-size "$BS2" --num-workers "$WORKERS" \
        --seed "$((SEED + 1))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage1_synth/ema.pt" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 4.5e-4 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.0 --warmup-steps 1000 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.20 --ema-decay 0.9996 --eval-every 8000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.70 \
        --real-subsample-prob 0.45 --reverso-aug-prob 1.0 \
        2>&1 | tee -a "$BASE/stage2_hybrid/train.log"
fi

# 4) Stage 3: 15.0M short+medium sharpness + WSD linear decay tail (ema=0.9998)
if [ ! -f "$BASE/stage3_anneal/eval.json" ]; then
    mkdir -p "$BASE/stage3_anneal"
    $PY -u scripts/train.py \
        --model tsfm_v8_core --data-config configs/v8_stage3_anneal.yaml --run-dir "$BASE/stage3_anneal" \
        --total-episodes 15000000 --batch-size "$BS2" --num-workers "$WORKERS" \
        --seed "$((SEED + 2))" --resume --amp-bf16 $COMPILE_FLAG \
        --init-from "$BASE/stage2_hybrid/ema.pt" \
        --optimizer normuon --muon-lr-mult 1.5 --lr 2.5e-4 --min-lr-ratio 0.02 --weight-decay 0.01 \
        --lr-schedule wsd --wsd-decay-frac 0.35 --warmup-steps 500 \
        --tiled-dhf-weight 0.50 --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --short-horizon-weight 0.40 --ema-decay 0.9998 --eval-every 6000 \
        --real-corpus-dir "$PACKED_DIR" --real-mix-prob 0.75 \
        --real-subsample-prob 0.45 --reverso-aug-prob 0.75 \
        2>&1 | tee -a "$BASE/stage3_anneal/train.log"
fi

# 5) Stage 4 (V8.1-Pro 9.91M): Frozen V8.1-Core + 10.0M CovSynth V8.1 for 1.75M p=4 isolated CovariateAdapterV8
if [ ! -f "$BASE/stage4_pro_adapter/eval.json" ]; then
    mkdir -p "$BASE/stage4_pro_adapter"
    $PY -u scripts/train.py \
        --model tsfm_v8_pro --data-config configs/v8_stage4_adapter_covsynth.yaml --run-dir "$BASE/stage4_pro_adapter" \
        --total-episodes 10000000 --batch-size "$BS_AD" --num-workers "$WORKERS" \
        --seed "$((SEED + 3))" --resume --amp-bf16 \
        --init-from "$BASE/stage3_anneal/ema.pt" --allow-partial-init --freeze-backbone-for-adapter \
        --optimizer adamw --lr 4.5e-4 --min-lr-ratio 0.05 --weight-decay 0.01 \
        --lr-schedule cosine --warmup-steps 600 \
        --linear-loss-weight 0.20 --linear-loss-clamp 10.0 \
        --real-corpus-dir "$PACKED_DIR" --covsynth-prob 1.0 --ema-decay 0.9996 --eval-every 6000 \
        2>&1 | tee -a "$BASE/stage4_pro_adapter/train.log"
fi

# 6) Random-walk probe + GIFT-Eval dev_clean (96 configs)
$PY -u scripts/probe_rw.py --model "$BASE/stage3_anneal/ema.pt" --device cuda --no-full-horizon
$PY -u scripts/probe_rw.py --model "$BASE/stage4_pro_adapter/ema.pt" --device cuda --no-full-horizon

for stage_pair in "s2:$BASE/stage2_hybrid/ema.pt" "s3:$BASE/stage3_anneal/ema.pt" "s4pro:$BASE/stage4_pro_adapter/ema.pt"; do
    tag="${stage_pair%%:*}"
    ckpt="${stage_pair#*:}"
    if [ ! -f "reports/gift_eval/v8_1_10m_${tag}_smp_devclean.csv" ]; then
        $PY -u scripts/eval_gift.py \
            --model "$ckpt" --split dev_clean --name "v8_1_10m_${tag}_smp" \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL"
    fi
done

# 7) fev-bench (BOTH nocov and withcov + fixed U51 strict 0-overlap audit; vectorized <10 min total!)
if [ ! -f "reports/fev_bench/v8_1_10m_pro_fev_nocov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage4_pro_adapter/ema.pt" --name v8_1_10m_pro_fev_nocov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --no-use-covariates --batch-size "$BS_EVAL"
fi

if [ ! -f "reports/fev_bench/v8_1_10m_pro_fev_withcov_report.md" ]; then
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$BASE/stage4_pro_adapter/ema.pt" --name v8_1_10m_pro_fev_withcov \
        --pretrain-manifest "$PACKED_DIR/manifest.json" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --use-covariates --batch-size "$BS_EVAL"
fi

# 8) Optional final official GIFT-Eval test + Datadog BOOM (enable ONLY on final approved flagship!)
if [ "$EVAL_OFFICIAL_TEST" = "1" ]; then
    if [ ! -f "reports/gift_eval/v8_1_10m_official_test.csv" ]; then
        $PY -u scripts/eval_gift.py \
            --model "$BASE/stage4_pro_adapter/ema.pt" --split test --name v8_1_10m_official_test \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL"
    fi
    $PY -u scripts/analyze_gift.py --summary reports/gift_eval/v8_1_10m_official_test.csv
    if [ ! -f "data/boom/.download_complete" ]; then
        $PY -u scripts/eval_boom.py --download --root data/boom
    fi
    if [ ! -f "reports/boom/v8_1_10m_official_boom.md" ]; then
        $PY -u scripts/eval_boom.py \
            --model "$BASE/stage4_pro_adapter/ema.pt" --root data/boom --name v8_1_10m_official_boom \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 --batch-size "$BS_EVAL" --resume
    fi
fi

echo "=== TSFM V8.1-10M FLAGSHIP COMPLETE ==="
