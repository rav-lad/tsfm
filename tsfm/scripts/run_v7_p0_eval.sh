#!/usr/bin/env bash
# TSFM V7-10M Phase P0 Official Evaluation & Inference Verification Suite
# Target hardware: 1x H100 (80 GB) or L40S (48 GB) spot (~45-75 min, ~$1.0-$2.5), 100 GiB disk.
#
# Strict zero-leak protocol:
#   1. Verify P0 unit tests (pytest).
#   2. Ablate inference guards on GIFT-Eval dev_clean ONLY (96 configs):
#        A = baseline V7 multi-patch (4:4096 8:16384 16:32768) + clip0 + Toto 2.0 safety clamp (1e4)
#        B = A + Reverso Alg. 5 FFT auto-downsampling
#      Automatically select the strict dev_clean winner (never tuning on test or BOOM).
#   3. Run ONE clean Official GIFT-Eval test (97 configs) evaluation on the dev_clean winner,
#      recording MASE, WQL/CRPS, PI80/PI60 calibration, non-negativity violation rate, and latency.
#   4. Run Datadog BOOM official zero-shot observability benchmark (full Datadog/BOOM + boom_properties.json).
#   5. Re-evaluate fev-bench (100 tasks + fixed strict U51 0-overlap audit) using the exact same final config.
#
# 100% idempotent / spot-resumable (skips completed reports; eval_boom.py resumes row-by-row).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
CKPT=${CKPT:-runs/v7_10m_s0/stage4_anneal/ema.pt}
MANIFEST=${MANIFEST:-data/v7_multisource_85gb_packed/manifest.json}
RUN_FEV=${RUN_FEV:-1}
RUN_BOOM=${RUN_BOOM:-1}

if [ ! -f "$CKPT" ]; then
    echo "ERROR: Checkpoint not found at $CKPT" >&2
    exit 1
fi

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 46000)
if [ "${GPU_MIB:-46000}" -ge 70000 ]; then
    BS=${BS:-128}
else
    BS=${BS:-64}
fi

echo "=== TSFM V7-10M Phase P0 Official Eval | GPU=${GPU_MIB} MiB | BS=${BS} | CKPT=${CKPT} ==="

# 1) Fast unit test verification
$PY -m pytest -q tests/benchmarks/test_p0_eval_tools.py tests/benchmarks/test_ratein_and_fev.py

# 2) Ensure GIFT-Eval dataset is present
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 3) GIFT-Eval dev_clean inference guard ablations (A: safety_clamp=1e4, B: +fft_downsample)
if [ ! -f "reports/gift_eval/v7_10m_p0_dev_clamp_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$CKPT" --split dev_clean --name v7_10m_p0_dev_clamp \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --batch-size "$BS"
fi

if [ ! -f "reports/gift_eval/v7_10m_p0_dev_clamp_fftds_devclean.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$CKPT" --split dev_clean --name v7_10m_p0_dev_clamp_fftds \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 --fft-downsample \
        --batch-size "$BS"
fi

# Strictly choose winning inference flags on dev_clean ONLY (require >=0.0005 MASE gain to adopt fft_downsample)
WINNER=$($PY -c "
import csv, math
def dev_gmean(path, col):
    vals = []
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            v, s = float(r[col]), float(r['snaive_' + col])
            if s > 0 and math.isfinite(v) and math.isfinite(s):
                vals.append(math.log(v / s))
    return math.exp(sum(vals) / len(vals))
m_a = dev_gmean('reports/gift_eval/v7_10m_p0_dev_clamp_devclean.csv', 'MASE')
w_a = dev_gmean('reports/gift_eval/v7_10m_p0_dev_clamp_devclean.csv', 'WQL')
m_b = dev_gmean('reports/gift_eval/v7_10m_p0_dev_clamp_fftds_devclean.csv', 'MASE')
w_b = dev_gmean('reports/gift_eval/v7_10m_p0_dev_clamp_fftds_devclean.csv', 'WQL')
import sys
print(f'dev_clean A (clamp):       MASE={m_a:.5f} WQL={w_a:.5f}', file=sys.stderr)
print(f'dev_clean B (clamp+fftds): MASE={m_b:.5f} WQL={w_b:.5f}', file=sys.stderr)
print('B' if (m_b < m_a - 0.0005 and w_b <= w_a + 0.0005) else 'A')
")
echo "=== Selected dev_clean winner: $WINNER ==="

FFT_FLAG="--no-fft-downsample"
if [ "$WINNER" = "B" ]; then
    FFT_FLAG="--fft-downsample"
fi

# 4) ONE clean Official GIFT-Eval TEST evaluation (97 configs)
if [ ! -f "reports/gift_eval/v7_10m_official_test.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$CKPT" --split test --name v7_10m_official_test \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 $FFT_FLAG \
        --batch-size "$BS"
fi

$PY -u scripts/analyze_gift.py --summary reports/gift_eval/v7_10m_official_test.csv
$PY -u scripts/analyze_gift.py reports/gift_eval/v7_10m_official_test.csv --ref Timestral-28M --top 20 \
    > reports/gift_eval/v7_10m_official_test_vs_timestral28m.md
$PY -u scripts/analyze_gift.py reports/gift_eval/v7_10m_official_test.csv --ref Timestral-5M --top 20 \
    > reports/gift_eval/v7_10m_official_test_vs_timestral5m.md

# 5) Official Datadog BOOM zero-shot observability benchmark
if [ "$RUN_BOOM" = "1" ]; then
    if [ ! -f "data/boom/.download_complete" ]; then
        $PY -u scripts/eval_boom.py --download --root data/boom
    fi
    if [ ! -f "reports/boom/v7_10m_official_boom.md" ]; then
        $PY -u scripts/eval_boom.py \
            --model "$CKPT" --root data/boom --name v7_10m_official_boom \
            --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
            --symmetric --clip-nonnegative --safety-clamp-mult 10000 $FFT_FLAG \
            --batch-size "$BS" --resume
    fi
fi

# 6) Re-verify fev-bench with exact final frozen config + fixed U51 strict 0-overlap classifier
if [ "$RUN_FEV" = "1" ] && [ ! -f "reports/fev_bench/v7_10m_p0_official_fev_report.md" ]; then
    MANIFEST_ARG=""
    if [ -f "$MANIFEST" ]; then
        MANIFEST_ARG="--pretrain-manifest $MANIFEST"
    fi
    uv run --no-sync --with fev python -u scripts/eval_fev.py \
        --model "$CKPT" --name v7_10m_p0_official_fev \
        $MANIFEST_ARG \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 $FFT_FLAG \
        --batch-size "$BS"
fi

echo "=== TSFM V7-10M PHASE P0 OFFICIAL EVAL COMPLETE ==="
