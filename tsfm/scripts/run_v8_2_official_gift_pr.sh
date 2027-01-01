#!/usr/bin/env bash
# Official GIFT-Eval (97 configs) PR Evaluation for TSFM-v8.2-10M (~20-25 min on 1x H100 spot, ~$1!)
# Runs BOTH:
#   Stage A: Fast GPU inference via eval_gift.py --split test --save-preds (exact cal1d winning setting!)
#   Stage B: Unmodified official SalesforceAIResearch/gift-eval + gluonts.evaluate_model harness
#            in an isolated Python 3.11 + numpy 1.26 + gluonts 0.15 venv, producing the exact PR-ready:
#              reports/gift_eval_pr/<MODEL_NAME>/all_results.csv  (97 rows x 15 official columns)
#              reports/gift_eval_pr/<MODEL_NAME>/config.json
#              reports/gift_eval_pr/<MODEL_NAME>/official_verification_report.md
#            PLUS a 97-config cross-audit asserting 0 discrepancy between official GluonTS & eval_gift.py!
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
CKPT_PATH=${CKPT_PATH:-runs/v8_2_final/stage5_pro_adapter/ema.pt}
MODEL_NAME=${MODEL_NAME:-TSFM-v8.2-10M}
CAL_MIN_DT=${CAL_MIN_DT:-86400}
BS_EVAL=${BS_EVAL:-128}
MODEL_TYPE=${MODEL_TYPE:-zero-shot}
ORG_NAME=${ORG_NAME:-Independent}
MODEL_LINK=${MODEL_LINK:-https://huggingface.co/TBD/TSFM-v8.2-10M}
CODE_LINK=${CODE_LINK:-https://github.com/SalesforceAIResearch/gift-eval/blob/main/notebooks/tsfm.ipynb}

if [ ! -f "$CKPT_PATH" ]; then
    echo "ERROR: Missing checkpoint at $CKPT_PATH"
    exit 1
fi

echo "=== OFFICIAL GIFT-EVAL PR RUN | MODEL=${MODEL_NAME} | CKPT=${CKPT_PATH} | CAL_MIN_DT=${CAL_MIN_DT}s ==="

# 0) Sanity tests + RW probe
$PY -m pytest -q tests/models/test_v8_architecture.py tests/benchmarks/test_p0_eval_tools.py tests/benchmarks/test_official_gift_pr.py
$PY -u scripts/probe_rw.py --model "$CKPT_PATH" --device cuda --no-full-horizon

# 1) Ensure official Salesforce/GiftEval dataset is downloaded
[ -d data/gift_eval ] || $PY scripts/eval_gift.py --download

# 2) Pre-flight Stage B venv & official GluonTS harness BEFORE GPU inference (fails in ~20s if anything is wrong!)
OFFICIAL_REPO="/tmp/gift-eval-official"
OFFICIAL_VENV="/tmp/gift-eval-venv"
if [ ! -d "$OFFICIAL_REPO/.git" ]; then
    git clone --depth 1 https://github.com/SalesforceAIResearch/gift-eval.git "$OFFICIAL_REPO"
fi
echo "Official SalesforceAIResearch/gift-eval HEAD: $(git -C "$OFFICIAL_REPO" rev-parse HEAD)"

if [ ! -x "$OFFICIAL_VENV/bin/python" ]; then
    uv venv --python 3.11 "$OFFICIAL_VENV"
    uv pip install --python "$OFFICIAL_VENV/bin/python" \
        "numpy~=1.26.4" "pandas>=2.0.0,<2.3" "scipy~=1.11.4" \
        "pyarrow>=14.0,<20.0" "pydantic>=1.10,<2.12" "huggingface-hub>=0.24,<1.0" \
        "gluonts~=0.15.1" "datasets>=2.17.1,<3.0" \
        "python-dotenv>=1.0" "orjson" "toolz"
    uv pip install --python "$OFFICIAL_VENV/bin/python" --no-deps "$OFFICIAL_REPO"
fi

SNAIVE_CSV="benchmarks/gift_eval/reference/Seasonal_Naive.csv"
for cand in "$OFFICIAL_REPO/results/Seasonal_Naive/all_results.csv" "$OFFICIAL_REPO/results/seasonal_naive/all_results.csv"; do
    if [ -f "$cand" ]; then
        SNAIVE_CSV="$cand"
        break
    fi
done
echo "Official Seasonal_Naive reference: $SNAIVE_CSV"

GIFT_EVAL="$(pwd)/data/gift_eval" "$OFFICIAL_VENV/bin/python" -u scripts/score_gift_official_pr.py \
    --check-only \
    --gift-eval-dir data/gift_eval \
    --snaive-csv "$SNAIVE_CSV"

# 3) Stage A (GPU): Run full 97-config official test split & save exact .npz quantile forecasts
PREDS_DIR="reports/gift_eval_pr/${MODEL_NAME}_preds"
OURS_NAME="${MODEL_NAME}_official_internal"
if [ ! -f "reports/gift_eval/${OURS_NAME}.csv" ]; then
    $PY -u scripts/eval_gift.py \
        --model "$CKPT_PATH" --split test --name "$OURS_NAME" \
        --multi-patch 4:4096 8:16384 16:32768 --smart-multi-patch \
        --symmetric --clip-nonnegative --safety-clamp-mult 10000 \
        --calendar --calendar-min-dt-seconds "$CAL_MIN_DT" \
        --batch-size "$BS_EVAL" --save-preds "$PREDS_DIR"
fi

# 4) Stage B (Full 97-config official SalesforceAIResearch/gift-eval + GluonTS scoring & cross-audit!)
OUT_PR_DIR="reports/gift_eval_pr/${MODEL_NAME}"
GIFT_EVAL="$(pwd)/data/gift_eval" "$OFFICIAL_VENV/bin/python" -u scripts/score_gift_official_pr.py \
    --preds-dir "$PREDS_DIR" \
    --gift-eval-dir data/gift_eval \
    --props-json benchmarks/gift_eval/reference/dataset_properties.json \
    --snaive-csv "$SNAIVE_CSV" \
    --ref-dir benchmarks/gift_eval/reference \
    --ours-csv "reports/gift_eval/${OURS_NAME}.csv" \
    --out-dir "$OUT_PR_DIR" \
    --model-name "$MODEL_NAME" \
    --model-type "$MODEL_TYPE" \
    --model-dtype float32 \
    --model-link "$MODEL_LINK" \
    --code-link "$CODE_LINK" \
    --org "$ORG_NAME" \
    --testdata-leakage No \
    --replication-code-available Yes \
    --verify-snaive

# Also run our detailed breakdown analyzer on our internal CSV
$PY -u scripts/analyze_gift.py --summary "reports/gift_eval/${OURS_NAME}.csv"

echo "=== OFFICIAL GIFT-EVAL PR EVALUATION COMPLETE ==="
