# Cycle 18 plan: one seasonal weight per window, fixed by the two past blocks

Written before any C18 score was computed (2026-12-13). Local CPU only: no VM, no GPU, no model download, no GIFT test labels, no training, no persistent weight.

## Fixed parts
- B frozen: c11_B_s0 / c11_B_s1, saved CPU forecasts `runs/c16/preds/<run>` (context <= 4096, symmetrized, 64-query full-horizon, per-prefix normalization, 9 quantiles).
- C16 selector = local `probe_tsfm_b.probe` + `c16_probe.make_fn`, unchanged: candidates `calendar_lags(freq)`, 25 % test on the two past blocks, thresholds and tie-break unchanged. Rejected rows keep B exactly.
- Clean dev split: 96 configs, 247,343 instances. Windows, cut dates, masks, scales, Seasonal-Naive denominators and geometric means are those of `gift_eval.score` and the c16 reference CSVs. No rounding, no zero floor.

## The single change (cycle18.py, unchanged)
1. For each row the selector accepts, with its selected period p and each past block k (oldest first, end_k = c-2H, c-H):
   - b_past = the B medians the selector already computed on the prefix x[:end_k] (recorded from the callback; no new B call);
   - s_past = `_template(x[:end_k], H, p)` (same prefix);
   - y_past = x[end_k:end_k+H] (inside the current history).
2. alpha = `past_weights(b_past, s_past, y_past, active)`: the per-block L1-optimal a_k in [0,1] (ties toward 0.25), then median(a_1, 0.25, a_2).
3. q18 = `forecast(q_b, s_now, alpha)` with s_now = `_template(x, H, p)`. q16 = `forecast(q_b, s_now, 0.25*active)` must equal the probe's seasonal output.

## Checks
- `python3 cycle18.py` self-tests.
- q16 == probe seasonal output, and C16 == the cycle-16 probe CSV per config (CPU vs GPU selector differences are reported).
- Rejected rows: q18 == q_b exactly. Leading masks are kept (left padding stripped only).
- Invariance: replacing every dev label of the current windows leaves alpha and q18 unchanged (one config, rerun).
- Margin, evaluation code only, after forecasts are frozen: per-window bound `cycle18.offline_sae_bound` and per-patch bound `cycle17.offline_sae_bound`, with the repo reductions (weight 1/se per window, NaN for masked or non-scalable steps). Col 0 must equal C16. Per window: patch bound <= window bound <= min(C16, C18) within tolerance. No dev-target coefficient is saved or reused.

## Decision (paired, unrounded repo scores; C16 recomputed in this run)
C18 passes a seed only if all three hold:
- rel. MASE(C18) <= rel. MASE(C16) - 0.003 (indicative: seed 0 0.754485, seed 1 0.757064);
- rel. WQL(C18) <= rel. WQL(C16) (indicative 0.605950 / 0.611196);
- rel. MASE without 10S (90 configs) strictly below C16's (seed 0 0.747272; seed 1 recomputed).

Seed 0 first. If it fails: stop, keep C16. Otherwise seed 1, unchanged. GIFT test stays closed either way. No coefficient search after reading the scores. If C18 fails, the cycle ends with no new weight variant. The next decision is about the quality of B's median, with C16 as the reference.

## Report
- Scores of B, C16, C18 and both bounds, plus the results without 10S.
- Gains by lead bucket (0-15 / 16-95 / 96-383 / 384+), configs won or lost.
- CPU cost and peak memory.
- Active windows split by alpha > / < / = 0.25: counts and the sum of weighted absolute-error changes.
- Regressions concentrated on one dataset.
- Window-oracle margin vs failure of the past coefficient to transfer.
