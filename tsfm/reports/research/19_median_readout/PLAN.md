# Cycle 19 plan: a linear shift learned on B's head features (median-only vs nine-quantile objective)

Written 2026-12-13, before any cycle-19 evaluation. Local CPU only (WSL). No Nebius action: VM tsfm-c18 stays stopped and untouched. No model download, no GIFT test label, no push or merge.

## Git state at the start
- Branch research/synthetic-generators, HEAD 3ac6ad2 (cycle 16 step 4).
- Uncommitted:
  - `cycle17.py`, `cycle18.py`, `cycle19.py` (repo root);
  - `tsfm/scripts/c17_*`, `tsfm/scripts/c18_*`, `tsfm/scripts/nebius/c1{7,8}_launch.sh`;
  - reports 17_seasonal_weight/ and 18_past_weight/ (18's REPORT.md corrected in step 1 below);
  - older untracked folders (00-07, vm_logs, leads.log) left alone.

## Step 1: C18 accounting (done before this plan's evaluations)
- The +1.034 of the C18 lead table is the sum over the 96 configs of raw MASE differences (C18 - C16). +0.874 of it comes from covid_deaths/D/short (MASE 38.9).
- The log score improves instead: sum of the 96 log ratios = -0.23770, geo ratio 0.997527.
- The per-config x lead-bucket parts were not saved, so `log_attribution` cannot be applied to C18. The C18 report label is corrected.
- No coefficient retuning.

## Step 2: B code checks
- Quantiles come from the median through cumulative softplus widths (`forecast_series`). Check by autograd on a small synthetic batch:
  - the loss is the equal mean of 9 pinballs (`masked_pinball`, per-series reduction);
  - the gradient of the other 8 quantiles reaches the median raw output;
  - the gradient w.r.t. a common translation per position equals (#quantiles above the target - 4.5) / 9 off ties, times the position weight;
  - compare with the gradient of a median-only pinball.
- Any difference is documented before reading results.

## Systems (B frozen, eval mode, fp32)
- z_j = `pred_norm` output entering `head`, for each of the 64 future patches (D = 192). q = B's anchored model-space quantiles (before the inverse asinh). Both come from one replica of `forecast_series`, checked equal to B's own output.
- shift(j) = z_j W + b, with W [192,16], b [16]: 3,088 parameters, zero init. q_new = q + shift on all 9 quantiles.
- **B:** shift 0.
- **A:** trained on the mean of the 9 pinballs.
- **M:** trained on the 0.5 pinball only.
- Both are trained by `cycle19.PairedReadout`: Adam, its own fixed schedule, 1,024 updates, final weights. A and M share every batch.

## Synthetic protocol (per seed s, B = c11_B_s<s>)
- Data: configs/train_c10_cal25.yaml (B's continuation mix), split `train/c19_s<s>`, exactly 65,536 new episodes = 1,024 batches of 64, built like the training loader (per-batch context bucket, `source.episode(i, context_bucket)`). No C16 filtering.
- Collate as in training (RobustScaler, pad to 32). One B forward per batch with 64 queries (horizon 1024).
- Targets y: `to_model_space(target_future, loc, scale)`. Weights w: loss_mask / (masked count of the series), 0 beyond H, so each series weighs equally as in `loss_reduction: series`.
- Holdout: independent split `val_id/c19_holdout_s<s>`, 64 batches of 64, same construction. Log MAE (median) and 9-quantile pinball for B, A and M with the same weights.
- Checks:
  - predict(theta = 0) == B;
  - B's parameters are unchanged (sha of the state dict before and after);
  - forecasts don't change when future labels are perturbed;
  - finite-difference gradients (module self-test).

## Clean dev evaluation (96 configs, 247,343 instances)
- Context <= 4096, full 1024-step horizon then crop.
- Projection applied to the x and -x branches separately in model space, then inverse transforms, then symmetrization (point = (p_x - p_-x) / 2, q = (q_x - q_-x reversed) / 2).
- One B pass per prefix gives B, A and M. B must reproduce the saved CPU predictions.
- For each system, the local C16 selector (`probe_tsfm_b.probe`, coefficient 0.25, unchanged) receives that system's own historical medians, from the shared prefix passes, cached.
- Six systems scored by `gift_eval.score`: B, A, M, B+C16, A+C16, M+C16.
- Per config: MASE, WQL, lead parts (1-16 / 17-96 / 97-384 / 385+, sum of |e|/se / count). C16 selection-change rate vs B+C16.
- `log_attribution` of M vs B and M vs A, raw.
- Results saved per config, in batches, with time and peak memory estimated on the first batches.

## Decision (fixed now, unrounded paired values)
- **Hypothesis kept** only if raw M beats raw B AND raw A in rel. MASE (a direction check, not a significance test).
- **Final candidate kept** only if, in addition, M+C16 passes against B+C16 on each seed:
  - rel. MASE <= B+C16 - 0.003 (seed 0: 0.754485; seed 1: 0.757064);
  - rel. WQL <= B+C16 (0.605950 / 0.611196);
  - rel. MASE without 10S strictly below B+C16 without 10S (seed 0: 0.747272; seed 1 recomputed).
- Seed 0 first. Any failure: keep C16 and stop. Otherwise seed 1, unchanged. A stays the control even if it wins. GIFT test stays closed.
- A failure doesn't show that the median of a fully retrained model cannot improve.
