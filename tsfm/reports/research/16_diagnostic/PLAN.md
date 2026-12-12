# Cycle 16 — where does B lose accuracy? (diagnostic, CPU only, no training)

Asked by the user on 2026-12-12. Local CPU only: no VM, no training, no weight update, no submission,
merge or push. This plan, its gates and its scripts are committed **before any cycle-16 model
evaluation on the clean dev split**. No test score enters any decision; the test split is not run.

Step 1 (audit of the existing dev results, `STEP1.md`) is done. It found that the `dev` split used since
research 08 puts dev labels in the test region of another term or frequency of the same series on
65 of 96 configs. The user chose (2026-12-12) to build a clean dev split. Everything below uses it.

## 1. Clean dev split (`load_task(split="dev_clean")`, `eval_gift.py --split dev_clean`)

- Family = the dataset directory before the frequency (`ett1`, `electricity`, `LOOP_SEATTLE`, ...).
  Within a family every frequency holds the same series ids (verified: identical id sets, consistent
  start dates).
- For each series id, the series is cut (`clean_cut`):
  - before the earliest test region of its own directory over all terms, by position (exact: one frequency);
  - before the test regions of the family's other frequencies, by time, with one period of margin on
    each side, because the GIFT timestamp convention (start or end of interval) is not documented.
- Then the `dev` rule unchanged: up to 5 windows at the end of what remains (M4: 1), with series below
  32 context points dropped. A config can lose windows or become empty.
- `split="dev"` is unchanged: earlier results stay reproducible.
- Audit (`audit_windows_clean.csv`, done before this plan): 96 configs (car_parts/M/short still empty),
  247,343 instances (old dev 247,617). No clean dev label lies inside any test region of the family: same
  directory, other frequency, or own region. Only solar/H/long and solar/D/short lose a window (2 → 1;
  274 → 137 instances). 23 configs keep exactly the old dev instance ids. `load_task` also asserts that no
  cut passes the config's own test region.

## 2. References on the clean split (CPU, `--save-preds`)

| Run | Checkpoint | Settings |
| --- | --- | --- |
| B0, B1 | `runs/c11/c11_B_s{0,1}/last.pt` | max context 4096, `--full-horizon` (64 future queries, then crop), symmetric averaging, fp32, batch 256 |
| T0, T1 | `runs/c10/c10_T_s{0,1}/last.pt` | same |
| Seasonal Naive | — | computed on the same windows by the evaluator |

- CPU validity (done before this plan): B0 on the old `dev` split, 9 configs (ett1, m4_hourly), CPU vs
  the recorded GPU scores: maximal relative difference 2.2e-7.
- The clean-split B0/B1 scores become the reference and the gate thresholds of section 5. They are
  written once and not recomputed.
- Forecasts are saved per config (instance ids `item@cut`, median, 9 quantiles) in `runs/c16/preds/`.
  Each later step rescores them with `gift_eval.score` and must reproduce the CSV value.

## 3. External reference (step 2 of the request)

- TimeH2O-v1-tiny needs a download of `h2ofm` and public weights. The user has not authorized it; it is
  not run. No adapter is written against an API that cannot be checked locally.
- Fallback, as the request specifies: the same analysis on T0/T1. It measures **only the effect of the
  mix change** (calendar 10 % → 25 %), not a gap to an external model.
- Per config: scores, instances, context actually available (median and minimum of
  min(len(context), 4096)), horizon, and the signed contribution g_i = mean over seeds of
  log(MASE B_i / MASE T_i) (positive = B behind). Top 10 deficits, top 10 advantages, leave-one-dataset-out,
  and the arithmetic of B × exp(−Σ_{i∈G} g_i / N) per group, negative contributions kept. Not a feasible gain.

## 4. Inside the forecasts (step 3)

- Per config and model, per lead step: the sum over instances of |y − ŷ| / seasonal error, over the cells
  that `score` keeps (valid label and scalable instance), divided by the number of kept cells. The steps
  then sum to the config's raw MASE. Identity checked to 1e-9 relative before any use.
- `lead_parts` (leads 1–16, 17–96, 97–384, 385+), stacked in the same config order for every model;
  `compare_leads(B0, B1, [T0, T1], snaive)`; check that `by_lead.sum()` equals log(B/T). Reported per seed,
  with sign. An accounting split, not a causal one.
- Position in the 16-step output patch (future queries start at the origin, so lead j sits at position
  j mod 16): the error at the first step of a patch vs the last step of the previous one, compared with
  the same ratio for two adjacent steps inside a patch, by frequency and term.
- Periodic profiles (configs whose Seasonal Naive beats Naive on the dev windows): amplitude ratio
  (std of the forecast's seasonal deviation / std of the actual one) and the phase lag maximizing their
  cross-correlation. Trend series: signed bias (y − ŷ) / seasonal error per lead bucket. Future values are
  used only to evaluate.

## 5. Two isolated CPU probes on frozen B (step 4; `probe_tsfm_b.py`, user-provided, self-tests pass)

Plugged on the saved forecasts in original units after symmetric averaging. x = the last ≤ 4096 context
points, NaN for gaps and left padding; q = the saved [n, H, 9] quantiles. One frequency per batch. B
applies neither correction itself: its quantiles are unconstrained, and it has no seasonal template.

1. **Value constraints (exploratory).** `probe(x, q)`: variants clip, round and support (both). No network
   call. Report the regressions (configs that get worse).
2. **Seasonal correction (main hypothesis).** `probe(x, q, calendar_lags(freq), predict_median=fn)`.
   fn(z, H) strips each row's leading NaN padding, runs B unchanged on that prefix alone (own normalization,
   `--full-horizon` forward, symmetric averaging, fp32, batch 256) and returns the [n, H] medians. Rows with
   no eligible period keep B's output. Fixed rule of the module (25 % shift, both earlier windows must
   improve); nothing is tuned on GIFT.

Per probe: rel. MASE, rel. WQL, paired ratio vs B, 10-90 coverage, share of modified windows, CPU time,
share of the gain from 10S and the result without 10S. No oracle choosing between variants with the targets.

**Gate (seasonal correction only):**

| Step | Condition |
| --- | --- |
| pilot | seed 0: rel. MASE(probe on B0) ≤ rel. MASE(B0, clean dev) − 0.003 |
| confirmation | seed 1, same rule unchanged: rel. MASE(probe on B1) ≤ rel. MASE(B1, clean dev) − 0.003 |
| otherwise | the correction is rejected. Clip/round results stay exploratory |

The test split is not run, even on success.

## 6. Decision (step 5)

One training experiment is proposed, with a control and a stopping rule, chosen from the evidence of
sections 3 to 5 among the four hypotheses of the request: patch 8 vs 16 (error from lead 1 that depends
on the position in the patch), an explicit seasonal input (diffuse gains from same-phase corrections),
pinball reweighting by predicted width (diffuse weakness, no other signal), multi-origin causal model
(deficit growing with the lead). Cost estimated in L40S-h. The 30 November patch-8 run stopped at step
33,000 of 62,500 and was never evaluated: it counts as neither evidence nor control.
