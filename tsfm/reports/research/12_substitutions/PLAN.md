# Cycle 12 — two mix substitutions against the reference B (pre-registered)

Written on 2026-12-10 from commit 9dfd897 (branch research/synthetic-generators), before any
cycle-12 training. The historical plan of cycle 11 (7857d33) and its decisions are kept unchanged.
**Reference to beat: B** (cycle 11, `configs/train_c10_cal25.yaml`, `runs/c11/c11_B_s{0,1}/last.pt`,
inference max context 4096): dev rel. MASE 0.7564 / 0.7567, dev rel. WQL 0.6019 / 0.6042, test
0.7660 / 0.7683 (mean 0.7671). Goal unchanged: a ~5M-parameter model (preset `tsfm`, 4,247,904
parameters) trained on synthetic data only, aiming at the scores already set (Timestral-5M:
GIFT test rel. MASE 0.705, rel. WQL 0.479).

## 1. CPU verification before any new GPU computation (done, results below)

Saved model forecasts were re-scored by GluonTS on the official GIFT-Eval windows
(`scripts/validate_gluonts.py preds-multi`, GIFT-Eval venv: gluonts 0.15.1 + official `gift_eval`
`Dataset`; no forecast was regenerated). Sets: B0, B1 (`runs/c11/preds/`, the target of this check)
and the controls T0, T1 (`runs/c10/preds/`), 97 test configs each. Code paths covered for the
first time: real model forecasts (cycle 10 only validated windows and synthetic forecasts), our
MASE scoring the saved `point` while GluonTS scores the 0.5 quantile, crossing quantiles, the
Seasonal-Naive denominator of the aggregate (official `Seasonal_Naive.csv` vs GluonTS's own
`SeasonalNaivePredictor` on the same windows), and the 97-config aggregate itself. Already
validated and reused, not repeated: controlled cases and the 97-config window identity
(`10_cycle_ctx2/validation_windows.log`: 0 mismatches, max rel. diff 4.2e-8 / 1.2e-7).

**Status at launch: partial.** The full pass (97 configs × 4 sets on the local CPU, under `nice`)
was stopped twice by the host's memory-pressure guard (not a script error) after the first 8
configs (m4 yearly / quarterly / monthly / weekly / daily / hourly, electricity 15T short /
medium: the largest ones, 32 config × set comparisons; `validation_preds_c11.log`). On these:
max rel. diff ours vs GluonTS MASE 5.5e-9, WQL 4.1e-8 for B0, B1, T0 and T1; saved `point`
equals `quantiles[..., 4]` exactly; official Seasonal-Naive MASE = GluonTS `SeasonalNaivePredictor`
MASE on all 8 (the official Seasonal-Naive WQL comes from a probabilistic forecast, so it differs
from the point-forecast WQL, as expected; the aggregate uses the official value). No divergence
seen. **The user decided to launch the GPU campaign without waiting for the remaining 89 configs.**
The 97-config check and its aggregate will be completed on CPU afterwards; if it reveals a
divergence, the affected comparisons (controls included) are recomputed before any decision is
final.

Dev cannot be cross-checked the same way: the dev split is ours (windows cut before the official
test region), GluonTS has no reference windows for it; dev uses the same `score` function, whose
formulas are covered by the test check above, and dev forecasts are not saved.

## 2. Arms (exact configurations)

All four arms are continuations of the ctx2 long checkpoint of the same seed with the same
procedure; only `generator_mix` (and the `stage` label) differs. "Others" = trend_seasonal,
complex_periodic, gaussian_process, autoregressive, regime_sde, events_counts, composite
(T weights 0.05 / 0.05 / 0.04 / 0.065 / 0.10 / 0.045 / 0.05 = 0.40).

| arm | config | calendar | CauKer | others | others scaling | status |
|---|---|---:|---:|---:|---|---|
| T | `configs/train_r09_ctx2_long.yaml` | 0.10 | 0.50 | 0.40 | × 1 | existing (cycle 10) |
| B | `configs/train_c10_cal25.yaml` | 0.25 | 0.35 | 0.40 | × 1 | existing (cycle 11), reference |
| D | `configs/train_c12_D.yaml` | 0.25 | 0.50 | 0.25 | × 25/40 | new |
| E | `configs/train_c12_E.yaml` | 0.10 | 0.35 | 0.55 | × 55/40 | new |

Sampler check (`scripts/check_mix_c12.py`, `mix_check.log` / `mix_check.json`): for each arm the
resolved config differs from T only in the keys above; `effective_mix` drops nothing and
renormalizes nothing (weights sum to 1); multivariate episodes 0; every "other" generator keeps
its T share of the "others" group (max deviation 2.8e-17). Families actually drawn for the
1,000,000 training sample ids (replaying the sampler's FAMILY stream): T 0.1004 / 0.5000 / 0.3996,
B 0.2501 / 0.3503 / 0.3996, D 0.2499 / 0.5000 / 0.2501, E 0.0998 / 0.3503 / 0.5499 (calendar /
CauKer / others); every family within 0.0005 of its configured probability. The four arms draw
the family of sample *i* from the same uniform number, the context / horizon lengths of sample
*i* from a stream that does not depend on the family, so they are coupled: an episode changes
generator only where the cumulative thresholds of the two mixes differ. The `composite`
generator composes the same base generators in every arm (its inner `component_mix` does not
depend on `generator_mix`).

Geometry: B = D + E − T in mix space (calendar .25 = .25 + .10 − .10, CauKer .35 = .50 + .35 −
.50, others .40 = .25 + .55 − .40), so the four arms form a 2 × 2 design and the interaction
log B − log D − log E + log T (per config, geometric mean) is reported, descriptively.

Interpretation fixed in advance (substitution effects, never an absolute effect of calendar
independent of the rest of the mix):
- D vs T: others → calendar, CauKer fixed at 50 %.
- E vs T: CauKer → others, calendar fixed at 10 %.
- B vs E: others → calendar, CauKer fixed at 35 %.
- B vs D: CauKer → others, calendar fixed at 25 %.
- (B vs T, cycle 11: CauKer → calendar, others fixed at 40 %.)

## 3. Same starting point and same procedure (compatibility, `compat.log`)

`scripts/check_compat_c12.py` compares the stored `run.json` of T0 / T1 / B0 / B1: between arms of
a seed only `generator_mix`, `stage`, the data-config path / hash and `run_dir` differ; between
seeds only `seed`, `init_from`, `run_dir`. Shared: 1,000,000 episodes, 15,625 updates, batch 64,
lr 3e-4, warmup 200, cosine to 0.1 × lr, weight decay 0.1, clip 1.0, new optimizer (no optimizer
or scheduler state taken from the init), loss in model space, series reduction, torch
2.15.0+cu132, 4,247,904 parameters. D and E start from the **same** init checkpoints as T and B —
`runs/r09/r09_ctx2_s0_long/last.pt` (sha256 fec6dbaf…6723bc2) and `runs/r09/r09_ctx2_s1_long/last.pt`
(dc64a60a…789867ac), checked again on the VM before the queue — not from B's post-trained
checkpoint. Training seed = checkpoint seed. Code: no change in `src/`, `scripts/train.py`,
`scripts/eval_gift.py` or the inherited configs since f98f9af (cycle-10 VM); `run_cycle10.sh` only
gained the RUNS / OUT overrides used by cycle 11. Evaluation identical: `--max-context 4096
--full-horizon --batch-size 256`, symmetric averaging on, dev windows of cycle 10 (96 configs,
`car_parts/M/short` has no dev window), test 97 configs with forecasts saved. T and B are reused
without retraining.

Driver: `scripts/cycle12.sh` → `scripts/run_cycle10.sh cont c12_{V}_s{s} configs/train_c12_{V}.yaml
{s} runs/r09/r09_ctx2_s{s}_long/last.pt` and `eval … dev|test 4096` with `RUNS=runs/c12`,
`OUT=reports/research/12_substitutions/gift`; gate `scripts/gate_cycle12.py`; summary
`scripts/summarize_cycle12.py`.

## 4. Campaign

1. D0 and E0 (seed 0), dev evaluation of both.
2. Pilot gate against B0 → at most one selected variant V.
3. V1 (seed 1) and its dev evaluation, only if a variant was selected.
4. Confirmation gate against B1.
5. Test of V0 and V1 only if confirmed **and** if the budget guard of §6 allows it; retention gate
   against B's test seed mean. Otherwise the test is reported as pending, with its cost.
No test run for a non-confirmed variant; no seed-1 run for the variant not selected.

## 5. Decision rules (fixed now; cycle-10 / 11 rules with B as the reference)

1. *Pilot (seed 0, dev).* A variant is promising if its dev rel. MASE ≤ B0 − 0.003 (≤ 0.7534)
   **and** its dev rel. WQL ≤ B0's (≤ 0.6019).
2. *Selection / tie-break.* Among promising variants, the lowest seed-0 dev rel. MASE; if D and E
   differ by less than 0.0005, the lowest seed-0 dev rel. WQL; if that also differs by less than
   0.0005, the lowest paired dev MASE ratio to B0. If none is promising: **B is kept and the cycle
   ends** (no seed-1 run, no test).
3. *Confirmation (seed 1, dev).* V1 dev rel. MASE ≤ B1 − 0.003 (≤ 0.7537). Otherwise V is not
   retained, no test is run, B is kept.
4. *Retention (test, both seeds).* V replaces B only if its test seed-mean rel. MASE is below B's
   (0.7671). The test is used for nothing else; no calibration is fitted on it; no per-dataset
   recipe is selected.
5. *Status of the substitution comparisons.* D/T, E/T, B/E, B/D at seed 0 (dev) are exploratory.
   A comparison becomes confirmed only if it is replicated on seed 1 (same sign, |Δ| ≥ 0.003 on
   dev), which this budget allows for at most one variant.
6. A gain does not have to appear on 5T / 10T to count as an overall improvement.

Reported separately (descriptive, not gates): improvement vs B; what D/T, E/T, B/E, B/D and the
interaction say; seed differences; short / medium / long; frequency and domain; whether gains stay
concentrated on bizitobs (10S) / Web-CloudOps; whether B's test regressions (`m4_hourly/H/short`,
`us_births/M/short`, Healthcare, monthly configs) are visible on dev and move with D / E.

## 6. Budget

**Exact count (Nebius audit trail, `budget_ledger.md`):** cycle 10 150.9 min (2.516 L40S-h,
four running intervals including preemptions), cycle 11 39.6 min (0.660 L40S-h), together 3.175
of the 4 authorized L40S-h → **49.5 min left**. Billed time is counted from the create / start
request to the end of the stop / delete, i.e. setup, training, evaluations and pull included.

**Cost model (measured on cycle 11, same VM type and code):** create → queue start 4.0 min (uv
venv, GIFT download, pytest 83 s); one 1M-episode continuation 9.3 min (1,880 ep/s); dev eval
~2.0 min (104 s); test eval ~4.3 min (247 s); queue end → VM deleted 5.1 min (pull, sha256,
delete; watcher now polls every 60 s instead of 180 s).

| path | VM minutes | L40S-h | cumulative |
|---|---:|---:|---:|
| pilot only (D0, E0, 2 dev, no variant promising) | ≈ 32 | 0.53 | 3.71 |
| pilot + seed 1 of V (3 runs, 3 dev) | ≈ 43 | 0.72 | 3.89 |
| full path (+ test of V0 and V1) | ≈ 52 | 0.86 | **4.04 (> 4)** |

The three trainings alone are 27.9 min (≈ 26.4 min announced; 9.3 vs 8.8 min each because of
start-up and checkpointing). Pilot and confirmation fit with ~6 min of margin; **the test of a
confirmed variant does not fit**. Hence, decided now:
- The VM gets an absolute deadline of creation + 49 min (`runs/DEADLINE`; `boot.sh` powers off at
  it, also after a preemption restart). The local watcher stops the queue at creation + 43 min at
  the latest, pulls whatever exists (sha256-verified) and deletes the VM.
- `scripts/cycle12.sh` runs the two test evaluations only if ≥ 15 min remain before the deadline.
  Otherwise it writes `TEST_PENDING`: the variant is then "confirmed on dev, test pending", B stays
  the reference, and the extra compute needed is reported: one VM for the two test evaluations of
  V = setup 4.0 + 2 × 4.3 + pull/delete ~4 ≈ **17 min ≈ 0.28 L40S-h**.
- A preemption consumes budget (restart + resumed work); if the cap is reached first, the cycle is
  closed with whatever finished, and the missing steps are reported with their cost.

**Amendment (2026-12-10, before launch, no cycle-12 result known):** the user accepted that the
full path may exceed the 4 L40S-h slightly ("c'est pas grave si ça tient pas"). The VM deadline
becomes creation + **60 min** (cumulative ≤ 4.17 L40S-h), the watcher cut creation + 54 min; the
15-min test guard is kept against this deadline, so the full path (≈ 52 min) can run without a
preemption. Decision rules are unchanged.
