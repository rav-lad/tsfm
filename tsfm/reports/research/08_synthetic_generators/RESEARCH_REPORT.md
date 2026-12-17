# Research report — can a better synthetic distribution improve a 4M forecaster?

Status (2026-12-08): stages A, B and C done. Numbers and tables: RESULTS.md; protocol and
pre-registered rules: EXPERIMENT_PLAN.md; chronology and incidents: EXPERIMENT_LOG.md.

## Question

The `tsfm` model (4.25M parameters) is trained only on synthetic data. With the model and the
inference fixed, can a different synthetic prior lower GIFT-Eval rel. MASE? Two published
generators were reimplemented and mixed with our baseline prior: Tafsut and CauKer (SCM over
KernelSynth-style composed GPs, plus mean functions).

## Answer

**Yes, modestly.** Replacing half of the baseline episodes with CauKer series (E4) improves the
fully trained model (4M episodes + long post-training, `tsfm_long` recipe):

| | GIFT test rel. MASE, seed 0 / 1 | mean | rel. WQL mean |
|---|---|---:|---:|
| E0 baseline long | 0.789 / 0.787 | 0.788 | 0.550 |
| E4 base + CauKer long | **0.774** / 0.781 | **0.778** | **0.540** |

−0.0105 on test and −0.0095 on dev, with the same sign. That meets the pre-registered bar (≥ 0.010
and the same sign on dev), but only at the margin. Both E4 seeds beat both E0 seeds on both splits.
E4 long seed 0 (0.774) is the best GIFT test score of the project; E0 long reproduces the reference
`tsfm_long` (0.790), so the comparison is sound.

## What does not work

- **Tafsut** alone is far worse (dev 1.006 vs 0.838) and adds nothing in a mix (E3 = E0). The
  audit found no implementation fault: its distribution is the problem, not the code.
- **CauKer alone** ≈ baseline (0.844); its value is in the mix.
- **Three-way mixes** are not better than the best pair.

## Why CauKer helps (stage B ablations, 2 seeds)

- The **causal graph and nonlinear activations are irrelevant**: removing either changes nothing.
- **Kernel composition** (sums and products of kernels) matters: +0.011 without it.
- **A trend / non-stationary component** is needed, from either the mean functions or the SCM: one
  of the two is enough, removing both costs +0.010.
- **It is the kernel bank, not "more smooth series"**: our own GP generator in the same 50 % slot
  is worse than the baseline alone (0.851 vs 0.828).
- **Share**: 10, 25, 50 and 75 % CauKer give the same dev score (one seed).

In short, the gain comes from a composed-kernel KernelSynth bank with a trend component, i.e. a
much simpler generator than full CauKer.

## Limits

- **Small effect**: the test gain (−0.011) is about the size of the seed spread at 2M (up to 0.02).
  It shrinks with training: −0.022 at 2M (dev) and −0.011 after long post-training (test).
- **GIFT only**: FEV-Bench was run for E0 long seed 0 only (rel. MASE 0.796) and stopped on
  request, so there is no independent second benchmark for the comparison.
- **Not uniform**: Healthcare, Econ/Fin, Energy, monthly and quarterly data gain; 10-second data
  loses (0.83–0.85 vs 0.80).
- **Two seeds**: the earlier prior choices were made on GIFT test, so the test split is not fully
  clean. The stage C configs were frozen before any test result was seen.

## Cost

Stage A ≈ 2.2 L40S-h; stages B + C ≈ 13.5 L40S-h, against a 10.5 h ceiling. About 3 h were lost to
a DataLoader hang (now guarded) and about 1.7 h to an idle VM at the end of the queue.

## Recommendation

Adopt the E4 prior (50 % baseline + 50 % CauKer) for the next base model. Next steps, if wanted:
a simplified CauKer (KernelSynth with composition + mean functions, no SCM) at 10–25 %, which the
ablations suggest is enough, and FEV-Bench for E4 to confirm the gain outside GIFT.

Documents: LITERATURE_REVIEW.md · GENERATOR_COMPARISON.md · EXPERIMENT_PLAN.md ·
EXPERIMENT_LOG.md · RESULTS.md · `data_quality/` · `gift/` · `fev/`.
