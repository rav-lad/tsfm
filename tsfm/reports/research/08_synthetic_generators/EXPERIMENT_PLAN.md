# Experiment plan (pre-registered 2026-12-07, before any training)

**Question:** can zero-shot forecasting improve by changing *only* the synthetic training
distribution, with the 4.25M `tsfm` model fixed?

## 1. Baseline, as established from the repository

| model | recipe | GIFT rel. MASE (test, sym, full horizon, ctx 2048) | rel. WQL |
|---|---|---:|---:|
| `tsfm` (N3) | train_v6, 4M episodes | 0.796 / 0.796 (2 seeds) | 0.556 |
| `tsfm_long` | + train_long post-training, 1M episodes, lr 3e-4 | 0.790 (0.792 / 0.788) | 0.552 |
| retrained controls (06b) | same as tsfm_long | 0.787 / 0.793 | — |

Caveats found in the audit:
- These scores use `best.pt`, selected on `val_id`, a synthetic suite drawn from the *baseline*
  generator. Applied to new generators this would bias selection towards the baseline, so this
  study compares **`last.pt`** everywhere (the cosine schedule ends at 0.1× lr, so last ≈ best for
  the baseline; to be checked on E0).
- The baseline prior was itself built over ~10 iterations of decisions taken **on GIFT-Eval test**
  (train_v0 → v6, N1-N4, G9-G13). The baseline therefore enjoys a selection advantage on GIFT test
  that new generators do not have. This is one reason screening uses a dev split.
- Run-to-run noise: seed spread 0.001 for N3 but up to 0.012 when the mixture changes (G12).

## 2. Hypotheses (to falsify)

| id | hypothesis | prediction (written before running) | falsified if |
|---|---|---|---|
| H1 | Replacing our generator by Tafsut (E1) improves GIFT | **No**: E1 ≥ E0 + 0.01 on dev. Tafsut's preset is a 2nd-stage "counts and artifacts" mixture for a 100M model; it is weak on persistent trends that our baseline needed for level anchoring | E1 ≤ E0 − 0.01 (dev, then test) |
| H2 | Mixing complementary generators beats replacing (E3 < min(E0, E1)) | Weakly yes for E3 (Tafsut adds artifacts, intermittency, long memory, breaks we lack), but our record (G9-G13 at 10 % each all cost med/long) predicts dilution costs | E3 ≥ E0 on dev and test |
| H3 | CauKer's causal / nonlinear structure helps forecasting | **No** as a replacement (E2 ≫ E0); at most neutral in a mix (E4 ≈ E0). Pointwise nonlinear mixing of GP paths has no temporal mechanism a forecaster can exploit beyond the GP itself | E4 ≤ E0 − 0.01 |
| H4 | Gains come from specific temporal structures, not diversity per se | If E3 or E4 helps, the gain concentrates on configs / frequencies whose structure the added generator covers (e.g. intermittent, 5T/10S, high-frequency), and component ablations localize it | gains spread uniformly and no component ablation localizes them |
| H5 | More diversity is not better: E6 (all three) ≤ best pair | E6 is not better than the best of E3 / E4 | E6 < min(E3, E4) − 0.01 |
| H6 | Generator cost does not change wall-clock efficiency here | all backends > 250 series/s/process → training throughput within 5 % of E0 | data-wait > 5 % or ep/s < 0.95 × E0 |
| H7 | A compact model prefers a narrower, more predictable distribution than a 100M model | tested indirectly: if Tafsut helps only in a mix and hurts alone, consistent; not tested with a larger model (out of scope: model size fixed) | — |

## 3. Protocol

**Fixed across all runs:** model preset `tsfm` (4,247,904 params), pinball loss averaged per series,
AdamW lr 1e-3, warmup 500, cosine to 0.1×, weight decay 0.1, clip 1.0, batch 64, fp32, context /
horizon distribution of train_v6, augmentations and missingness of train_v6, seed of the data
stream (`20261107`), training seed 0 unless stated. Only `generator_mix` (and generator switches in
stage B) change. Every run starts from random initialization.

**Development metric (screening, ablations): GIFT-Eval dev split.** `eval_gift.py --split dev`:
for each of the 97 configs, each series is cut before its test region, then up to 5 windows are
taken at the end of what remains (M4: 1). No test label is ever seen; same series, earlier time.
Metric: geometric mean over configs of MASE / Seasonal-Naive MASE on the same windows (rel. MASE),
and the same for WQL. Inference: symmetric averaging, full horizon, context 2048 (the reported
setting). Model: `last.pt`.

Why not a synthetic dev set: any synthetic suite is drawn from some generator and favours the
models trained on it, so it cannot arbitrate between generators. Why not GIFT test: it is the
final held-out benchmark (and the baseline was already selected on it).

**Final metric: GIFT-Eval test** (97 configs, official protocol, comparable to 0.790 / 0.796), only
in stage C, and **FEV-Bench** as the independent second benchmark if the evaluation can be set up
on the VM (`fev` package; not yet implemented — reported as not run otherwise).

**Decision rules (stage A → B → C):**
- Stage A uses 2M episodes (a complete, shorter cosine schedule), seed 0.
- Eliminate a candidate if dev rel. MASE > E0(dev) + 0.02.
- Promote to stage C if dev rel. MASE ≤ E0(dev) + 0.005, or if it is the best non-baseline
  candidate (so at least one challenger is fully trained).
- Stage C: 4M episodes + long post-training (as tsfm_long), seeds 0 and 1, E0 retrained the same
  way. A generator is called better only if the 2-seed mean improves GIFT test rel. MASE by
  ≥ 0.010 **and** the dev split agrees in sign. Smaller differences are reported as neutral.
- No GIFT test result feeds back into a choice of configuration.

## 4. Stages

**A — screening (2M episodes, seed 0):** E0 baseline, E1 Tafsut, E2 CauKer, E3 50/50
baseline+Tafsut, E4 50/50 baseline+CauKer, E5 50/50 Tafsut+CauKer, E6 thirds. Order: E0, E1, E3,
E2, E4, E5, E6 (most informative first). Also logged: training loss, ep/s, data wait.

**B — controlled ablations (2M episodes, seed 0), only for generators that survive A:**
- Tafsut: drop one group at a time inside the mix — canonical laws, intermittent counts, regular
  recurrence, structural components (13); and the share of Tafsut in a baseline mix (25 / 50 / 75 %).
- CauKer: Mean + KernelSynth only (`use_scm: false`), no mean (`use_mean: false`), no kernel
  composition (`composition: false`), linear SCM only (`activations: [linear]`), SCM output only
  (`output: non_root`), no parent standardization (as the official code).
- Diversity vs predictability: correlate dev gains per config with the feature profile of the
  added generator (data_quality features), and test a "predictable" subset of the winner
  (e.g. Tafsut without the observation-artifact components).

**C — full training:** best 1-2 configurations + E0, 4M + long post-training, seeds 0 and 1,
GIFT dev + test (+ FEV if available). Continued pretraining from tsfm_long is allowed only as a
separately reported extra.

## 5. Compute budget (one preemptible L40S VM at a time)

Measured on the previous campaign: 4M episodes ≈ 26 min at ~2,600 ep/s; a GIFT run ≈ 10 min.

| stage | runs | L40S-hours (estimate) |
|---|---|---:|
| setup + smoke (rsync, venv, data, tests, 2k-step smoke per backend) | — | 0.5 |
| A | 7 × (13 min train + ~10 min dev eval) | 3 |
| B | ~8-10 ablations × 23 min | 3.5 |
| C | 3 configs × 2 seeds × (26 + 7 min train + 4 evals) | 7 |
| **total** | | **≈ 14** |

Stage A needs ~3.5 L40S-hours. Each stage is approved before it starts, and the VM is deleted
between stages once its artifacts are pulled and checked (SHA-256).

## 6. Reproducibility

Every run records: git commit, config file (resolved config hash in `run.json`), training seed,
data seed, episodes, wall-clock, ep/s, GPU-hours, and the dev / test CSVs (one row per config) under
`gift/`. Generator versions: Tafsut `044ccca` (vendored), CauKer `cauker.py` v0.1.0.

## 7. Addendum (2026-12-07, written after stage A, before any stage B run)

Approved: stages B + C, ceiling ≈ 10.5 L40S-hours. Stage A showed E4 (50 % baseline + 50 % CauKer)
at 0.802 vs E0 0.838 (dev). Stage B is now targeted on *why* E4 helps. Tafsut training is
deprioritized (its pipeline is audited on CPU instead).

**B1 — mixture share** (2M, seed 0, dev): CauKer 10 / 25 / 75 % (`train_gen_m{10,25,75}_base_cauker`);
50 % = E4 (reused, identical config).

**B2 — CauKer components** (2M, seed 0, dev, all at the 50 % share of E4, one switch each):

| run | switch | question |
|---|---|---|
| `b_noscm` | `use_scm: false` (means + composed GP roots only) | does the causal graph / nonlinear mixing matter? |
| `b_ks` | `use_scm: false, use_mean: false` (pure KernelSynth) | is the kernel bank alone enough? (with `b_noscm`, `b_nomean`, E4: 2 × 2 SCM × mean interaction) |
| `b_nomean` | `use_mean: false` | do linear / exponential / spike mean functions (trends) matter? |
| `b_nocomp` | `composition: false` (one kernel per root) | do sums / products of kernels matter? |
| `b_linear` | `activations: [linear]` | do the nonlinear transformations matter, beyond linear mixing? |
| `b_gp` | 50 % to our own G3 GP generator instead of CauKer | is it "more GP-like smooth series" or CauKer's specific kernel bank? |

**B3 — seeds:** seed 1 for E0 and E4 at 2M. Seed spread s = |E(seed 0) − E(seed 1)| per config;
reported next to the config-bootstrap interval (two different sources of uncertainty).

**Interpretation rules.** A component *contributes* if removing it costs ≥ max(0.010, measured
seed spread) dev rel. MASE vs E4; smaller differences are "not resolved". Every effect is also
reported by term, frequency and domain.

**Freeze rule for stage C (fixed now).** Stage C trains E0 and E4. A third configuration (the best
B1 / B2 run) is added only if its dev rel. MASE ≤ E4 − 0.010 at seed 0 **and** a seed-1 run keeps
its 2-seed mean ≤ E4's 2-seed mean − 0.005. Configurations are frozen before any GIFT test or
FEV-Bench result exists; no test result feeds back into a choice.

**Stage C.** E0, E4 (+ third): 4M episodes + long post-training (1M episodes, contexts up to 8192,
lr 3e-4, warmup 200: the `tsfm_long` recipe; E4 uses `train_gen_e4_base_cauker_long.yaml`), seeds 0
and 1. GIFT dev + test for the base and long models; primary result = long model, GIFT test,
2-seed mean, called better only with ≥ 0.010 and the same sign on dev. FEV-Bench on the long
models, univariate protocol (no covariates), inference on local CPU (no GPU needed).

**Budget order** (if the ceiling binds): seeds of E0/E4 > B2 > B1 > stage C third config.
