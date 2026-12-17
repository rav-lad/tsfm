# Cycle 11 — calendar share 25 % (one controlled experiment, conditional confirmation; pre-registered)

Written on 2026-12-10 from commit 57f5728, before any cycle-11 training. Reference unchanged:
ctx2 long (`runs/r09/r09_ctx2_s{0,1}_long/last.pt`). Arm A of cycle 10 is **not** an acquired
improvement (pilot passed, seed-1 confirmation failed). Target (Timestral-5M, used only as a
number): GIFT test rel. MASE 0.705, rel. WQL 0.479. Synthetic-only training, preset `tsfm`
(4,247,904 parameters), architecture unchanged.

## 1. What cycle 10 established (read from results.md / results.json / DECISIONS.md / run.json)

- **C** (`--loss-space affine`, `scripts/cycle10_step3.sh`): same data config
  (`train_r09_ctx2_long.yaml`), same init, same budget as T; only the pinball space changes:
  `sinh(quantiles_model)` against `u = (y − loc) / scale` instead of `asinh(u)`
  (`src/tsfm/training/trainer.py:192`). Pilot: dev 0.7667 / WQL 0.6113 vs T0 0.7639 / 0.6082,
  paired 1.0037 [1.0013, 1.0064] → not promising, stopped.
- **A** (`train_c10_longctx.yaml`): only `sequence.context_lengths` changes, contexts 2049-8192 on
  60 % of episodes instead of 30 %. Pilot dev 0.7560 (−0.0079, promising); seed 1 dev 0.7617 vs T1
  0.7620 (−0.0003 < 0.003) → not retained. Test (reported only) A 0.7664 / 0.7730 vs T 0.7702 / 0.7731.
- **Inference context** (ctx2, dev / test rel. MASE): 2048 s0 0.7681 / 0.7701, s1 0.7649 / 0.7745;
  4096 s0 0.7643 / 0.7703, s1 0.7621 / 0.7744; 8192 s0 0.7660 / 0.7689, s1 0.7626 / 0.7716.
  Rule → c\* = 4096 (dev only; on test it is neutral, paired 1.000).
- **T** (1M more episodes, current recipe) at c\* = 4096: dev 0.7639 / 0.7620 vs ctx2 0.7643 /
  0.7621, test 0.7702 / 0.7731 vs 0.7703 / 0.7744 → the continuation budget alone gives ~nothing.
- **Independent MASE/WQL validation** (`scripts/validate_gluonts.py`, official `gift_eval` Dataset +
  GluonTS 0.15.1): controlled cases and the windows of all 97 configs with a deterministic
  probabilistic forecast → 0 window mismatch, max rel. diff MASE 4.2e-8, WQL 1.2e-7
  (`validation_windows.log`). The third part (saved ctx2 s0 test forecasts) was **not produced**:
  `validation_preds_ctx2_s0_c2048.log` is empty. The evaluator is validated on windows and
  formulas; it is not yet cross-checked on real model forecasts.
- **96 vs 97 configs**: the dev split drops `car_parts/M/short`: after cutting its test region the
  series are too short for a 12-step dev window with ≥ 32 context points (`DEV_MIN_CONTEXT`,
  `gift_eval.load_task`; log line "skipped: no dev window"). Explicit, rule-based exclusion.
- **Pairing check** (done for this plan): every cycle-10 dev csv has the same 96 configs, the same
  `n_instances`, `prediction_length` and same-window Seasonal Naive denominators; every test csv
  the same 97 configs and instances. Paired ratios are therefore over identical configs and windows.

## 2. Priority hypothesis (loss before asinh) is already covered → not repeated

The requested comparison (control: pinball after asinh; variant: same inputs / normalization /
architecture / 9 monotone quantiles, pinball between `u` and `sinh(v̂)`) is exactly arm C. The
implementation was audited on synthetic batches of the training distribution with the checkpoint
both arms start from (`scripts/check_loss_space.py`, 16 batches × 64, `check_loss_space.log`):
targets finite; `sinh(asinh(u)) = u` to 1.8e-7; the decoded forecast equals
`sinh(q_model)·scale + loc` exactly; changing targets at masked positions leaves both losses
unchanged; gradients finite, pre-clip norms ≤ 0.41 (clip 1.0 never active in either space); no
model-space quantile reaches the ±20 clamp; |u| median 0.85, p99 5.8, max 23 (no value dropped or
clipped). The affine loss shifts weight to large-error series as intended (top 1 % of series: 7.0 %
of the loss vs 3.6 %). C ran with 0 skipped steps. The arm is valid, ran once at seed 0 and failed
the pilot gate; repeating it would not change the decision rule's outcome. Note: the pinball
minimiser is the same quantile in any monotone space, so C changes only how errors are weighted
across series and positions — which is the mechanism the hypothesis names.

## 3. The one experiment of this cycle: arm B (calendar share)

**Hypothesis.** The residual gap to the target is concentrated on intraday data with nested cycles,
which the synthetic mix under-represents. Evidence (test, reported only, cycle-10 controls, ratio of
our MASE to Timestral-5M's per config, geometric mean): all 1.093 / 1.097; **5T 1.190 / 1.195,
10T 1.152 / 1.205**, H 1.097 / 1.114, 15T 1.070 / 1.062, D 1.064 / 1.066. The family that produces
nested intraday cycles (`calendar_seasonal`, G8: day 288 + week 2016 steps at 5T, etc.) is 10 % of
episodes, and 12 % of those are 5T → 1.2 % of episodes. B raises it to 25 % (5T: 3 %).
**Why it is new information:** A changed the context-length distribution, C the objective; no
cycle-10 run changed the generator mix. B was pre-registered in cycle 10 as the alternative to A and
never run. It isolates one variable of the synthetic prior.

**Exact change** (`configs/train_c10_cal25.yaml`, resolved config diffed against the control: only
these keys differ): `generator_mix.calendar_seasonal` 0.10 → 0.25, `generator_mix.cauker` 0.50 →
0.35, `stage` label. Everything else (horizon/context distribution, ratio cap 2 in context mode,
augmentations, other generator weights) is inherited from `train_r09_ctx2_long.yaml`.

**Control.** T0 / T1 of cycle 10 are reused: same init checkpoints, same 1M episodes / 15,625
updates, batch 64, lr 3e-4, warmup 200, cosine to 0.1, new optimizer, training seed = checkpoint
seed, `last.pt`, dev/test evaluation `--max-context 4096 --full-horizon --batch-size 256`, same
code (no change in `src/`, `configs/`, `scripts/train.py`, `scripts/eval_gift.py` since f98f9af,
the commit the cycle-10 VM ran). Known difference: T0 was resumed once after a preemption at step
13,000 (from `last.pt` with optimizer, scheduler and data position) — the resume path is the
standard one and is accepted as equivalent. Synthetic draws: same data seed as T, but changing the
mix changes which generator each episode comes from, so the episode streams cannot be identical
between arms.

**Procedure.** `bash scripts/run_cycle10.sh cont c11_B_s{seed} configs/train_c10_cal25.yaml
{seed} runs/r09/r09_ctx2_s{seed}_long/last.pt` (with `RUNS=runs/c11`,
`OUT=reports/research/11_calendar25/gift`), then the same `eval` at 4096. Driver:
`scripts/cycle11.sh`; gate: `scripts/gate_cycle11.py`.

**Decision rules (unchanged from cycle 10, applied mechanically):**
1. *Pilot (seed 0):* B0 is promising if dev rel. MASE ≤ T0 − 0.003 (≤ 0.7609) **and** dev rel.
   WQL ≤ T0's (≤ 0.6082). Otherwise stop: no seed-1 run, no test run, negative result.
2. *Confirmation (seed 1):* B1 dev rel. MASE ≤ T1 − 0.003 (≤ 0.7590). If it fails, B is not
   retained and no test is run for B.
3. *Retention:* only if 2 passes, test both seeds of B; retained if B's test seed-mean rel. MASE is
   below T's (0.7717). Test is used for nothing else; no calibration factor is fitted on it.
4. *Mechanism check (descriptive, not a gate):* paired dev ratio B/T on intraday configs (10S, 5T,
   10T, 15T, H) vs the others; B's hypothesis is supported only if the overall gate passes and the
   gain is larger on intraday configs.

A gain on one seed does not replace the reference. A negative result is reported as a statement
about this mixture change, at this post-training budget, from this checkpoint.

## 4. Budget

Measured in cycle 10 on the same VM type (L40S, 48 vCPU, preemptible): continuation 1,830-1,870
ep/s → ~9 min of training for T-like mixes, dev eval ~2 min, test eval ~4 min, VM setup (rsync,
venv, GIFT download, pytest) ~12 min. Pilot only: ~0.45 L40S-h; full path (pilot, confirmation,
two tests, pull): ~0.85 L40S-h. Cycle-10 ceiling ≈ 4 L40S-h, of which ~2.2 h were used (VM
running 18:18-19:00, 19:25-~20:40, 22:29-22:39 UTC plus a short restart for the pull) → ~1.8 h
left, which covers the full path. One preemptible VM, deleted after the pull.
