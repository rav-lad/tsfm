# Experiment log — research 08 (synthetic generators)

Branch `research/synthetic-generators` (from `main` @ `416792d`). Times in UTC+1.

## 2026-12-07 — audit, literature, implementation (no GPU)

- **Baseline established** from the repository: `tsfm` 0.796 (2 seeds), `tsfm_long` 0.790
  (GIFT test, best.pt, sym, full horizon, ctx 2048). See EXPERIMENT_PLAN.md §1 for the
  best.pt / val_id selection bias found in the audit and the GIFT-test selection history.
- **Nebius state:** no instance, disk or filesystem in the project (nothing billable).
- **Literature:** both papers and official repos read (LITERATURE_REVIEW.md). Tafsut generator
  MIT → vendored at `044ccca`; CauKer has no license → reimplemented from the paper, gaps filled
  from the official code's values.
- **Implementation:** `generators/tafsut.py`, `generators/cauker.py`, `constant` kernel kind in
  `gaussian_process.py` (unused by G3, baseline streams unchanged), composite excludes external
  families unless named, configs `train_gen_e1..e6`, `eval_gift.py --split dev`,
  `scripts/analyze_generators.py`, `scripts/run_research08.sh`.
- **Tests (local CPU, WSL):** full suite 231 passed in 54 s before the CauKer refinements (this also
  ran the suite left unrun since the 2026-11-29 cleanup); generator tests 71 passed after them.
- **Unexpected 1 — CauKer throughput.** With our RFF sampler (T × D Fourier basis), CauKer ran at
  15 series/s at 3,200 points: it would starve the GPU. Fixed with an FFT spectral sampler
  (530 series/s, covariance test against the exact kernel added).
- **Unexpected 2 — CauKer pathologies.** 1.1 % constant contexts (ReLU of a negative node) and
  5.8 % near-duplicates (straight lines). Constant contexts are now redrawn; aligning the DAG and
  kernel counts to the official code brought duplicates to 1.5 %.
- **Data quality** (1,500 series per backend, 4 s on 6 local processes): GENERATOR_COMPARISON.md §4.
  No numerical pathology left in any backend.
- **Not done:** no comparison of feature distributions with GIFT-Eval / FEV-Bench (deliberate).
- User instruction (2026-12-07): use Nebius only when a GPU is needed; CPU work runs locally.

## 2026-12-07 — stage A launched (approved: stage A only, ≈ 3.5 L40S-hours)

- VM `tsfm-r08-a` (gpu-l40s-d, 1 GPU / 48 vCPU, preemptible, spot price), created 16:3x UTC,
  only instance in the project. Queue: `scratchpad/neb/queue_a.txt` (smoke, Seasonal Naive dev,
  E0, E1, E3, E2, E4, E5, E6 at 2M episodes, seed 0); systemd unit resumes the queue after a
  preemption; local watchdog restarts the VM; auto-pull verifies SHA-256 before releasing it.
- **Preempted during setup** (~5 min after creation). The half-installed venv *and* uv's wheel
  cache were corrupted (invalid `WHEEL` metadata): every queue line failed instantly. Repaired by
  stopping the queue, `uv cache clean`, reinstalling, restarting the queue. Lesson: after a
  preemption during installation, rebuild the venv from a clean cache.
- **Bug caught by the smoke run:** Tafsut latent-calendar components raise `ValueError` at
  32-64-point contexts (Tafsut is built for ≥ 1K). Fixed (component redraw, logged; commit
  `106628c`), stress-tested locally on 6,000 episodes (0 errors, 3 fallbacks / 2,000 Tafsut
  episodes), pushed to the VM while E0 (baseline only, unaffected) was training. E1-E6 run with
  the fix. The smoke itself was not rerun; E1 serves as the Tafsut smoke.
- Dev split sanity: Seasonal Naive = 1.000 on 96 configs (one config has no dev window).
- E0 trains at ~2,500 ep/s, data wait ~1 %, GPU ~80 % — same as the previous campaign.
- Prepared for stage C: `scripts/eval_fev.py` (fev 0.10, univariate protocol: covariates ignored,
  multivariate targets per column), smoke-tested locally with Seasonal Naive on 3 tasks;
  `scripts/summarize_research08.py` (breakdowns, paired bootstrap vs E0, training stats).
