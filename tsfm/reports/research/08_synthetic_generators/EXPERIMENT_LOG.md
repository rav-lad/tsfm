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

## Next

Stage A on one preemptible L40S after approval of the compute estimate (≈ 3.5 L40S-hours).

## 2026-12-07 — stage A finished, VM deleted

- All 7 runs completed (31,250 steps each). Two preemptions during training (~18:12 and ~18:40
  UTC): the systemd unit resumed the queue, E5 and E6 resumed from checkpoints.
- Auto-pull: checkpoints, logs and dev CSVs copied, SHA-256 verified ("hashes OK"); then the VM
  was deleted. Nebius check after deletion: 0 instances, 0 disks, 0 filesystems.
- Pulled logs scanned for credentials before commit (none).
- Results (RESULTS.md): **E4 (50 % baseline + 50 % CauKer) 0.802 vs E0 0.838** on dev, ratio
  0.957 [0.941, 0.971], 72/96 configs, all horizons. E1 (Tafsut alone) 1.006, eliminated. E3 = E0.
  H3 (my prediction that CauKer would not help) is refuted.
- Stopped before stage B / C as agreed: awaiting approval.
