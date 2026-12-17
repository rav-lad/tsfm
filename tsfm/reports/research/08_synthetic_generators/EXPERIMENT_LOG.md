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

## 2026-12-07 — stages B + C launched (approved, ceiling ≈ 10.5 L40S-h)

- Pre-registered addendum (EXPERIMENT_PLAN §7) committed before any run (`db7bced`).
- VM `tsfm-r08-b` (same recipe), queue started 19:06 UTC: e0_s1, e4_s1, six component ablations,
  three mixtures, then the frozen stage C runs (E0, E4 × seeds 0, 1, 4M + long post-training).
- **Preemption audit (stage A):** resume restores weights, optimizer, scheduler and step; the loader
  restarts at batch `step` and episodes are a deterministic function of their index, so exposure is
  identical; the model has no dropout. Empirically the replayed steps reproduce the original losses
  and LR to the logged precision (E5 steps 8,050-9,000: max |Δ loss| 0.0004). Comparability intact.
- **Training seed = initialization only**: the data stream is fixed by the data config's seed, so
  seed-0 runs of different configs share their initialization (paired design).
- **Seed noise is larger than assumed:** E0 0.838 / 0.818, E4 0.802 / 0.809 (dev, 2M). E4 − E0:
  −0.036 (seed 0), −0.009 (seed 1), mean −0.022. With a ~0.02 seed spread, single-seed ablation
  differences < 0.02 cannot be resolved → following the budget priority (seeds > B2 > B1 > third
  config), a seed-1 run is added for each of the six component ablations (`queue_c`, after the
  frozen stage C runs).
- **Tafsut audit (CPU, training path, 3,000 episodes):** component frequencies match the preset
  weights, 0 % constant contexts, 1.9 % trivial futures, normalized target scale like the baseline's,
  NaN filling ≈ 0 %, fallbacks 0.23 %. The context/horizon window misalignment (record generated with
  C = L, episode origin shifted by up to the slack) has no measurable effect (zero-slack rerun:
  identical statistics). No implementation fault found; see RESULTS for the distributional reading.
- **FEV-Bench protocol check:** our Seasonal Naive (univariate protocol, local CPU, 834 s) equals the
  official Seasonal Naive MASE on 86 / 100 tasks (median ratio 1.000); 14 tasks differ (missing
  values / short histories handled differently from statsforecast). Model scores are reported
  relative to our Seasonal Naive on identical windows.

## 2026-12-08 — stages B + C finished, VM deleted

- Queue complete: 6 component ablations × 2 seeds, 3 mixture shares, E0 / E4 × seeds 0, 1 at 4M +
  long post-training (GIFT dev + test). Results in RESULTS.md.
- Incidents: `b_ks` (seed 0) hung 3 h on a lost DataLoader batch before the RemoveIPC fix and the
  stall guard (`run_research08.sh`, committed now); an overnight preemption left the VM stopped
  00:11-11:25 UTC; four more preemptions on 2026-12-08, all resumed from checkpoints (resume is
  exact, see the stage A audit). My end-of-queue watcher checked "busy" with `pgrep -f` inside the
  SSH command, which matched itself: the VM idled ≈ 1.7 h waiting for the optional `queue_d`
  before I noticed. Total ≈ 13.5 L40S-h vs the 10.5 h ceiling.
- Pull: `runs/r08/` (all checkpoints), GIFT CSVs, queue logs (`vm_logs/r08-b-*`); SHA-256 of all
  `.pt` verified ("hashes OK"); VM and its disk deleted (0 instances, 0 disks).
- **Primary result**: long models, GIFT test, 2-seed mean: E4 0.778 vs E0 0.788 (−0.0105; dev
  −0.0095, same sign) → E4 better by the pre-registered rule, at the margin. E4 long seed 0 = 0.774,
  best of the project. E0 long reproduces `tsfm_long` (0.789 / 0.787 vs 0.790).
- **Ablations**: SCM and nonlinearities irrelevant; means and SCM substitutes (both removed:
  +0.010); kernel composition matters (+0.011); our own GP generator in CauKer's slot is worse than
  the baseline (0.851 vs 0.828). Share 10-75 % flat (seed 0).
- FEV-Bench: c_e0_s0_long only (rel. MASE 0.796, rel. WQL 0.633, 100 tasks, 50 min local CPU); the other three long models were stopped on request, so there is no E0 / E4 comparison on FEV.
