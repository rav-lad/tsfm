# Cycle 13 — decision log (in order, each written before the results it governs)

1. **2026-12-10 — GluonTS check, bounded memory.** A new `validate_gluonts.py stream` mode:
   - one worker process per config, one (config, set) pair at a time;
   - npz members streamed to a temporary memory-mapped .npy;
   - forecasts generated one by one and consumed by GluonTS's own `evaluate_forecasts`, batch size configurable;
   - resumable JSON per pair;
   - counts and ids checked.

   Batch-size invariance verified on restaurant/D/short and bitbrains_rnd/H/short, both with NaN labels (spread ≤ 9e-8). Peak worker RSS 0.68 GB.

   Result: **61 of 97 configs** complete, no divergence (MASE ≤ 4.6e-8, WQL ≤ 1.2e-7, Seasonal-Naive denominator ≤ 3.6e-9, no instance problem).

   Then Claude Code stopped the drivers on *host* memory pressure. vmmemWSL held 13 GB that Linux no longer used, and the same mechanism most likely explains the two stops of cycle 12. Not restarted without the user's request: the remaining 36 configs and the 97-config aggregate are pending (resume command in GLUONTS.md). No earlier conclusion is changed.
2. **Diagnostic (DIAGNOSTIC.md).**
   - **10S carries most of B's gain over T:** 83 % / 64 % of the dev gap (seeds 0 / 1). The other 90 configs move by 0.2 / 0.5 %.
   - **Longer history is not the limit:** 8192 vs 4096 is neutral on dev.
   - **The real cycle counts and acf values lie inside the synthetic distributions.** The one exception is bizitobs 10S, more regular than 80 % of synthetic 10S.
   - **No general calendar gap is supported.** The 10S frequency is a component modelled after bizitobs, and its share of training goes from 0.55 % (T) to 1.39 % (B).
3. **One hypothesis, one change (PLAN.md §3).** H13: the gain is carried by calendar's 10S component. Arm N (`configs/train_c13_N.yaml`) is B without 10S in the calendar generator, a config-only change.
   - Verified on the replay: family draw identical, 10S share 0, only calendar and calendar-inside-composite episodes change.
   - A unit test was added; 53 generator tests pass.
   - B is a valid control as-is (`compat.log`).
4. **Rules fixed before any GPU run** (PLAN.md §5, `scripts/gate_cycle13.py`, dry-run on stand-in files): classification thresholds 1.0443 / 1.0222 on the two-seed 10S ratio; replacement only with the 0.003 margin on both seeds plus test.
5. **Budget.**
   - 3.648 of 4 L40S-h used; 0.352 h left.
   - No other authorization is documented; the cycle-12 overrun acceptance is not carried over.
   - Only the pilot fits (≈ 0.29 h), and it cannot classify alone. The recommended path, pilot + seed 1, needs ≈ 0.48 h, i.e. +0.125 L40S-h beyond the 4.
   - **No GPU launched**, as asked. Launch commands are ready (PLAN.md §7, `scripts/nebius/`).
6. **Budget authorization (user, before launch): "oui j'autorise"** → path P2 (pilot N0 + seed 1 N1,
   no test), total ≤ 4.125 L40S-h → VM cap 28 min, watcher cut 26 min, pytest run locally (254
   passed) instead of on the VM. Rules unchanged (PLAN.md amendment).
7. **Preemption at creation (19:43 UTC).** The create operation was aborted by a preemption; the VM
   was restarted at 19:47 (budget clock still counted from the 19:43 create request, cap unchanged).
   Budget guard added to `scripts/cycle13.sh` before the queue started (no result known): N1 runs only
   if >= 14 min remain before runs/DEADLINE; otherwise seed 1 is reported pending. Rules unchanged.
8. **Pilot N0 result (20:00 UTC).**
   - Dev MASE 0.7686, worse than T0 by more than 0.003, so the pre-registered stop fired.
   - Cause: the 10S medium/long configs only (N0/B0 1.34). The 90 other configs come out at 0.998, so the run is not broken.
   - Indicative classification: "10S-carried"; seed 1 not run (pilot stop, and the budget guard).
   - B stays the reference, and the calendar lever is closed as dataset-specific coverage (indicative, one seed).
   - VM deleted at 20:03:49; cumulative budget 3.993 L40S-h.
9. **User decision (2026-12-10, after the pilot):**
   - B stays the reference;
   - N1 is not run;
   - no new VM at this step;
   - finish the CPU validation, then prepare a variant aimed at a further gain.
10. **N0 close-out** (results.md, "Corrected interpretation"):
    - B's gain is a two-seed result; its 10S explanation is a one-seed ablation (indicative); no detectable difference elsewhere.
    - The "run suspect" stop is kept in the log, but a localized degradation after removing a component is an ablation result, not evidence of a defective run.
    - Existing init results show that N0 falls 17 % below its own start on 10S. The larger part of the gap is lost initial skill (no re-exposure), not only B's gain left unacquired.
11. **GluonTS resume.**
    - **Memory pressure identified first:** the host had 15.8 GB free of 31.9, with foreign applications present that were not touched. WSL had just restarted (0.8 GB used). There is no `.wslconfig`, so WSL keeps its file cache.
    - **No `wsl --shutdown`.** Instead:
      - one driver, one worker (config) at a time, batch 50;
      - per-pair cache release (`posix_fadvise DONTNEED`) of the npz, the temporary .npy and the arrow files;
      - a host free-memory guard (≥ 6 GB before each config);
      - finished pairs reused across batch sizes (`TSFM_REUSE_ANY_BATCH=1`, justified by the batch-invariance check).
11b. **Variant M chosen** (PLAN_M.md §1–3):
    - one mechanism, slow drift of the primary-cycle shape, intraday non-10S, p = 0.5;
    - justified by the measured decay of cycle-to-cycle correlation (real 26 % vs B 10 %), not by frequency names;
    - weekly structure checked and not a gap; 10S preserved.
    - B's stream is bit-identical with the new code; B is the control as-is.
12. **Rules and costs for M fixed before any result** (PLAN_M.md §5–6, `scripts/gate_cycle13M.py` dry-run, `scripts/cycle13M.sh`).
    - The remaining authorized 0.132 h (7.9 min) cannot fund even the pilot (16 min).
    - A new authorization is needed: (a) 4.326, (b) 4.510 or (c) 4.660 L40S-h ceiling; recommended (c).
    - Not launched.
13. **GluonTS check complete (2026-12-10, 22:49):** 97/97 configs, 485 pairs.
    - **Agreement:** max rel. diff MASE 4.6e-8, WQL 1.2e-7; Seasonal-Naive denominator ≤ 3.6e-9; instance / id problems: none.
    - **Published test scores of B0, B1, T0 and T1 confirmed** at 4 digits.
    - **Memory:** peak worker RSS 0.68 GB.
    - **The resume was interrupted once (22:06, during loop_seattle/5T/short).** A foreign WSL workload (uid 2000, `localds` cgroups capped at 13 GB, OOM-killed at 21:57 and 22:08) took vmmemWSL to 13 GB and the host to 1.7 GB free, and my watchdog stopped our processes. The foreign workload was not touched.
    - **Then:** one WSL worker per config, started only with ≥ 6 GB free on the host. No wait was needed, and loop_seattle ran at < 0.5 GB.
    - The in-driver host probe failed mid-run (WSL interop to powershell.exe broke) and was replaced by the Windows-side loop.
14. **Arm M authorized: option (c), ≤ 40 VM min, ceiling 4.660 L40S-h.** Criteria aligned before launch (PLAN_M.md amendment, gate dry-run, no M result known):
    - **pilot:** MASE ≤ B0 − 0.003 (0.753375) and WQL ≤ B0 (0.601883); on failure, stop and keep B;
    - **confirmation:** M1 MASE ≤ B1 − 0.003 (0.753739) and WQL ≤ B1 (0.604219);
    - **test:** mean MASE < 0.767116 and mean WQL ≤ 0.536648.

    VM power-off at 38 min, watcher cut at 36 min.
15. **Arm M pilot (22:18 UTC): M0 dev 0.759297 / 0.602894 vs thresholds 0.753375 / 0.601883 → stop, B kept.**
    - M1, the confirmation and the test were not run (pre-registered).
    - DRIFT group 1.0032 [0.9995, 1.0076]: no gain where intended.
    - One preemption, recovered; training completed 15,625 steps from the step-8000 checkpoint; sha256 verified; VM deleted, 0 instances / 0 disks.
    - Cost 0.319 L40S-h; cumulative 4.312 of 4.660.
16. **M diagnostic (2026-12-11, CPU only, DIAG_M.md).**
    - Resumption of M0 is sound: lr identical to B0 at all 328 logged steps; the 750 replayed steps reproduce the first pass (loss rel. diff ≤ 2.1e-5); 15,625 updates; no RNG or curriculum state involved.
    - On the fixed synthetic set (committed in a267a93 before any checkpoint ran), M0/B0 pinball: CAL_DRIFT 0.983, CAL_B 1.025, controls 0.998.
    - So M learned part of its mechanism and paid for it on stationary calendar series. No transfer to the real dev DRIFT group (1.0032).
    - Post-hoc signature of hedging rather than detection: equal gain for visible and invisible drift; intervals widened 5-6 % whether or not the series drifts.
    - One seed only.
17. **Next experiment prepared, not run: arm V (PLAN_V.md).**
    - M's drift kept only where the history holds ≥ 2 anchors: a bit-identical subset of M's drifting episodes, 55 % of them. B and M streams verified unchanged.
    - Same decisive rules as M; a secondary synthetic readout is fixed in advance to separate "identifiability" from "dose".
    - Cost: pilot 0.267 h nominal (fits the 0.348 h left), full 0.597 h. Needs a new authorization.
18. **Arm V authorized (2026-12-11): full campaign, conditional on each step, ≤ 40 VM min, ceiling 4.979 L40S-h.**
    - Before launch, PLAN_V.md §1 recorded the exact condition (`tau > C / (2 P)` → no drift; it reads only
      tau, P and the episode context L) and the effective drift share (M 8.4 % / V 4.6 % of training
      episodes; V's share grows with context: 11 % → 47 % of eligible episodes).
    - It also states that V changes both the dose and the relation of drift to the history; a gain would
      not be attributed to detection.
    - Criteria unchanged (exact B values). Queue guards raised by 2 min to fit the watcher cut. Commit 5ee9e77.
19. **Arm V pilot (12:23 UTC): V0 dev 0.757523 / 0.601844 vs thresholds 0.753375 / 0.601883 → MASE fails, stop, B kept.**
    - V1, the confirmation and the test were not run.
    - DRIFT group V0/B0 1.0026; 10S 1.0041.
    - Synthetic diagnostic (SUMMARY_V.md), V0/B0 pinball: no drift 1.013 (M0 1.025), visible drift 0.983,
      invisible 0.994, controls 0.999. Pre-set reading "mixed": V reduces M's stationary cost but keeps
      part of it, and its synthetic gain does not reach GIFT dev.
    - Cost 0.267 L40S-h; cumulative 4.579 of 4.979.
20. **2026-12-11 — calendar-drift track closed for this cycle (user).** B stays the reference. No further M / V
    variant. The next lever is the use of context at inference with the existing B checkpoints
    (reports/research/14_inference_context/PLAN.md); the remaining 0.400 L40S-h is reassigned to it.
