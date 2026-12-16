# Cycle 17: learned patchwise seasonal weight (C17) vs fixed 25 % (C16)

Run on one preemptible Nebius L40S (`tsfm-c17`, on the user's request, which replaced the brief's CPU-only rule) on 2026-12-13. The queue ran 19:27-19:44 UTC and finished normally. VM deleted at 20:24 UTC (0 instances, 0 disks). GIFT test was not run. No dev label went into training. No optimal coefficient was stored.

Scripts: `scripts/c17_dev.py`, `scripts/c17_eval.py`, `scripts/c17_synth.py`, `scripts/c17_vm_queue.sh`, `scripts/nebius/c17_launch.sh`. Module: `../cycle17.py` (unchanged, sha256 9423eef6...).

## Checks
- B on GPU vs CPU reference CSV: max rel. MASE diff 1.18e-6 (B0), 8.2e-7 (B1).
- C16 rebuilt with the local selector equals the cycle-16 probe on every config (rel 0.0). `predict(q, S)` with no weights equals the probe's seasonal output.
- Bound column 0 vs `score()` of C16: max rel. diff 3.2e-16 / 3.6e-16. Each window has weight 1/se on its valid steps. Non-scalable windows and missing labels are NaN.
- Forecasts and features do not change when the synthetic future labels are perturbed (check ran).

## Results (clean dev, 96 configs, rel. MASE = geo. mean vs Seasonal Naive)

| | B | C16 | bound (diag.) | C17 |
|---|---:|---:|---:|---:|
| seed 0 MASE | 0.770272 | 0.757485 | 0.689001 | 0.758820 |
| seed 0 WQL | 0.610899 | 0.605950 | n/a | 0.606117 |
| seed 0 MASE without 10S | 0.756496 | 0.747272 | 0.687555 | 0.748197 |
| seed 1 MASE | 0.772658 | 0.760064 | 0.690422 | not trained |
| seed 1 WQL | 0.616354 | 0.611196 | n/a | not trained |

Pilot gate seed 0: threshold 0.754485. **Fails all three criteria:** MASE 0.758820 (> threshold, and worse than C16 by +0.0013), WQL 0.606117 > 0.605950, and the without-10S gain is negative. C17 vs C16: 44 configs better, 48 worse, 4 equal. Seed 1 was not trained. **C16 is kept.**

| configs, seed 0 | n | B | C16 | C17 | C17 better / worse vs C16 |
|---|---:|---:|---:|---:|---:|
| C16 regressed vs B | 29 | 0.77887 | 0.78863 | 0.77900 | 26 / 3 |
| C16 improved vs B | 63 | 0.79189 | 0.76754 | 0.77396 | 18 / 45 |
| C16 = B | 4 | 0.45955 | 0.45955 | 0.45955 | 0 / 0 |

Learned weight on active dev patches (seed 0), by patch start:

| lead | patches | q05 | q25 | q50 | q75 | q95 |
|---|---:|---:|---:|---:|---:|---:|
| 0-15 | 83,694 | 0.002 | 0.008 | 0.042 | 0.254 | 0.536 |
| 16-95 | 159,385 | 0.003 | 0.015 | 0.111 | 0.339 | 0.582 |
| 96-383 | 289,966 | 0.004 | 0.026 | 0.171 | 0.387 | 0.607 |
| 384+ | 201,985 | 0.005 | 0.032 | 0.201 | 0.421 | 0.629 |

Synthetic data (seed 0, split `train/c17_s0`, 65,536 episodes): 13.1 % active (8,569 episodes, 137,621 patches). Missing phases: 0.03 % of active steps. Train loss went from 0.026405 to 0.025806 (-2.3 %). Active share by family: calendar_seasonal 23.6 %, regime_sde 12.4 %, composite 11.0 %, gaussian_process 10.8 %, autoregressive 10.0 %, events_counts 9.3 %, cauker 9.0 %, complex_periodic 8.3 %, trend_seasonal 6.0 %.

## Reading
- **Margin is not the cause.** The bound sits 0.068-0.070 below C16 on both seeds.
- **Most likely a transfer defect.** On synthetic data the optimum weight is mostly below 0.25 (median 0.04-0.20). On dev, C17 repairs configs where C16 hurt (26/29) but under-corrects where the seasonality is real (45/63 worse), and the net is negative.
- **Synthetic example count is probably not the limit.** 137k active patches for 193 parameters is a lot. The training data cannot fully rule it out, though: dev has about 47 % of windows active against 13 % of synthetic episodes.

## Cost
- **VM time:** about 20 min running for the queue, plus about 2 min to restart, pull and delete. That is ~0.37 L40S-h; 1.0 h if counted from creation to delete.
- **Per stage:** dev rebuild 202 s + 210 s, bound 30 s + 30 s, synthetic generation + B passes + fit 189 s (fit 0.5 s), C17 scoring 33 s.
- **Budget:** cumulative ~5.49 L40S-h, or 6.52 conservative, against the old 4.979 ceiling.
