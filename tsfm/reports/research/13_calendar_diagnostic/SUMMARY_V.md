# Cycle 13, arm V — summary (2026-12-11)

Plan and criteria: PLAN_V.md (committed in 5ee9e77 before launch). Tables: `results_V.md` (GIFT dev),
`m_eval/compare_BMV.md`, `m_eval/report_V0.md` and `m_eval/width.md` (synthetic, CPU).

## Decision: pilot V0 fails, campaign stopped, B kept

| | rel. MASE dev | rel. WQL dev |
|---|---:|---:|
| threshold (B0 − 0.003 / B0, exact) | ≤ 0.753375 | ≤ 0.601883 |
| **V0** | **0.757523** (fail) | 0.601844 (pass) |
| B0 | 0.756375 | 0.601883 |
| M0 (comparator, not decisive) | 0.759297 | 0.602894 |

- The MASE condition fails (V0 − B0 = +0.0011, short of the required −0.003). The pre-registered rule
  stops the campaign at this point.
- V1, the confirmation and the test were **not run**, so there is no test score for V.
- V0 is better than M0 on both metrics. Under the rule, that does not count.

## Executed steps

| step | time (UTC) | result |
|---|---|---|
| local checks | before launch | pytest 256 passed; B and M streams unchanged |
| create, setup | 12:08:47 → 12:11:31 | init checkpoints identical on both sides (sha256) |
| V0 train + GIFT dev | 12:11:31 → 12:23:05 | 15,625 steps, 1M episodes, no preemption |
| gate | 12:23:05 | stop, B kept |
| pull, sha256, delete | 12:23:14 → 12:24:48 | hashes OK; 0 instances, 0 disks |

One transient Nebius API timeout at +6 min had no effect.

## V0 vs B0 on GIFT dev, by group (seed 0, 96 configs)

| group | n | V0/B0 [95 % CI] |
|---|---:|---|
| horizon short | 54 | 0.9991 [0.9958, 1.0024] |
| horizon medium | 21 | 1.0029 [0.9985, 1.0085] |
| horizon long | 21 | 1.0064 [0.9992, 1.0168] |
| DRIFT group (pre-registered, intraday non-10S) | 33 | 1.0026 [0.9995, 1.0062] |
| 10S | 6 | 1.0041 [0.9937, 1.0169] |
| others | 57 | 1.0006 [0.9965, 1.0054] |
| 15T / 10T | 12 / 6 | 1.0072 / 1.0196 |
| Energy / Web-CloudOps | 32 / 20 | 1.0055 / 1.0001 |

There is no gain on the real intraday drift group; M0 was at 1.0032 there. The loss sits mostly in the
medium and long horizons (15T, 10T, Energy). Frequencies and domains are in `results_V.md`.

## Synthetic diagnostic (explanatory, CPU, fixed set; it changes no criterion)

Pinball, geometric mean of per-episode ratios [bootstrap 95 %]:

| set | n | V0/B0 | M0/B0 | V0/M0 |
|---|---:|---|---|---|
| no drift (CAL_B) | 600 | 1.0126 [1.0091, 1.0160] | 1.0245 [1.0190, 1.0304] | 0.9884 |
| visible drift (≥ 2 anchors) | 331 | 0.9831 [0.9743, 0.9912] | 0.9808 [0.9706, 0.9905] | 1.0024 |
| invisible drift (< 2 anchors) | 269 | 0.9937 [0.9870, 1.0001] | 0.9848 [0.9737, 0.9951] | 1.0090 |
| controls 10S | 150 | 0.9978 | 0.9980 | 0.9998 |
| controls non-calendar | 336 | 0.9992 | 0.9976 | 1.0016 |

10-90 % interval width on CAL_B: B0 3.92, V0 4.05 (+3 %), M0 4.14 (+6 %).

The secondary reading fixed in PLAN_V.md is **"mixed"**: CAL_B 1.0126 > 1.005, visible 0.983 ≤ 0.985.

What the diagnostic shows:
- Against M, V halves the cost on stationary calendar series, keeps the gain on visible drift and gives
  up most of the gain on invisible drift. That is the direction the visibility hypothesis predicted.
- A stationary cost remains (+1.3 %), and the intervals stay wider than B's.
- V also carries half the drift dose and ties drift to long contexts and coarse frequencies
  (PLAN_V.md §1). The diagnostic therefore does not attribute the shift to better detection.
- Taken with the real dev results, the synthetic gain on drifting series does not transfer to GIFT: the
  DRIFT group is at 1.0026, 15T at 1.0072 and 10T at 1.0196.

One seed. Nothing here is a retention criterion.

## Cost

- Interval: 12:08:47 (create request) → 12:24:48 (delete finished) = 16.0 min = **0.267 L40S-h**,
  of the 40 VM min allowed.
- **Cumulative: 4.579 L40S-h** (ceiling 4.979; 0.400 h unused, not a standing authorization).
- The local CPU diagnostic used no GPU.

## Close-out

- The GluonTS validation (GLUONTS.md) and the resume checks (DIAG_M.md) are reused. V0's run was not
  interrupted, so it needed no resume check.
- No other variant was launched.
- Small fixes, made after the results and changing no number:
  - `summarize_cycle13M.py` relabels its tables for arm V.
  - `gate_cycle13M.py` now labels group ratios with the arm. The raw gate log of this run still reads
    "M0/B0" for V0/B0.
