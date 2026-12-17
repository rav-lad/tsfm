# Cycle 13 — results (pilot N0 only)

Arm N = B without the 10S frequency of the calendar generator (`configs/train_c13_N.yaml`), seed 0,
same init / budget / evaluation as B0 and T0 (PLAN.md). Dev, inference context 4096.

## Gate output (`runs/c13/gate.log`, pre-registered rules)

```
pilot: N0 dev MASE 0.7686 WQL 0.6102 | B0 0.7564 / 0.6019 | T0 0.7639 / 0.6082
pilot: 10S N0/B0 1.3362 (T0/B0 1.1394; thresholds >= 1.0697 carried, <= 1.0348 not) -> indicative: 10S-carried; others N0/B0 0.9977 [0.9940, 1.0006] (T0/B0 1.0019)
pilot: N0 worse than T0 by more than 0.003 -> stop (run suspect)
```

## Per group (paired dev MASE ratio, seed 0)

| group | N0 / B0 | T0 / B0 |
|---|---:|---:|
| 10S (6 configs) | **1.336** | 1.139 |
| 5T / 10T / 15T / H | 0.998 / 0.999 / 0.998 / 1.001 | 1.004 / 1.007 / 1.003 / 1.000 |
| D / W / M / Q / A | 0.993 / 0.997 / 0.993 / 0.998 / 1.004 | 1.001 / 1.006 / 0.998 / 1.001 / 0.991 |
| the 90 non-10S configs | 0.9977 [0.9940, 1.0006] | 1.0019 |

| 10S config | N0 | B0 | T0 | N0 / B0 |
|---|---:|---:|---:|---:|
| bizitobs_application short | 0.761 | 0.781 | 0.821 | 0.974 |
| bizitobs_application medium | 1.578 | 0.985 | 1.243 | **1.603** |
| bizitobs_application long | 1.924 | 1.088 | 1.372 | **1.768** |
| bizitobs_service short | 0.734 | 0.750 | 0.726 | 0.980 |
| bizitobs_service medium | 1.184 | 0.857 | 0.994 | **1.382** |
| bizitobs_service long | 1.361 | 0.894 | 1.041 | **1.523** |

## Reading

- **What triggered the suspect-run stop.** The aggregate is worse than T0 by 0.0047, which triggered the pre-registered stop. The run is not broken: every non-10S group is at or slightly better than B0 (0.998). The whole loss is on 10S medium/long, i.e. horizons of 1.7–2.5 hours with P = 360, exactly the regime the removed component covers. 10S short (horizon < 1 cycle) is unchanged.
- **Classification: indicative "10S-carried", one seed.**
  - N0's 10S ratio (1.336) is far past the 1.0697 threshold. It is also worse than T0, which still had 0.55 % of 10S episodes. That is the dose-response of DIAGNOSTIC.md §4 continued down to 0 %.
  - The confirmation (N1) did not run. The pilot gate stopped, and the budget guard would have skipped it anyway after the creation-time preemption (≈ 10 min left at the end of N0, 14 needed). So by the plan's rules the classification stays pending. The effect size, 1.34 against seed-to-seed spreads of up to 1.13, makes a reversal by seed 1 unlikely, but it is not tested.
- **Without the 10S component**, the other 90 configs are 0.2 % better than B0; the bootstrap interval touches 1. The calendar 25 % recipe therefore buys no general gain beyond what T has. Its aggregate gain over T is the 10S component.
- **Decision (PLAN.md §5, written beforehand).** B stays the reference: N is not a candidate (aggregate worse). The calendar lever is classified as dataset-specific coverage (indicative). No further calendar increase; the next cycle looks elsewhere.

## Budget (create request 19:43:07 UTC → delete finished 20:03:49 UTC)

20.7 min billed at most, i.e. 0.345 L40S-h, of which the first ≈ 4 min were the preempted creation. Cumulative 3.648 + 0.345 = **3.993 L40S-h**: within the original 4 L40S-h. The +0.125 h authorization was not needed.

## Corrected interpretation of N0 (close-out, written after the pilot)

The gate log, the "stop (run suspect)" decision and the reading above stay as they were produced. This section separates what each piece of evidence supports.

**1. B's gain over T — established on two seeds (cycle 11).**

| | dev B / T | test B / T |
|---|---|---|
| seed 0 | 0.7564 / 0.7639 | 0.7660 / 0.7702 |
| seed 1 | 0.7567 / 0.7620 | 0.7683 / 0.7731 |
| paired ratio | 0.990 / 0.993 | 0.995 / 0.994 |

B passed the pilot, the confirmation and the test rule. This is unchanged by cycle 13.

**2. The explanation by the 10S component — studied on seed 0 only.**
- **Existing results (both seeds, decomposition, no new run).** The 6 10S configs account for 83 % (s0) and 64 % (s1) of the dev B − T gap.
- **The ablation is one seed.** N0 (B without calendar 10S) loses 34 % on the 10S configs against B0 (paired 1.336; medium/long 1.38–1.77, short unchanged). N1 was not run (user decision), so the attribution is **indicative**.
- **Effect size.** It is far beyond the 10S seed-to-seed spread of one recipe (≤ 13 %), but not tested on a second seed.

**3. No detectable difference on the other configurations.**
- On the 90 non-10S dev configs, N0/B0 = 0.9977, 95 % bootstrap interval [0.9940, 1.0006].
- No group moves beyond seed noise (per-frequency ratios 0.993–1.004).
- So removing 10S neither helped nor hurt elsewhere at a detectable level. This is an absence of evidence, not evidence of equality.

**The "run suspect" stop.**
- **What fired.** The pre-registered rule (N0 dev > T0 + 0.003) was meant to catch a broken run. It fired because the aggregate includes the 6 10S configs.
- **Why the run is not defective.** A degradation confined to the component that was removed, with every other group at B's level, is the expected outcome of an ablation. It is the result, not a sign of a broken run.
- **Lesson.** A future ablation should define its suspect-run check on the configs the change is not expected to touch.

**Start checkpoint of N0.**
- File: `runs/r09/r09_ctx2_s0_long/last.pt`, sha256 fec6dbaf…6723bc2, the same file as B0 and T0.
- Its own training recipe is T's mix (calendar 10 %, the 10S frequency included). Its 10S share is 0.55 % of episodes.
- N0 then trained 1M episodes (batch 64, lr 3e-4, cosine), exactly like B0 and T0, with `configs/train_c13_N.yaml`.

**Exact redistribution of the 10S probability** (`calendar_seasonal._frequency`).
- Calendar picks a frequency among those whose primary period fits 1.5 times in the context, with weights `FREQ_P` renormalized over the allowed set.
- N removes 10S (weight 0.08) from the list:

| context length L | allowed | B weights | N weights |
|---|---|---|---|
| L < 432 | 30T, H, D, W, M (+10T / 15T when they fit) | renormalized `FREQ_P` | **identical to B** (10S was never allowed) |
| 432 ≤ L < 540 | all but 10S | 5T 0.1304, 10T 0.1087, 15T 0.1413, 30T 0.0543, H 0.2826, D 0.1522, W 0.0652, M 0.0652 | **identical to B** |
| L ≥ 540 | all | 10S 0.08, 5T 0.12, 10T 0.10, 15T 0.13, 30T 0.05, H 0.26, D 0.14, W 0.06, M 0.06 | each × 1/0.92 = 1.0870: 5T 0.1304, 10T 0.1087, 15T 0.1413, 30T 0.0543, H 0.2826, D 0.1522, W 0.0652, M 0.0652 |

- Averaged over the loader's context distribution, this gives the ×1.045–1.079 of the replay.
- The draw is an inverse CDF over the ordered list, so a former 10S episode becomes 5T, the next frequency in the list. 23.7 % of calendar episodes change frequency (synth_N.md).

**Start checkpoint vs N0 on 10S (existing dev results, `ctx2_s{s}_c4096_dev.csv`, no new run).**

| 10S dev, geometric mean of MASE | init s0 | T0 | B0 | N0 | init s1 | T1 | B1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 configs | 1.014 | 1.008 | 0.885 | **1.183** | 0.892 | 0.887 | 0.853 |
| medium + long (4) | 1.174 | 1.152 | 0.952 | **1.487** | 0.971 | 0.963 | 0.925 |
| ratio to own init, 6 configs | 1 | 0.994 | 0.873 | **1.166** | 1 | 0.994 | 0.956 |
| ratio to own init, medium + long | 1 | 0.982 | 0.811 | **1.267** | 1 | 0.992 | 0.953 |
| other 90 configs, ratio to own init | 1 | 1.000 | 0.998 | 0.996 | 1 | 1.000 | 0.996 |

Reading:
- **T keeps the init's 10S level.** Same 10S exposure as its pre-training, so the ratio is 0.99.
- **B improves it**, by 0.87 on s0 and 0.96 on s1, the seed-1 gain being much smaller.
- **N0 falls 17 % below its own starting point** (27 % on medium/long). So the larger part of the N0 − B0 gap on 10S is **skill the init already had, lost without re-exposure**, not only B's post-training gain left unacquired. On seed 0, B's acquired gain is 13 % and N0's loss below the init is 17 %.
- **This is one seed.** The forgetting reading rests on N0 alone.

**Status.**
- B stays the reference.
- The calendar lever *as a 10S share* is closed (indicative, one seed).
- The next variant keeps 10S unchanged (PLAN_M.md).
