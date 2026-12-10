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
