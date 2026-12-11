# L40S budget ledger (from the Nebius audit trail, read 2026-12-10)

Billed interval = from the instance CREATE / START request to the end of its STOP (preemption or
guest shutdown) / DELETE (conservative: includes boot and deletion). One preemptible L40S VM at a time.

| VM | running intervals (UTC, 2026-12-09/10) | minutes |
|---|---|---:|
| tsfm-c10-a (cycle 10) | 18:17:07-19:01:50, 19:24:55-20:54:50, 22:28:59-22:40:47, 22:57:40-23:02:10 | 44.7 + 89.9 + 11.8 + 4.5 = 150.9 |
| tsfm-c11-a (cycle 11) | 23:40:00-00:19:35 | 39.6 |
| **cycles 10 + 11** | | **190.5 min = 3.175 L40S-h** |
| authorized | | 240 min = 4 L40S-h |
| **left for cycle 12** | | **49.5 min = 0.825 L40S-h** |

(Earlier write-ups said "~2.2 h" for cycle 10 and "~0.75 h" for cycle 11; the audit gives 2.516 h and 0.660 h.)

## Cycle 12

| VM | running interval (UTC, 2026-12-10) | minutes |
|---|---|---:|
| tsfm-c12-a (cycle 12) | 14:16:58-14:45:22 (create request → delete done, no preemption) | 28.4 = 0.473 L40S-h |
| **cycles 10 + 11 + 12** | | **218.9 min = 3.648 L40S-h** (of 4; 21.1 min left) |

Breakdown: setup 4.1 min (create 14:16:58 → queue 14:21:05, incl. pytest 84 s); queue 22.2 min
(D0 train + dev, E0 train + dev, gate; 14:21:05-14:43:18); pull + sha256 + delete 2.1 min.
Estimate in PLAN.md for this path: ≈ 32 min.

## Cycle 13

Authorized total raised to **4.125 L40S-h** (user, 2026-12-10, path P2 of PLAN.md §6): 0.477 h = 28.6 min
left for cycle 13. VM cap 28 min from the create request.

| VM | running interval (UTC, 2026-12-10) | minutes |
|---|---|---:|
| tsfm-c13-a (cycle 13) | 19:43:07 (create request; preempted during creation, restarted 19:47) – 20:03:49 (delete finished) | 20.7 |

Cycle 13: 0.345 L40S-h (upper bound, create request to delete end). **Cumulative 3.993 L40S-h** (≤ 4; the authorized 4.125 not reached).

## Cycle 13, arm M

Authorized by the user (2026-12-10, option (c)): at most 40 VM minutes, cumulative ceiling **4.660 L40S-h**.
Every attempt, creation, preemption, install, evaluation and recovery operation counts. VM power-off at
38 min, watcher cut at 36 min.

| VM | running interval (UTC, 2026-12-10) | minutes |
|---|---|---:|
| tsfm-c13m-a (arm M) | 22:00:47 (create request) – 22:19:56 (delete finished); preempted 22:10, restarted by the watcher | 19.2 |

Arm M: 0.319 L40S-h (upper bound). **Cumulative 4.312 L40S-h** (ceiling 4.660; 20.8 of the 40 VM min unused).

M diagnostic (2026-12-11): CPU only, no VM. 0 L40S-h; cumulative unchanged at **4.312**.

## Cycle 13, arm V

Authorized by the user (2026-12-11): full campaign, each step conditional on the previous one, at most
40 VM minutes, cumulative ceiling **4.979 L40S-h** (4.312 + 0.667 h). Every attempt, creation, preemption,
evaluation and recovery counts. VM power-off at 38 min, watcher cut at 36 min (PLAN_V.md).

| VM | running interval (UTC, 2026-12-11) | minutes |
|---|---|---:|
| tsfm-c13v-a (arm V) | 12:08:47 (create request) – 12:24:48 (delete finished); no preemption | 16.0 |

Arm V: 0.267 L40S-h (upper bound). Pilot failed, nothing else ran. **Cumulative 4.579 L40S-h** (ceiling 4.979;
24 of the 40 VM min unused). Synthetic V0 diagnostic: CPU only.
