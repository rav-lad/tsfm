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
