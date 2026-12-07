# Results — research 08

No training run yet. Machine-readable results will be written to `gift/*.csv` (one row per
GIFT-Eval config, dev and test splits) and `results.json`.

## Stage A — screening (2M episodes, seed 0, GIFT dev split, last.pt)

| exp | distribution | dev rel. MASE | dev rel. WQL | Δ vs E0 | train loss (end) | ep/s | data wait | L40S-h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | baseline (train_v6) | | | | | | | |
| E1 | Tafsut | | | | | | | |
| E2 | CauKer | | | | | | | |
| E3 | 50 % baseline + 50 % Tafsut | | | | | | | |
| E4 | 50 % baseline + 50 % CauKer | | | | | | | |
| E5 | 50 % Tafsut + 50 % CauKer | | | | | | | |
| E6 | thirds | | | | | | | |

## Stage B — ablations

Pending stage A.

## Stage C — full training

Pending.
