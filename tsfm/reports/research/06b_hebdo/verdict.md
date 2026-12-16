# 06b — Weekly-only intraday calendar records alone: verdict

**Decision: not retained** (rules fixed in manifest.json before the results). Both gates pass, the first time in the campaign. The pilot passes on seed 0 and the finalist gate on both seeds, via the targeted route (T <= 0.97, R <= 1.00). GIFT-Eval does not improve on the control: the seed mean of the aggregate ratio is 1.0007, and retaining needs < 1. The rejection rule only covers a failed pilot gate, so under the fixed rules this outcome falls in "inconclusive otherwise".

## What was tested

- **Hypothesis.** In 06, the median regression on ordinary seasonal suites comes from the general one-cycle prior (periods close to L look like trends). The weekly-only intraday calendar part alone targets the worst GIFT configs (bizitobs_l2c and loop_seattle at 5T: a weekly cycle with no daily one, seen once in 2048 steps), and should do so without that cost.
- **Variable changed: the training distribution only.**
  - `configs/train_v6_weekly.yaml` is train_v6 plus `calendar_seasonal.weekly_only_probability = 0.25`. It uses the same implementation as 06 (commit 39b6dd4), without `one_cycle_probability`.
  - Every record of the other families is identical to the control stream. Composites with a calendar component are part of the change, as in 06.
  - Calendar records keep their family, origin and missingness (`tests/data/test_one_cycle.py::test_weekly_config_changes_only_calendar_records`).
- **Control (n3ctrl).** Same model (jepa_e0_n3, 4,247,904 parameters in both arms), same recipe, `configs/train_v6.yaml`. Seed 0 reuses `jepa_e0_n3_ctrl` from experiment 01, as in 03, 04 and 06. Seed 1 was trained here.

## How

- **Recipe.** From scratch, 4,000,000 episodes, batch 64 (62,500 steps), lr 1e-3, warmup 500, cosine decay to 0.1, AdamW with wd 0.1, fp32. best.pt is selected on holdout_v1/val_id.
- **Finalists.** Long-context post-training of both arms and both seeds with the N3-long recipe: 1M episodes of `train_long.yaml` from best.pt, lr 3e-4, warmup 200.
- **Synthetic validation** (context <= 2048, full-horizon queries, single pass, best.pt):
  - R: geometric mean over the 12 holdout_v2 suites (11,000 series) of the median-MASE ratio weekly / n3ctrl at the same seed, with a 95 % bootstrap interval.
  - T: median-MASE ratio on val3_weekly_5t, 1,000 series (content df20d044a9cf, same split as in 06).
  - For information only, not used by any gate: the two 06 suites (val3_one_cycle 7ccb653935a9, val3_weekly_5t).
- **Gates.**
  - Guard: val2_short_context and val2_random_walk ratios <= 1.02 on every seed.
  - Pilot: (R <= 0.99, or T <= 0.97 with R <= 1.00), plus the guard.
  - Finalist: (R < 1.00 on both seeds and mean R <= 0.99) or (T <= 0.97 and R <= 1.00 on both seeds), plus the guard.
- **GIFT-Eval** (finalists only, after the long post-training):
  - `scripts/eval_gift.py --max-context 2048 --full-horizon` (symmetric averaging) and `scripts/gift_verdict.py`.
  - `scripts/analyze_gift.py --compare`, control vs candidate per seed, with a 95 % bootstrap over the 97 configs.
- **Pipeline.** `reports/research/06b_hebdo/run.sh` (commit 2dc96e0, branch research/seasonal-anchor) ran on one preemptible L40S VM (tsfm-res-g). The gates were applied automatically.

## Results

### Pilot and seed 1 (4M episodes, before the long post-training)

| measure (weekly / n3ctrl) | seed 0 | seed 1 |
|---|---|---|
| R, holdout_v2 median MASE | **0.9992** [0.9875, 1.0106] | **0.9959** [0.9861, 1.0056] |
| holdout_v2 mean MASE | 0.9962 | 0.9824 |
| holdout_v2 median SQL | 1.0066 | 0.9947 |
| holdout_v2 targeted (multi_seasonal, long_context) | 1.0054 | 0.9865 |
| T, val3_weekly_5t median MASE | **0.9238** [0.8538, 0.9674] | **0.9208** [0.8725, 0.9710] |
| val3_weekly_5t mean MASE / median SQL | 0.9044 / 0.9076 | 0.8699 / 0.9221 |
| (info) 06 suites, val3_one_cycle | 0.8294 | 0.8762 |

- **Guard:** passed on both seeds.
- **Per-suite holdout_v2, seed 0:**
  - From 0.980 (short_context) to 1.023 (short_horizon, not a guard suite).
  - multi_seasonal 1.017, random_walk 1.007.
- **Gates:** pilot passed at 22:49 UTC; finalist passed at 23:54 UTC.

### After the long-context post-training (synthetic)

| measure (weekly_long / n3ctrl_long) | seed 0 | seed 1 |
|---|---|---|
| holdout_v2 median MASE | 1.0041 [0.9954, 1.0146] | 0.9894 [0.9807, 0.9998] |
| holdout_v2 mean MASE | 0.9983 | 0.9606 |
| holdout_v2 targeted | 1.0242 | 0.9781 |
| val3_weekly_5t median MASE | 0.9796 [0.9233, 1.0183] | 0.9554 [0.9166, 0.9948] |
| (info) 06 suites | 0.9602 | 0.9279 |

### GIFT-Eval (97 configs, rel. MASE = geomean of MASE / Seasonal-Naive MASE)

| run | rel. MASE | short | medium | long |
|---|---|---|---|---|
| n3ctrl_long s0 | 0.787 (0.786812) | 0.759 | 0.805 | 0.844 |
| weekly_long s0 | 0.792 (0.791733) | 0.762 | 0.809 | 0.857 |
| n3ctrl_long s1 | 0.793 (0.793039) | 0.763 | 0.817 | 0.851 |
| weekly_long s1 | 0.789 (0.789186) | 0.762 | 0.808 | 0.845 |
| Timestral-5M (official) | 0.705 | 0.673 | 0.737 | 0.759 |

| paired weekly / control | ratio of aggregates | 95 % bootstrap | configs won | short / med / long |
|---|---|---|---|---|
| seed 0 | 1.006 | [0.998, 1.015] | 43/97 | 1.003 / 1.006 / 1.015 |
| seed 1 | 0.995 | [0.988, 1.002] | 55/97 | 0.999 / 0.989 / 0.993 |
| **seed mean** | **1.0007** | — | — | — |

- **Geomean of per-config ratios:**
  - MASE: 1.0063 (s0), 0.9951 (s1).
  - WQL: 1.0072 (s0), 0.9913 (s1).
- **Targeted configs** (MASE weekly / control):

| configs | seed 0 | seed 1 |
|---|---|---|
| all 5T (12 configs) | 1.007 | 0.993 |
| bizitobs_l2c 5T short / med / long | 1.016 / 1.007 / 0.986 | 0.989 / 0.971 / 0.987 |
| loop_seattle 5T short / med / long | 1.021 / 0.992 / 1.009 | 1.012 / 0.993 / 0.994 |
| all 10S (6 configs) | 1.057 | 0.940 |

- **Ratio to Timestral-5M** (gift_verdict.py): n3ctrl_long 1.116 / 1.125, weekly_long 1.123 / 1.120.

## Run

- **Pipeline:** 2026-11-30 20:11 UTC to 2026-12-01 00:44 UTC.
- **Hang, 20:27 to 22:29:** DataLoader worker shared-memory error ("could not unlink the shared memory file /torch_..."). The GPU sat idle with no crash. The VM was rebooted and training resumed from last.pt.
- **Two more restarts, 22:48 and 22:58 UTC.** The cause was not logged. The systemd unit resumed the queue, finished steps were skipped, and ctrl_s1 started again from its last checkpoint.
- **Results pull:** results stayed on the stopped VM's disk overnight. They were pulled on 2026-12-01 at about 11:20 UTC, after spot capacity became available again. Restarting needed two retries (NotEnoughResources).
- **Integrity:** 16/16 SHA-256 checksums match. VM g was deleted.

## Cost

- **Training:** 3 × 4M episodes (weekly s0, weekly s1, ctrl s1) and 4 × 1M long post-training runs. Median throughput was about 2,400 ep/s for the 4M runs and about 1,800 ep/s for the long ones.
- **GIFT:** 4 runs of about 2.3 minutes each.
- **VM time:** about 5.1 L40S-h up to the end of the queue. This includes about 2 h of hang and 30 min waiting for the pull. About 0.4 h more on 2026-12-01 for the pull.

## Levels

- **Synthetic, targeted ability:**
  - T = 0.924 / 0.921 before the long post-training.
  - 0.980 / 0.955 after it.
- **Synthetic, holdout_v2:**
  - R = 0.999 / 0.996 before the long post-training.
  - 1.004 / 0.989 after it.
- **GIFT vs control:** seed-mean ratio 1.0007. Seed 0 and seed 1 have opposite signs, and each interval contains 1.
- **GIFT vs Timestral-5M:** 1.120 to 1.125 in both arms.

## Checkpoints (local `tsfm/runs/`)

| arm | file | SHA-256 |
|---|---|---|
| n3ctrl s0 | approach1/jepa_e0_n3_ctrl/best.pt | 69f336b4e9e2e6d7f5ba91700e7b775e7834d2fadb083ee98a73768b2dc7977a |
| n3ctrl s1 | approach1/jepa_e0_n3_ctrl_s1/best.pt | 80815212b96d55c47ef6a4e0c9a8eaede100e2708ee4dcfc8f7b72cf315fe2b1 |
| weekly s0 | approach1/jepa_e0_n3_weekly/best.pt | 255ed614530550c873bd0408605eb1ef225d9a41f0c74860ea1673ec279b3107 |
| weekly s1 | approach1/jepa_e0_n3_weekly_s1/best.pt | a1c45bcd8578355aae89395cb65efaa5313261ab3612cbe35d6b052a4a0a7a0b |
| n3ctrl_long s0 | approach1/jepa_e0_n3_ctrl_long/best.pt | d02d4b323667b9f753763c71789fdba8ad98012c1c5cda6e04d7101060715c3b |
| n3ctrl_long s1 | approach1/jepa_e0_n3_ctrl_long_s1/best.pt | 0d3b128195a2291041905f0630f6e84f95e1f7a4751fe4235b055bd283256524 |
| weekly_long s0 | approach1/jepa_e0_n3_weekly_long/best.pt | 6cbb9a4e9960ca27ecffa87c6046f07ebce4ea0810c7d4cd885ec39043c9e95e |
| weekly_long s1 | approach1/jepa_e0_n3_weekly_long_s1/best.pt | f06849d15406e52042b98c08f78952dee44e458f8b519863b8f1bb095c1ce8c6 |

The last.pt hashes are in weights.sha256.
