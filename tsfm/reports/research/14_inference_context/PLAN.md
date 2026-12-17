# Cycle 14 — inference-context rules on the existing B checkpoints (no training)

Asked by the user on 2026-12-11, after cycle 13 closed the calendar-drift track (arms M and V failed their
pilots; B stays the reference). This plan, its gates, its selection rule and its scripts are committed
**before any cycle-14 evaluation of the full dev or test split**.

## 1. What is reused

| item | used? | why |
|---|---|---|
| B0 / B1 at max context 4096, dev and test scores (`11_calendar25/gift/c11_B_s{s}[_dev].csv`) | **yes**: reference and thresholds | exact checkpoint (`runs/c11/c11_B_s{s}/last.pt`) and protocol (`--full-horizon`, symmetric averaging, batch 256) |
| B0 / B1 test forecasts at 4096 (`runs/c11/preds/c11_B_s{s}`, 1.4 GB each) | not on the VM | moving 2.8 GB costs about as much VM time as recomputing them (cycle 11: ~5 min of pull). They are recomputed on the VM if a rule needs them, and the rerun's score is checked against the recorded one |
| B dev forecasts | none exist | only the test split's forecasts were saved by the cycle-10 driver |
| ctx2 context sweep (`10_cycle_ctx2/gift/ctx2_s{s}_c{4096,8192}*`, `context_sweep.md`) | **no** | another checkpoint (ctx2, not B). Used only for its timings, which depend on the architecture (same 4,247,904 parameters) |
| GluonTS validation (`13_calendar_diagnostic/GLUONTS.md`, 97/97) | **yes**, not redone | the scoring path is unchanged; the CPU combiner reuses `gift_eval.score` and reproduces it exactly (section 6) |

## 2. Candidates (fixed before any result; no other length or weight will be added)

Each seed uses only its own checkpoint B_s. There is no mixing of B0 and B1. The contexts are always
the most recent observations, up to what the series holds (`context_episode`: `context[-n:]`).

| rule | definition | forward passes (symmetric averaging = 2 per context) |
|---|---|---:|
| **reference** | B_s at max context 4096 (recorded scores) | 2 |
| `c1024` | max context 1024 only | 2 |
| `c8192` | max context 8192 only | 2 |
| `a1024_4096` | equal average of the 1024 and 4096 forecasts | 4 |
| `a1024_4096_8192` | equal average of the 1024, 4096 and 8192 forecasts | 6 |

The number of unique parameters is unchanged: 4,247,904, one checkpoint per seed.

## 3. Combination (`scripts/c14_combine.py`, CPU, one config at a time)

- Each pass is `scripts/eval_gift.py --max-context n --full-horizon --save-preds`. The model normalizes
  each history it is given, so every pass keeps its own normalization. Forecasts are saved denormalized,
  in the original scale, after symmetric averaging. The nine levels are unchanged.
- Averages are taken **level by level, in the original scale**. The point forecast scored by MASE is the
  averaged median (each pass's point is its median, checked).
- Checks per config: the instance ids (series @ origin) and shapes are identical across passes and equal
  to the task's; every value is finite.
- The denominators come from the task and do not depend on the context given to the model: the seasonal
  error of the full history, and Seasonal Naive on the same dev windows (official Seasonal Naive on test).
- An average of quantiles is **not** the quantile function of the mixture of the forecasts. Its WQL is
  scored directly, and its calibration is measured: per rule, the mean over configs of the empirical
  P(y ≤ q_τ) for the nine levels and of the 10-90 % coverage (`c14_calib_s{s}[_dev].json`).

## 4. Gates (`scripts/gate_c14.py`; exact B values, recomputed from B's csv)

| step | condition | exact thresholds |
|---|---|---|
| **pilot** (B0, dev; the four rules) | rule MASE ≤ B0 − 0.003 **and** WQL ≤ B0 | MASE ≤ 0.7533751298, WQL ≤ 0.6018826306 |
| selection (fixed now) | among passing rules: lowest MASE; ties (equal to 6 decimals) → lower WQL → fewer forward passes → lower measured inference time | |
| no rule passes | B kept, experiment ends | |
| **confirmation** (selected rule unchanged, B1, dev) | MASE ≤ B1 − 0.003 and WQL ≤ B1 | MASE ≤ 0.7537385613, WQL ≤ 0.6042191195 |
| **test** (only after confirmation; both seeds) | mean MASE < B's mean **and** mean WQL ≤ B's mean | MASE < 0.7671160220, WQL ≤ 0.5366484652 |

- No per-dataset choice of length or weight.
- The pilot also logs B0 at 4096 rerun against the recorded B0 (reproducibility check). The gate always
  uses the recorded B values.

## 5. Cost measured before any rental (CPU probe; used only to estimate resources)

Probe: local CPU, B0, dev split, 12 configs (m4_hourly, ett1 15T / H / D / W, bizitobs_application 10S;
short, medium and long terms), the three contexts.

| | 1024 | 4096 | 8192 |
|---|---:|---:|---:|
| predictor time (12 configs, CPU) | 6 s | 10 s | 16 s |
| peak RSS of the eval process | 1.10 GB | 1.10 GB | 1.01 GB |
| saved dev forecasts | 3.4 MB | 3.4 MB | 3.4 MB |

- Combining the five rules on the probe took 1 s at 0.13 GB peak RSS. Memory is bounded by one config's
  forecasts.
- On the probe, the combiner reproduces each pass's eval_gift scores exactly (max difference 0.0), and
  the CPU rerun at 4096 matches the recorded B0 (GPU) within 1.0e-6 relative. That alignment check is the
  only use made of these 12 configs. Their rule scores were not read for any decision; the rules and
  gates above were set by the user beforehand.

L40S per-pass estimates use measured timings of this architecture (ctx2 logs: same model size):
- dev 4096: 105 s; dev 8192: 137 s;
- test 4096: 248 s; test 8192: 352 s; test 2048: 195 s;
- peak GPU memory: 1.5 GB at 4096, 2.7 GB at 8192.

1024 is bounded by 4096 (CPU ratio 0.6; on GPU the fixed costs dominate). The driver's estimates include
the startup cost:

| pass | dev | test |
|---|---:|---:|
| 1024 | 2.0 min | 3.5 min |
| 4096 | 2.2 min | 4.6 min |
| 8192 | 2.7 min | 6.5 min |
| combination (CPU on the VM) | 1.0 min | 2.0 min per seed |

Campaign estimate (VM minutes, from the create request to the end of the delete):

| step | minutes |
|---|---:|
| setup (create, code, venv, GIFT download, B checkpoints) | 2.7 |
| pilot: 3 dev passes + combination | 7.9 |
| pull (csv / logs only) + delete | 2.1 |
| **pilot total** | **12.7** |
| confirmation (B1 dev): c1024 / c8192 / a1024_4096 / a1024_4096_8192 | 3.0 / 3.7 / 5.2 / 7.9 |
| test, both seeds (4096 recomputed when the rule needs it): c1024 / c8192 / a1024_4096 / a1024_4096_8192 | 11.0 / 17.0 / 20.2 / 33.2 |

**The whole campaign does not fit in the 24 min.** The pilot and the confirmation fit for every rule
except possibly `a1024_4096_8192`. The test does not fit for any rule. Whatever does not fit is reported
as pending, with its estimate, and the results are then provisional.

## 6. Authorization and budget (2026-12-11)

The user reassigned the remaining 0.400 L40S-h (24 VM min) to this experiment, within the cumulative
ceiling of 4.979 L40S-h (4.579 used). Creation, resumes, evaluations, pull and deletion all count.

Settings:
- one preemptible L40S;
- `CAP_MIN=22`: the VM powers itself off;
- `CUT_MIN=20`: the watcher stops the queue, pulls, checks the sha256 of the result csvs
  (`HASH_NAME='*.csv'`) and deletes the VM and its disk.

The queue (`scripts/cycle14.sh`) starts a step only if its estimate plus 2 min ends before the watcher
cut (`DEADLINE − 2`). Otherwise it writes `runs/c14/PENDING.txt`. Forecasts stay on the VM disk
(`runs/c14preds`) and are not pulled. Only scores, calibration, logs and gate outputs come back.

Dry run with mock passes: the stop, full-chain, test-pending and confirmation-pending paths all behave
as specified.

## 7. Deliverables

The B reference at 4096 is kept apart from any multi-pass improvement throughout. The deliverables:
- the scores per rule and per seed;
- the gains and regressions by horizon and by family (frequency, domain);
- the calibration;
- the number of passes, the inference time and the GPU memory;
- the unique parameter count (unchanged);
- the decision.

Local commit, no push.

## Reproducible commands (WSL, repo root)

```bash
R=reports/research/14_inference_context; T=c14-a
F="runs/c11/c11_B_s0/last.pt runs/c11/c11_B_s1/last.pt reports/research/11_calendar25/gift/c11_B_s0_dev.csv reports/research/11_calendar25/gift/c11_B_s1_dev.csv reports/research/11_calendar25/gift/c11_B_s0.csv reports/research/11_calendar25/gift/c11_B_s1.csv"
SKIP_PYTEST=1 CAP_MIN=22 bash scripts/nebius/launch.sh $T "bash scripts/cycle14.sh" $R $F
HASH_NAME='*.csv' CAP_MIN=22 CUT_MIN=20 bash scripts/nebius/watch.sh $T runs/c14 $R
```
