# Cycle 13 — plan (pre-registered; no cycle-13 GPU result exists when this is written)

Branch `research/synthetic-generators`, from 37646b3. The reference is unchanged:
- **Recipe B** (`configs/train_c10_cal25.yaml`): calendar 25 %, CauKer 35 %, others 40 %.
- **Checkpoints** `runs/c11/c11_B_s{0,1}/last.pt`, evaluated with an inference context of 4096.
- **Test scores:** 0.7660 and 0.7683, mean 0.7671.

No GPU campaign is launched at this step. The user decides on the budget first (§7).

## 1. Step 1 — GluonTS check (CPU)

See `GLUONTS.md`. The bounded-memory re-scoring (`validate_gluonts.py stream`) has finished **61 of the 97 configs** × {B0, B1, T0, T1} + GluonTS Seasonal Naive (313 of 485 pairs, 305 in complete configs). It found no divergence: MASE ≤ 4.6e-8, WQL ≤ 1.2e-7, same denominator (≤ 3.6e-9), no missing or extra instance. Claude Code then stopped it on host memory pressure (WSL VM memory not returned to Windows). The 97-config aggregate is pending, with a resume command in `GLUONTS.md`. No earlier conclusion depends on it: every cycle decision compares dev scores computed by the same code.

## 2. Step 2 — diagnostic

See `DIAGNOSTIC.md`. The calendar gain over T is carried by the 6 bizitobs 10S configs:
- they account for 83 % (seed 0) and 64 % (seed 1) of the dev rel. MASE gap;
- the other 90 configs move by 0.2–0.5 %;
- a longer history (8192) does not help.

No general gap is supported. The 10S frequency of calendar is a component modelled after bizitobs.

## 3. Hypothesis and arm

**H13.** B's gain over T is carried by the 10S component of the calendar generator: hourly flat-top job windows, P = 360. Its share of training episodes rises from 0.55 % in T to 1.39 % in B. B's gain does not come from calendar's general structure.

**Arm N** (`configs/train_c13_N.yaml`) is B with one mechanism changed: the calendar generator no longer draws 10S.
- Its weight is spread over the other frequencies in proportion to `FREQ_P` (renormalized by `choose`, with the context filter unchanged).
- Family shares, the other generators, lengths, augmentations, model, loss, optimizer, budget and evaluation are those of B.

**Verified on the synthetic replay** (`synth_N.md`, `synth/synth_N.csv`, same 128,000 sample ids as `synth_B.csv`):
- **Family draw:** identical per sample id; calendar share 25.06 % in both.
- **10S share:** 0, against 5.5 % of calendar in B.
- **Other calendar frequencies:** each × 1.045–1.079. The spread comes from the context filter, since 10S was only allowed for L ≥ 540.
- **Episodes that change:**
  - autoregressive, CauKer, complex_periodic, events_counts, gaussian_process, regime_sde and trend_seasonal are unchanged (equal up to float rounding);
  - composite changes in 7.0 % of episodes, because it composes the configured calendar generator;
  - calendar changes in 23.7 %: inverse-CDF re-mapping of the frequency draw, and every former 10S episode becomes 5T.
- **Unit test:** `tests/data/test_generators.py::test_cycle13_config_without_10s`.
- **Compatibility** (`compat.log`):
  - only `stage` and `univariate_generators.calendar_seasonal` differ from B, and the effective mix is identical;
  - the code and the config chain are unchanged since 7857d33, from which B was trained;
  - the init checkpoints have the same sha256 as B's: s0 fec6dbaf…6723bc2, s1 dc64a60a…789867ac.

## 4. Comparison

**Controls**, reused without retraining:
- B0 and B1: same init per seed, same 1M-episode budget, same procedure, code and evaluation.
- T0 and T1 (calendar 10 %): give the size of the calendar effect.

N is **not** a continuation of B. Like T, B, D and E, it starts from the ctx2 long checkpoint of each seed (`runs/r09/r09_ctx2_s{0,1}_long/last.pt`). So no extra-compute confound exists, and B needs no matching continuation.

| | value |
|---|---|
| start | `runs/r09/r09_ctx2_s{s}_long/last.pt` (`--init-from`, weights only, new optimizer) |
| training | 1,000,000 episodes, batch 64 (15,625 steps), lr 3e-4, warmup 200, cosine to 0.1, `scripts/run_cycle10.sh cont` |
| evaluation | dev (96 configs) with `--max-context 4096 --full-horizon --batch-size 256`; test only through the replacement rule |
| seeds | N0 (pilot), then N1 (confirmation) |

## 5. Decision rules (`scripts/gate_cycle13.py`, fixed now)

**Statistics.** For each seed s:
- r10_s: paired dev MASE ratio N_s / B_s over the 6 dev 10S configs (geometric mean);
- g_s: the same ratio for T_s / B_s, i.e. s0 1.1394, s1 1.0402;
- ro_s: the paired ratio N_s / B_s over the other 90 configs, against T/B there of 1.0019 and 1.0048.

**Pilot (N0, indicative only).**
- "10S-carried" if r10_0 ≥ 1.0697; "not 10S-carried" if r10_0 ≤ 1.0348; otherwise "undecided".
- Seed 1 runs in every case: the 10S scores of one recipe differ by up to 13 % between seeds, so one seed cannot decide.
- The pilot stops the cycle only for a suspect run: N0 dev rel. MASE > T0's + 0.003, i.e. > 0.7669.

**Confirmation (N0 + N1).**
- R10 = √(r10_0 · r10_1) and G = √(g_0 · g_1) = 1.0887.
- **"10S-carried"** if R10 ≥ 1 + ½(G − 1) = **1.0443** and r10_s > 1 on both seeds.
- **"not 10S-carried"** if R10 ≤ 1 + ¼(G − 1) = **1.0222**.
- Otherwise "undecided".
- Ro = √(ro_0 · ro_1) is reported with a 95 % bootstrap interval over the 90 configs.

**Replacement of B** (independent of the classification; same rules as cycles 10–12):
- N_s dev rel. MASE ≤ B_s − 0.003 and dev rel. WQL ≤ B_s's on both seeds, i.e. ≤ 0.7534 and ≤ 0.7537;
- then test of N0 and N1: retained if the test seed-mean rel. MASE is < 0.7671.

**What each outcome means** (written now):
- **10S-carried:** calendar's benefit is dataset-specific coverage. Raising calendar further would be a per-dataset recipe, so this lever is closed. B stays the reference, since dropping a component that helps a benchmark is not a reason to change. The next cycle looks elsewhere.
- **Not 10S-carried:** calendar's general structure helps. A generalization lever becomes worth one cycle, e.g. a continuous primary period instead of 9 fixed ones.
- **Undecided:** say so; no follow-up on calendar without a third seed.

**Reporting** (`results.md`):
- N against B and against T, per seed;
- 10S vs other configs;
- short / medium / long, families, bizitobs / Web-CloudOps;
- `m4_hourly/H/short`, the B regression that is visible on dev.

No per-dataset recipe and no calibration on test.

## 6. Cost (model measured on cycle 12, same VM type and code)

Measured on cycle 12:
- create → queue start: 4.1 min;
- one 1M-episode continuation + dev evaluation: 11.0–11.2 min;
- test evaluation: 4.3 min;
- pull + sha256 + delete: 2.1 min.

Billed time runs from the create request to the end of the delete.

| path | VM minutes | L40S-h | cumulative (3.648 used) |
|---|---:|---:|---:|
| P1: pilot N0 only | 4.1 + 11.2 + 2.1 ≈ 17.4 | 0.29 | 3.94 (≤ 4) |
| P2: pilot + seed 1 (classification) | 4.1 + 2 × 11.2 + 2.1 ≈ 28.6 | 0.48 | **4.125** (> 4 by 0.125 h) |
| P3: P2 + test of N0 / N1 (only if the replacement rule passes) | 28.6 + 2 × 4.3 ≈ 37.2 | 0.62 | **4.268** (> 4 by 0.268 h) |

- **Left within the 4 L40S-h:** 0.352 h = 21.1 min.
- **No other authorization is documented.** The overrun accepted in cycle 12 ("c'est pas grave si ça tient pas") was scoped to the cycle-12 run and was not used. It is not carried over.
- **A preemption** costs ≈ 2–4 min of restart plus the work lost since the last checkpoint. The VM caps below stop the run at the budget whatever happens.

**Recommendation:** P2. The pilot alone (P1) cannot classify, because of seed noise on 10S. P2 needs **+0.125 L40S-h (≈ 7.5 min) beyond the authorized 4 L40S-h**. P3 would add 8.6 min more, and only if N beat B on both seeds, which is unlikely for an ablation.

## 7. Launch (ready, not run)

From `tsfm/` in WSL:
- The cloud ids are read from `~/.tsfm_nebius.env`, outside the repo.
- The Nebius token must be fresh: `nebius iam whoami --no-browser`.

```bash
CTL="reports/research/11_calendar25/gift/c11_B_s0_dev.csv reports/research/11_calendar25/gift/c11_B_s1_dev.csv \
     reports/research/11_calendar25/gift/c11_B_s0.csv reports/research/11_calendar25/gift/c11_B_s1.csv \
     reports/research/10_cycle_ctx2/gift/c10_T_s0_dev.csv reports/research/10_cycle_ctx2/gift/c10_T_s1_dev.csv"
R=reports/research/13_calendar_diagnostic
# P1 (within budget): pilot only
CAP_MIN=21 bash scripts/nebius/launch.sh c13-a "bash scripts/cycle13.sh" $R $CTL
CAP_MIN=21 CUT_MIN=18 bash scripts/nebius/watch.sh c13-a runs/c13 $R      # in the background
# P2 (needs +0.125 h): pilot + seed 1
CAP_MIN=32 bash scripts/nebius/launch.sh c13-a "SEED1=1 bash scripts/cycle13.sh" $R $CTL
CAP_MIN=32 CUT_MIN=29 bash scripts/nebius/watch.sh c13-a runs/c13 $R
# P3 (needs +0.268 h): same as P2 with CAP_MIN=41 CUT_MIN=38 (the test runs only if >= 15 min remain)
```

How the launch is protected:
- One preemptible VM. `create.sh` refuses to create a second one.
- `runs/DEADLINE` = creation + CAP_MIN, and the VM powers off at it, also after a preemption restart.
- The watcher restarts the VM after a preemption. At CUT_MIN it stops the queue, pulls the outputs, verifies their sha256, then deletes the VM and checks that no instance or disk is left.
- After the run:
  1. update the ledger from the Nebius audit trail;
  2. run `scripts/summarize_cycle13.py`, still to write once the outputs exist (it mirrors `summarize_cycle12.py` with the tables of §5);
  3. update DECISIONS.md.

## Amendment (2026-12-10, before launch, no cycle-13 GPU result known)

The user authorized path P2 ("oui j'autorise"), i.e. +0.125 L40S-h beyond the 4 L40S-h: total ≤ 4.125
L40S-h, so this VM may bill at most (4.125 − 3.648) × 60 = **28.6 min**.
- VM deadline `CAP_MIN=28` (powers off at creation + 28 min, also after a preemption restart);
  watcher cut `CUT_MIN=26` (stops the queue, pulls what exists, sha256, deletes).
- To fit, pytest runs locally before launch instead of on the VM (`SKIP_PYTEST=1`, saves ≈ 1.4 min):
  254 tests passed on the committed code (WSL, CPU). Expected path ≈ 2.7 + 2 × 11.2 + 2.1 ≈ 27.2 min.
- If the cut is reached before N1's dev evaluation, the classification is reported as pending with
  the missing step and its cost; no test is run (P3 not authorized). Decision rules unchanged.

```bash
SKIP_PYTEST=1 CAP_MIN=28 bash scripts/nebius/launch.sh c13-a "SEED1=1 bash scripts/cycle13.sh" $R $CTL
CAP_MIN=28 CUT_MIN=26 bash scripts/nebius/watch.sh c13-a runs/c13 $R
```
