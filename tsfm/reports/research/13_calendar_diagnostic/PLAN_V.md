# Cycle 13 — arm V: keep only the motif drift that the history can show

**Outcome (2026-12-11): pilot V0 failed the MASE threshold (0.757523 > 0.753375); campaign stopped, B kept (SUMMARY_V.md).**

Follows DIAG_M.md. **Authorized by the user on 2026-12-11: the full campaign, each step conditional on the
previous one passing, at most 40 VM minutes and a cumulative ceiling of 4.979 L40S-h** (section "Authorization
and budget"). Sections 1 to 5 below were added before launch, at the user's request; they change no criterion.

## 1. Exact definition of V

### Condition as implemented

`src/tsfm/data/generators/calendar_seasonal.py`, `_motif_drift` (called only for intraday frequencies other
than 10S, and only when `motif_drift` is configured):

```python
    sub = np.random.default_rng([0xC13D, int(key) % 2**63])
    if sub.random() >= cfg.get("p", 0.5):
        return None
    lo, hi = cfg.get("tau", (2.0, 30.0))
    tau = float(np.exp(sub.uniform(np.log(lo), np.log(hi))))  # cycles between anchors
    rho = float(sub.uniform(*cfg.get("rho", (0.3, 1.0))))  # share of a new shape in each anchor
    if cfg.get("visible") and tau > context_length / (2.0 * period):
        return None  # arm V: fewer than two anchors in the history
```

In words: an episode drawn for drift in M (probability p = 0.5) keeps its drift in V iff
`C / P >= 2 tau`, i.e. the context spans at least two anchor spacings. C is the `context_length` argument
of the generator, P the period of the primary cycle in steps and tau the latent number of cycles between
two anchor shapes.

### Only information available at the forecast origin

- `context_length` is the episode's context L: `SyntheticEpisodeSource._episode` calls
  `gen.sample(rng, length, L)` and the sampler cuts `values[origin - L : origin + H]` with the same L
  (checked on 8,000 episodes: `scripts/diag_c13V_visibility.py`). The augmentations act on values only
  (scale, offset, sign flip, noise, outliers), so P in steps is unchanged.
- P depends only on the frequency; tau is a latent parameter drawn before any value of the series.
- The condition reads none of: the horizon H, the future values, the anchor shapes (drawn after the
  test), the anchor phase `sub.uniform(0, 1)` (drawn after the test), rho, or the series length.
  Any window of at least 2 tau cycles contains one complete glide between two consecutive anchors,
  whatever the phase. Once the condition holds, the window position is irrelevant.
- Limits, stated rather than corrected:
  - tau is a property of the whole process, so it also governs the future. The selection depends on
    the timescale of the process, not on any future realization.
  - "Visible" is a count of anchor spacings, not a measure of detectability. A small rho can leave a
    visible drift faint.
  - History missingness (sparse in 20 % of episodes, block in 10 %) can hide some context points. The
    condition ignores it.

### Effective share of drift episodes (`visibility_V.md`, 8,000 calendar episodes per stream)

Same sample ids in both training streams, family forced to calendar_seasonal; L, H, slack, cut,
augmentations and missingness as in training.

Checks:
- V's 1,485 drift episodes are exactly M's drift episodes with `L / (P tau) >= 2`, with identical values.
- The non-drift episodes are B's (`check_compat_c13V.py`: True for B and M, rerun on 2026-12-11).

| share | M | V |
|---|---:|---:|
| drift / all training episodes (calendar = 25 % of the mix) | 8.4 % | 4.6 % |
| drift / calendar episodes | 33.5 % | 18.6 % |
| drift / eligible episodes (intraday, not 10S) | 50.4 % | 27.9 % |
| V drift episodes / M drift episodes | | 55.3 % |

Drift share of eligible episodes, by context bucket (the config's buckets) and by horizon:

| context L | M | V | V / M |
|---|---:|---:|---:|
| 32-512 | 51.8 % | 11.1 % | 0.21 |
| 513-2048 | 49.5 % | 27.6 % | 0.56 |
| 2049-4096 | 49.6 % | 37.8 % | 0.76 |
| 4097-8192 | 52.1 % | 46.8 % | 0.90 |

| horizon H | 24 | 48 | 96 | 192 | 336 | 720 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M | 51.5 % | 55.2 % | 48.1 % | 48.9 % | 52.4 % | 49.8 % | 49.2 % |
| V | 26.7 % | 27.4 % | 27.7 % | 25.2 % | 29.1 % | 28.4 % | 31.0 % |

By frequency (V / eligible): 5T 10.5 %, 10T 19.3 %, 15T 22.3 %, 30T 35.5 %, H 38.6 % (M: 49-54 % for
each). The full context × horizon table is in `visibility_V.md`.

### What V changes, and what a gain would mean

V modifies **both** the exposure to drift (8.4 % → 4.6 % of training episodes; median tau 7.5 → 5.3) **and**
the relation between the drift and the history:
- In M, drift is independent of the context length and the frequency.
- In V, drift is three to four times more frequent with long contexts and coarse intraday frequencies than
  with short contexts or 5T.
- Every V drift is visible in its context.

We test this recipe to improve the scores. A gain will **not** be attributed automatically to better
detection of drift: the dose and the history dependence are confounded by design. No extra control arm
is run in this campaign (user's decision). The synthetic diagnostic of section 4 explains the result. It
does not decide anything.

## Hypothesis

M's cost on stationary calendar series comes from the drifting episodes whose history does not show the drift.

- In M, 45 % of drifting episodes hold fewer than two anchors in their context (31 % have no complete anchor change). Their target drifts away from a history that looks stationary.
- The best response to such targets is to hedge on every intraday calendar series. That matches M0's signature on the fixed synthetic set:
  - the same gain where the drift is visible (0.981) and where it is not (0.985);
  - intervals widened by 5-6 % with or without drift;
  - a loss on stationary series even with ≥ 60 cycles in context.

If drift is kept only where it is identifiable, the model can learn to *detect* it. It should then keep its gain on visible drift and stop paying on stationary series.

## Single modification

`configs/train_c13_V.yaml` is M's config plus `visible: true` in `motif_drift`. In `calendar_seasonal._motif_drift`:
- p, τ and ρ are drawn exactly as in M, from the same sub-stream and in the same order.
- When `tau > C / (2 P)` (fewer than two anchors in the generator's context), the episode gets no drift.

Consequences:
- V's drifting episodes are the subset of M's whose drift is visible, **bit-identical** to M's. The dropped ones are identical to B.
- Mix, architecture, loss, budget and everything else are as in B and M.

Verification (local CPU):

| check | result |
|---|---|
| `tests/data/test_generators.py::test_cycle13_motif_drift_visible` | passes |
| full suite | 256 passed |
| `scripts/check_compat_c13V.py` | B's and M's training streams identical to hashes recorded before the code change (`compat_V_ref.json`) |
| `visibility_MV.txt` (3,000 calendar episodes of each training stream, measured on the final episode context) | see below |

| stream | drifting episodes | share with < 2 anchors in context | τ median |
|---|---:|---:|---:|
| M | 991 | 45 % | 7.5 |
| V | 542 | 0 % | 5.3 |

**Known confound: dose.** V has 55 % of M's drifting episodes: removing the unidentifiable ones removes drift. The V-vs-M contrast therefore mixes "only identifiable drift" with "less drift". The secondary readout below is fixed in advance to separate the two readings. A half-dose of M would shrink the stationary loss and the drift gain *together*, while the hypothesis predicts the stationary loss falls much more than the gain on visible drift.

## Control, start, budget

| item | value |
|---|---|
| control | B (cycle 11), reused, not retrained: its stream is unchanged (compat check) |
| exact B dev / test scores | B0 dev 0.756375 / 0.601883; B1 dev 0.756739 / 0.604219; B mean test 0.767116 / 0.536648 |
| mechanism comparator (not decisive) | M0 (exists; same seed) |
| start checkpoint | `runs/r09/r09_ctx2_s{s}_long/last.pt`, the same as B{s} and M{s} |
| training budget | 1M episodes, batch 64, lr 3e-4, warmup 200, cosine; same driver `run_cycle10.sh cont` |
| evaluation | `--max-context 4096 --full-horizon`; dev 96 configs, test 97 |

## 2-4. Decision criteria (fixed before launch; identical to arm M; confirmed by the user on 2026-12-11)

**Decisive (dev, then test):**
- **Pilot V0** (same start checkpoint, budget and settings as B0):
  - continue only if V0 dev rel. MASE ≤ B0 − 0.003 (0.753375) **and** V0 dev rel. WQL ≤ B0 (0.601883);
  - otherwise stop and keep B. Doing better than M0 is not enough. Do not run V1 to compensate.
- **Confirmation V1** (only if the pilot passes; same paired protocol against B1):
  - V1 MASE ≤ B1 − 0.003 (0.753739) and WQL ≤ B1 (0.604219);
  - otherwise keep B and do not run the test.
- **Test** (only if both seeds pass): retained if the mean test MASE of V0 and V1 is strictly below 0.767116 and the mean test WQL ≤ 0.536648.
- The gate (`gate_cycle13M.py`) recomputes B's scores from B's csv files at full precision; the
  thresholds above are those values rounded to 6 decimals.
- Report each seed, horizon and family groups, the DRIFT group, 10S, and the B-regression configs (`gate_cycle13M.py` with `GATE13_ARM=V`, `summarize_cycle13M.py`).

**Section 4 diagnostic (explanatory, not decisive; local CPU after the pull; it changes no criterion or
parameter).** B0, M0 and V0 on the fixed synthetic set, split into four sets fixed before launch in
`scripts/diag_c13V_compare.py`:
- no drift (CAL_B);
- visible drift (CAL_DRIFT with ≥ 2 anchors in the context);
- invisible drift (CAL_DRIFT, < 2 anchors);
- controls (10S and the non-calendar families).

For each set, by horizon and by context, it reports pinball and MAE for the three models and the paired
ratios V0/B0, M0/B0 and V0/M0 with bootstrap 95 % intervals. The script was dry-run on M0's scores
standing in for V0, and that output was deleted. It also prints the reading below, defined earlier:

**Secondary reading, mechanism (not decisive).** On the fixed synthetic set (`m_eval/episodes.npz`, unchanged), pinball V0/B0:

| reading | CAL_B (stationary) | CAL_DRIFT visible subset (≥ 2 anchors) |
|---|---|---|
| "identifiability supported" | ≤ 1.005 | ≤ 0.985 |
| "dose-like" | > 1.005 | > 0.985 |
| mixed | anything else | |

Reported alongside: CONTROL and 10S V0/B0, the 10-90 % width, and the same tables against M0.

Commands:
1. `diag_c13M_synth_eval.py eval --model V0`
2. `diag_c13M_synth_eval.py report --cand V0` (writes `m_eval/report_V0.md`)
3. `diag_c13M_width.py V0` (now takes model names; the other models' widths are kept)
4. `diag_c13V_compare.py` (writes `m_eval/compare_BMV.md`)

## Cost

| | nominal | with margin |
|---|---:|---:|
| pilot only (setup 2.7 + V0 train/dev 11.2 + pull/delete 2.1 min) | 16.0 min = 0.267 L40S-h | arm M's actual run, with one preemption, took 19.2 min |
| full campaign (setup + V0 + V1 + test 2 × 4.3 + pull/delete) | 35.8 min = 0.597 L40S-h | |
| local CPU (pytest done; V0 synthetic eval) | about 1 min | |

Budget options:
- **(a) Pilot only:** CAP_MIN 20, CUT_MIN 18, no SEED1/TEST. This fits the 0.348 h left under the 4.660 ceiling. If the pilot passed, the confirmation would remain pending and need another authorization (≈ 0.33 h).
- **(b) Full campaign:** CAP_MIN 40, CUT_MIN 38, `SEED1=1 TEST=1`. Up to 0.667 h, i.e. a cumulative ceiling of about 4.98 L40S-h, above the current 4.660.

## Authorization and budget (2026-12-11)

The user authorized the full campaign with these rules:
- At most 40 VM minutes, and a cumulative ceiling of 4.979 L40S-h, i.e. 4.312 + 0.667 h = 40.0 min.
- Every attempt, preemption, creation, evaluation and recovery counts against both.
- Time for the pull and the deletion is reserved inside the cap.

Settings:
- `CAP_MIN=38`: the VM powers itself off 38 min after creation (`runs/DEADLINE`).
- `CUT_MIN=36`: the watcher stops the queue, pulls, checks the sha256 and deletes the VM and its disk. The
  pull and delete took 2.1 min on arm M.
- The ledger counts from the create request to the end of the delete.
- The queue's own guards in `cycle13V.sh` were raised by 2 min before launch, to fit the watcher cut at
  `DEADLINE − 2`: V1 starts only with ≥ 16 min left (was 14); the test starts only with ≥ 13 min left
  (was 11; nominal need 2 × 4.3 min).
- A step that does not fit is reported as pending. It is not run.
- Nominal timeline: setup 2.7, V0 done +11.2, V1 done +11.2, test +8.6, pull/delete +2.1, i.e. about
  36 min.

Close-out:
- The GluonTS validation (GLUONTS.md) and the resume checks (DIAG_M.md) are reused, not redone.
- No other variant is launched automatically.
- Local commit only, no push.

## Reproducible commands (WSL, repo root; one preemptible L40S VM, Nebius only)

```bash
R=reports/research/13_calendar_diagnostic; T=c13v-a
CTL="reports/research/11_calendar25/gift/c11_B_s0_dev.csv reports/research/11_calendar25/gift/c11_B_s1_dev.csv reports/research/11_calendar25/gift/c11_B_s0.csv reports/research/11_calendar25/gift/c11_B_s1.csv"
PYTHONPATH=src python -m pytest -q tests          # local, before launch
python scripts/check_compat_c13V.py check         # B and M streams unchanged
python scripts/diag_c13V_visibility.py 8000      # section 1 shares
# authorized full campaign (2026-12-11)
SKIP_PYTEST=1 CAP_MIN=38 bash scripts/nebius/launch.sh $T "SEED1=1 TEST=1 bash scripts/cycle13V.sh" $R $CTL
CAP_MIN=38 CUT_MIN=36 bash scripts/nebius/watch.sh $T runs/c13V $R
# after the pull (local CPU)
python scripts/diag_c13M_synth_eval.py eval --model V0 && python scripts/diag_c13M_synth_eval.py report --cand V0
python scripts/diag_c13M_width.py V0 && python scripts/diag_c13V_compare.py
```

The watcher pulls the files, verifies the sha256, and deletes the VM and disk. The same protocol applied to arm M.
