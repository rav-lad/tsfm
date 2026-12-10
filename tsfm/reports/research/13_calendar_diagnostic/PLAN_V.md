# Cycle 13 — arm V: keep only the motif drift that the history can show (prepared, NOT run)

Follows DIAG_M.md. No VM has been created for this arm, and running it needs a new authorization (cost below).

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

## Decision criteria (fixed before launch; identical to arm M)

**Decisive (dev, then test):**
- **Pilot V0:** continue only if V0 dev rel. MASE ≤ B0 − 0.003 (0.753375) **and** V0 dev rel. WQL ≤ B0 (0.601883). Otherwise stop and keep B. Do not run V1 to compensate.
- **Confirmation V1** (only if the pilot passes and it is authorized): V1 MASE ≤ B1 − 0.003 (0.753739) and WQL ≤ B1 (0.604219).
- **Test** (only if both seeds pass): retained if the mean test MASE of V0 and V1 is strictly below 0.767116 and the mean test WQL ≤ 0.536648.
- Report each seed, horizon and family groups, the DRIFT group, 10S, and the B-regression configs (`gate_cycle13M.py` with `GATE13_ARM=V`, `summarize_cycle13M.py`).

**Secondary, mechanism (not decisive; local CPU after the pull).** On the fixed synthetic set (`m_eval/episodes.npz`, unchanged), pinball V0/B0:

| reading | CAL_B (stationary) | CAL_DRIFT visible subset (≥ 2 anchors) |
|---|---|---|
| "identifiability supported" | ≤ 1.005 | ≤ 0.985 |
| "dose-like" | > 1.005 | > 0.985 |
| mixed | anything else | |

Reported alongside: CONTROL and 10S V0/B0, the 10-90 % width, and the same tables against M0. Commands: `diag_c13M_synth_eval.py eval --model V0`, then `report --cand V0`; writes `m_eval/report_V0.md`.

## Cost

| | nominal | with margin |
|---|---:|---:|
| pilot only (setup 2.7 + V0 train/dev 11.2 + pull/delete 2.1 min) | 16.0 min = 0.267 L40S-h | arm M's actual run, with one preemption, took 19.2 min |
| full campaign (setup + V0 + V1 + test 2 × 4.3 + pull/delete) | 35.8 min = 0.597 L40S-h | |
| local CPU (pytest done; V0 synthetic eval) | about 1 min | |

Budget options:
- **(a) Pilot only:** CAP_MIN 20, CUT_MIN 18, no SEED1/TEST. This fits the 0.348 h left under the 4.660 ceiling. If the pilot passed, the confirmation would remain pending and need another authorization (≈ 0.33 h).
- **(b) Full campaign:** CAP_MIN 40, CUT_MIN 38, `SEED1=1 TEST=1`. Up to 0.667 h, i.e. a cumulative ceiling of about 4.98 L40S-h, above the current 4.660.

## Reproducible commands (WSL, repo root; one preemptible L40S VM, Nebius only)

```bash
R=reports/research/13_calendar_diagnostic; T=c13v-a
CTL="reports/research/11_calendar25/gift/c11_B_s0_dev.csv reports/research/11_calendar25/gift/c11_B_s1_dev.csv reports/research/11_calendar25/gift/c11_B_s0.csv reports/research/11_calendar25/gift/c11_B_s1.csv"
PYTHONPATH=src python -m pytest -q tests          # local, before launch
python scripts/check_compat_c13V.py check         # B and M streams unchanged
# (a) pilot only
SKIP_PYTEST=1 CAP_MIN=20 bash scripts/nebius/launch.sh $T "bash scripts/cycle13V.sh" $R $CTL
CAP_MIN=20 CUT_MIN=18 bash scripts/nebius/watch.sh $T runs/c13V $R
# (b) full campaign instead
# SKIP_PYTEST=1 CAP_MIN=40 bash scripts/nebius/launch.sh $T "SEED1=1 TEST=1 bash scripts/cycle13V.sh" $R $CTL
# CAP_MIN=40 CUT_MIN=38 bash scripts/nebius/watch.sh $T runs/c13V $R
# after the pull (local CPU)
python scripts/diag_c13M_synth_eval.py eval --model V0 && python scripts/diag_c13M_synth_eval.py report --cand V0
```

The watcher pulls the files, verifies the sha256, and deletes the VM and disk. The same protocol applied to arm M.
