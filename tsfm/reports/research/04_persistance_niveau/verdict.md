# 04 — Level-persistence prior (shock persists or decays, 20 % of regime_sde): verdict

**Decision: reject** (rule fixed in manifest.json before the results: reject if the pilot gate fails with R >= 1.00 and T > 0.97).

## Result (seed 0, best.pt, context <= 2048)

| measure (shock / n3ctrl) | ratio | 95 % CI |
|---|---|---|
| R, holdout_v2 median MASE (12 suites, 11,000 series) | **1.0006** | [0.9864, 1.0091] |
| holdout_v2 mean MASE | 0.9948 | — |
| holdout_v2 median SQL | 1.0012 | — |
| holdout_v2 targeted (regime_shift, random_walk) | 1.0028 | — |
| T, level-shock suite median MASE (2,000 series) | **1.0076** | [0.9794, 1.0322] |
| level-shock suite mean MASE / median SQL | 0.9932 / 0.9884 | — |

- **holdout_v2:** within run-to-run noise (about ±1 %). Guard OK: random_walk 0.998, short_context 0.977. short_horizon regresses (1.033) and regime_shift too (1.008).
- **Level-shock suite:** no gain on the median. Mean MASE and SQL gain about 1 %, below the 3 % targeted threshold.

### By shock age at the origin (level-shock suite, median MASE ratio, coverage [q0.1, q0.9] shock / control)

| age (steps) | persist | decay | all | coverage, all |
|---|---|---|---|---|
| 1-4 (n 52) | 0.996 | 0.884 | 1.025 [0.910, 1.202] | 67.3 % / 68.9 % |
| 5-16 (n 209) | 1.024 | 1.048 | 1.041 [0.958, 1.121] | 75.6 % / 77.9 % |
| 17-64 (n 739) | **0.914** [0.879, 0.984] | 1.058 [0.987, 1.119] | 0.996 | 78.6 % / 80.7 % |
| 65+ (n 1,000) | 1.014 | 0.997 | 1.008 | 78.6 % / 80.1 % |

- **The expected mechanism doesn't show up.** That mechanism was a ratio that falls with the shock age as observations discriminate between the two futures. Instead, at ages 17-64 the model gains on persistent shocks and loses on decaying ones. It has shifted toward "the level persists" rather than learning to tell the two apart.
- **Coverage drops slightly everywhere** (by about 2 points).
- **Right after a shock (ages 1-4), both models under-cover** (68 % for a nominal 80 %). The mixed future is not expressed as more uncertainty, and the prior doesn't change that.
- **Caveat:** the 1-4 bucket has only 52 series, so its intervals are wide.

## Run

Preempted once at about 18:49 UTC. It resumed from last.pt at step 43,000 and finished at step 62,500 (pipeline done 19:00 UTC). The level-shock suite was built on the VM (content 11803592dbeb).

## Cost

About 0.45 L40S-h for the pilot, at a median 2,441 ep/s (the control ran at 2,346). The prior adds no measurable cost.

## Levels

- Synthetic gain: no.
- GIFT and Timestral: not evaluated.

## Checkpoints (local `tsfm/runs/`)

| arm | file | SHA-256 |
|---|---|---|
| shock s0 | approach1/jepa_e0_n3_shock/best.pt | 0d730e6cbd9129123dc1abdfaa17de7e51fcb08aeca5530595477973ebccc5ad |
| shock s0 | approach1/jepa_e0_n3_shock/last.pt | 5826babf1c8399e44758a56be4e79d6cb2fc6e6a1a6b3239cd2c4a848017cbef |
| n3ctrl s0 | approach1/jepa_e0_n3_ctrl/best.pt | 69f336b4e9e2e6d7f5ba91700e7b775e7834d2fadb083ee98a73768b2dc7977a |

## Next

The three experiments of the protocol are done. All are rejected, as are 00 (causal) and 02 (depth). None moves R beyond noise. The campaign needs a new direction, to be decided with the user.
