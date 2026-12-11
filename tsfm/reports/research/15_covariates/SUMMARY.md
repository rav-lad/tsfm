# Cycle 15 — past covariates and synchronized channels: feasibility, prototype, decision

Asked on 2026-12-11 after cycle 14 (B at context 4096 stays the reference). Local CPU only: no VM,
no GPU spending (cumulative unchanged: 4.792 of 4.979 L40S-h). No GIFT score of any new model was
computed; test labels were not read.

**Decision: do not launch a GIFT campaign for this variant.** The data offer real auxiliary
information on half of the aggregate, but the minimal module (fusion on frozen B) receives it without
learning to use it: on synthetic data where a linear model gains 29 % on the informed steps, the
module gains 1.6 %, spread uniformly instead of concentrated where the information is. The step-4
condition ("if the prototype is convincing") is not met, so no campaign plan was written.

## 1. Potential in our data (`inventory.md`, `probe.md`; dev split only)

| | configs | share of the aggregate | datasets |
|---|---:|---:|---:|
| auxiliary information present | **47 / 97** | **48.5 %** | 9 / 28 |
| several target channels of one record | 43 | | ett1, ett2, jena_weather, bitbrains ×2, bizitobs ×3 |
| past_feat_dynamic_real | 24 | | m_dense (7), bitbrains (5), bizitobs (2-35) |
| by term | short 21 / 55, medium 13 / 21, long 13 / 21 | | |

- Channels of one system are recovered from the arrow record itself: `<item>_dim<d>` rows share item id,
  start and length, and the past covariates have the target's length. At each origin, the auxiliary
  history is the target's history (dev median 75 to 68,576 points), almost fully observed
  (bitbrains_rnd 84 %, the others ≥ 95 %).
- Not grouped: panels of separate systems (electricity, solar, LOOP_SEATTLE, SZ_TAXI, M4, ...). For
  kdd_cup_2018 and temperature_rain, the station key is missing from the rows, so the grouping
  cannot be recovered.
- Arithmetic scenarios on B's test mean (0.7671 / 0.5366), with the gain on covered configs only:
  - 10 % gain → 0.7289 / 0.5099 (factor 0.950);
  - 20 % gain → 0.6885 / 0.4817 (factor 0.898).
- **Presence is not usefulness.** A model-free probe on the dev windows (in-context ridge, last
  4096 points) tests this. Its ratios are MAE ratios, < 1 = better:

| | ratio | configs significantly better / worse |
|---|---:|---:|
| all auxiliaries vs own history | 1.032 | 8 / 12 |
| all auxiliaries vs the same channels shifted (alignment broken) | 0.871 | — |
| at most one auxiliary channel, chosen on an inner holdout, vs own history | **0.988** | 11 / 5 |

  Information is present, mostly in bizitobs (0.92-0.93) and l2c, and absent in ett2 (1.08). But
  exploitable gains with a simple learner are about 1 % on the covered configs. That is about 0.6 % on
  the aggregate: below the 10 % scenario, close to the pilot margin (−0.003 MASE ≈ 0.4 %).

Feasibility was judged favourable enough for a minimal CPU prototype (large coverage, information
present), with the warning that the expected gain was small.

## 2. The single variant (`src/tsfm/models/aux_fusion.py`)

- **Architecture.** B's encoder (frozen, shared weights) encodes each auxiliary channel over its last
  1024 points. One cross-attention block lets every target history patch read every auxiliary patch,
  with RoPE on positions counted from the common origin. Its output projection starts at zero, it is
  followed by a SwiGLU, and the result is added to B's encoder output before B's frozen predictor and
  quantile head.
- **Parameters.** B 4,247,904 (frozen) + fusion 442,944 = **4,690,848** total, ≤ 5,000,000. The count
  does not depend on the number of channels. The weights are shared across channels and there is no
  channel embedding, so the module is invariant to channel order (tested).
- **Exactly B without auxiliary input.** A target without an observed auxiliary channel is never
  passed through the module, and a batch without any runs B's own forward (`hook=None`; the base code
  path is unchanged). Bit-identical to B (tested): on tiny and real B models; on GIFT ett1/W and
  bizitobs_l2c/H, against `model_predictor`; and on the synthetic sets after training.
- **Quantiles.** B's head is unchanged (anchored median, cumulative softplus widths), so quantiles
  stay ordered.
- **Causality.** Every channel is read through `input_values[..., :origin]`, the target's cut. A test
  sets random future values and masks for the target and the auxiliary channels; the forecasts stay
  bit-identical (also checked after training). `load_aux` cuts each GIFT auxiliary channel at the
  instance's `cut` and checks that the record matches the task's context.
- **Normalization and masks.**
  - Normalization, per channel: median/MAD on the visible history (collate), then B's mean/std +
    asinh on the observed points of the auxiliary window.
  - Masks: a patch token counts only if it holds an observed point; padding and missing values never
    enter.
- **Symmetric averaging.** The whole episode is negated, (x, A) → (−x, −A), which preserves relations
  with odd f.
- **Same targets, instances, labels and denominators.** `load_task` and `score` are used unchanged.
- **Global resource limit.** At most 8 auxiliary channels per target, chosen by |corr| of first
  differences with the target over the window (history only, tested), each over the last 1024
  points. No per-dataset setting.
- **Measured cost** (CPU forward, 32 targets, context 4096; `cost.json`), relative to B:

  | auxiliary channels | 0 | 1 | 2 | 4 | 8 | 16 (capped to 8) |
  |---|---:|---:|---:|---:|---:|---:|
  | cost vs B | 1 | 1.35 | 1.36 | 1.50 | 2.38 | 2.43 |

  In general: B + n_aux encoder passes over 64 patches + cross-attention P × 64·n_aux.

## 3. Synthetic check (`synthetic.json`, `synthetic_diag.json`, `synthetic_ceiling.json`)

**Data.** The existing multivariate generator, not a new one. Its univariate sources are B's mix.
Context 512, horizon 32, one target, 1-3 past covariates. Train split `train/c15_aux` and validation
split `val_id/c15_aux` are disjoint random streams. Validation uses 512 episodes per set:

| set | what it contains |
|---|---|
| `info` | lag operator R2, y = base + a·z_{t−τ}, τ in 1..32, strong effect: steps h ≤ τ depend on covariate values absent from the target's history |
| `indep` | null tasks, every covariate is a decoy |
| `shuffled` | `info` targets with another episode's covariates |
| `none` | `info` targets without covariates |

**Training.** Fusion only, 3,000 steps × 32 = 96,000 episodes; 23 min, 0.70 GB peak RSS. Trained on
2/3 `info` and 1/3 `indep`.

| set | B + fusion / B, pinball (paired, 95 %) | h ≤ τ | h > τ |
|---|---|---:|---:|
| info | **0.985 [0.978, 0.991]** | 0.986 | 0.984 |
| indep | 1.004 [0.997, 1.011] | | |
| shuffled | 0.997 [0.992, 1.002] | 0.996 | 0.995 |
| none | 1 (bit-identical) | 1 | 1 |

- **Receives:** yes. At initialization the forecast equals B on all four sets, and the gradient on the
  zero output projection is non-zero (4.35). After training, perturbing the last two auxiliary
  patches moves the quantiles (mean |Δ| 0.11).
- **Learns to use it:** barely.
  - **Information available.** On the first 256 `info` episodes (same normalized scale), the
    in-context ridge with covariates beats the ridge without them by 19 % overall and **29 % on
    h ≤ τ**. It beats B by 18 % on h ≤ τ.
  - **What the fusion does.** It improves B by 1.6 %, as much on h > τ as on h ≤ τ: no sign that it
    learned the lag mechanism. The training loss stayed flat (0.1505 → 0.1503).
  - **Optimization diagnostic** (lr 3e-3, `info` only, 1,500 steps; not a new variant): info 0.994
    [0.987, 1.002], `indep` degraded by 2.8 %. A larger step size does not fix it.
- Synthetic results are not evidence of transfer to GIFT in either direction.

## 4. Campaign

Not prepared, because the prototype is not convincing. Rough campaign cost, for reference only
(GPU training not measured):
- covered dev configs cost 24 s of B predictor time per pass on L40S (c14), × 2.4 with 8 channels;
- test: 64 s × 2.4 per seed;
- with training of about 100k episodes per seed and the B rows reused for the 50 uncovered configs:
  pilot ≈ 12 VM min (0.20 L40S-h), full campaign ≈ 24 VM min (0.40 L40S-h).

That exceeds the 0.187 L40S-h left under the 4.979 ceiling.

## 5. Limits

- The probe is linear and per-instance, so it bounds neither what a network could extract nor what
  it cannot.
- One architecture (frozen B, fusion before a frozen predictor), one seed, a short CPU training.
- What the results suggest, without proof: B's frozen patch representations and frozen predictor are
  a poor channel for point-level lagged information. A variant that reads raw auxiliary values or
  trains the predictor would be a different, larger experiment.
