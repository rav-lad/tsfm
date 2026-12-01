# TSFM Research Roadmap — Towards Sub-0.800 GIFT-Eval

## 1. Research objective

Develop a small, computationally efficient Time Series Foundation Model (TSFM) capable of competitive zero-shot forecasting using exclusively synthetic training data.

### Primary objectives

- Achieve a GIFT-Eval relative MASE strictly below **0.800**.
- Target approximately 5 million trainable parameters.
- Preserve the synthetic-only training approach.
- Support probabilistic forecasting.
- Support long-horizon forecasting without autoregressive rollout.
- Maintain strong generalization across frequencies, domains, context lengths and forecast horizons.
- Eventually submit the model to the official GIFT-Eval leaderboard.

### Competitive references

| Model | Parameters | GIFT-Eval MASE |
|---|---:|---:|
| TimeH2O-v1-tiny | 5.8M | 0.687 |
| Timestral-5M | ~5M | 0.705 |
| Target | ~5M | < 0.800 |
| Chronos-Bolt-Small | 48M | 0.822 |
| Current E0 V6 | 4.25M | 0.865 |
| YingLong-6M | 6M | 0.880 |
| Seasonal Naive | — | 1.000 |

External scores are reference values and should be verified against the official benchmark before publication. Some competing models use real-world training data, making direct comparisons of training efficiency imperfect.

---

## 2. Current state of the project

The best-performing model is currently `jepa_e0_v6`.

### Architecture

- Architecture: E0, without JEPA latent prediction loss.
- Parameters: 4.25M.
- Hidden dimension: 192.
- Encoder: 6 bidirectional Transformer blocks.
- Predictor: 3 Transformer blocks.
- Attention heads: 3.
- FFN dimension: 512.
- Patch size: 16.
- Input embedding: residual MLP.
- Output head: residual MLP.
- Maximum training context: 2048.
- Maximum forecast horizon: 1024.
- Nine quantiles: 0.1 to 0.9.
- Non-crossing quantiles by construction.
- Explicit last-observation anchoring.
- Direct multi-horizon forecasting.
- Median/MAD normalization.
- Symmetric averaging at inference.

The median forecast is parameterized as:

`median_forecast = last_observed_value + learned_offset`

The remaining quantiles are constructed using cumulative positive widths.

### Current performance

| Metric | E0 V6 |
|---|---:|
| Relative MASE | 0.865 |
| Short horizon | 0.846 |
| Medium horizon | 0.874 |
| Long horizon | 0.908 |
| Relative WQL | 0.603 |
| RW probe L=128 | 1.19 |
| RW probe L=512 | 1.07 |
| RW probe L=1024 | 1.08 |

The primary objective requires approximately a 7.5% relative reduction in global forecasting error.

### Current training configuration

- Dataset: `train_v6`.
- Training episodes: 4M.
- Batch size: 64.
- Optimization steps: 62,500.
- Optimizer: AdamW.
- Learning rate: 1e-3.
- Warmup: 500 steps.
- Scheduler: cosine decay to 0.1 × initial LR.
- Weight decay: 0.1.
- Gradient clipping: 1.0.
- Precision: FP32.
- Loss: pinball loss with per-series reduction.
- Checkpoint selection: synthetic validation MASE.

On a Nebius L40S, a 4M-episode experiment currently takes approximately 25 minutes, excluding evaluation and infrastructure overhead.

---

## 3. Lessons from previous experiments

Read the existing experiment journal before implementing anything.

| Experiment | Result | Interpretation |
|---|---:|---|
| V0 | 1.103 | Initial baseline |
| V1 long, symmetric | 0.963 | Shorter training contexts helped |
| V1 GPU, 30M episodes | 0.927 | Additional data helped V1 |
| V2 future tokens | 1.009 | Anchoring failure |
| E0 | 0.895 | Explicit anchoring and new predictor helped |
| E1 with JEPA | 0.911 | Worse real-world transfer |
| E0, 30M episodes | 0.891 | Limited benefit from additional volume |
| E0 V3 | 0.892 | Calendar generators improved specific frequencies |
| E0 V4 | 0.914 | Web/cloud generator failed |
| E0 V5 | 0.891 | Improved medium and long horizons |
| E0 V6 | 0.865 | Best overall data mixture |
| E0 V7 | 0.894 | Excessive AR/SDE weighting hurt |
| E0 V7b | 0.879 | Inverse square-root horizon weighting hurt |

### Established observations

1. Explicit level anchoring is essential.
2. Synthetic data distribution appears more important than raw data volume.
3. Direct forecasting is preferable to recursive rollout for long horizons.
4. JEPA improved synthetic validation but degraded GIFT-Eval performance in the tested configuration.
5. Symmetric averaging significantly improved V1.
6. Random-walk-like processes are important, but excessive representation hurts generalization.
7. Previously tested horizon-weighted losses did not improve global performance.
8. Previous context-length ensembles did not improve performance.
9. High-frequency datasets remain a major weakness.
10. Short horizons account for a substantial fraction of the gap with Timestral-5M.
11. Run-to-run variance has not yet been properly measured.

Do not repeat failed experiments without a new, explicit hypothesis explaining why the outcome should differ.

These observations are not all isolated causal conclusions: some historical experiments changed multiple variables simultaneously.

---

## 4. Relevant state-of-the-art research

Study the following publications and their actual implementations before reproducing their methods.

### Timestral — Mistral AI

Paper: https://arxiv.org/abs/2610.37585

Repository: https://github.com/mistralai/timestral

Relevant techniques:

- Decoupled Horizon Forecasting (DHF).
- Multiple forecast origins per training sequence.
- Dense forecasting supervision.
- Causal temporal attention.
- Gated attention.
- Long-context post-training.
- Non-crossing quantile prediction.
- Synthetic pretraining followed by mixed-data post-training.
- Input normalization and nonlinear transformations.

Main research question:

Can the model extract significantly more forecasting supervision from each generated sequence without increasing parameter count?

### TimeH2O — H2O.ai

Reference: https://h2o.ai/blog/2026/timeh2o-foundation-models

Relevant techniques:

- Flip equivariance.
- Multiple patch resolutions.
- Temporal causal synthetic generators.
- Dense forecasting supervision.
- Auxiliary next-patch prediction.
- Efficient sequence packing.

Main research question:

Can useful inductive biases and more efficient supervision improve small-model forecasting performance?

### TempoPFN

Paper: https://arxiv.org/html/2510.25502

Repository: https://github.com/automl/TempoPFN

Relevant techniques:

- Synthetic-only pretraining.
- Diverse synthetic generator families.
- Stochastic rhythm generators.
- Causal generative processes.
- Multi-scale signal generation.
- Ornstein–Uhlenbeck and SDE processes.
- Generator-level ablation studies.

Main research question:

Which missing synthetic processes would provide the largest improvements in real-world generalization?

### Zero-shot Forecasting by Simulation Alone — SarSim

Paper: https://arxiv.org/html/2601.00970v1

Relevant techniques:

- SARIMA-based synthetic generation.
- SARIMA-2.
- Additive and multiplicative stochastic seasonality.
- Non-Gaussian noise distributions.
- Multi-scale seasonal dynamics.

Main research question:

Can stochastic seasonal processes outperform or complement deterministic periodic generators?

### Chronos-2

Paper: https://arxiv.org/html/2510.15821v1

Repository: https://github.com/amazon-science/chronos-forecasting

Relevant techniques:

- Nonlinear input normalization.
- Long-context post-training.
- Synthetic data generation.
- Group attention.
- Future prediction tokens.
- Multivariate forecasting.

### Simons — Abel AI Lab

Repository: https://github.com/Abel-ai-lab/Simons

Research: https://abel.ai/research/introducing-simons/

Relevant techniques:

- Systematic experiments using small proxy models.
- Synthetic data generation.
- Input transformations.
- Optimizer and scheduler experimentation.
- Large-scale controlled ablations.

The reported importance of data and input transformations motivates prioritizing these components over increasing model size.

### Official benchmark

Repository: https://github.com/SalesforceAIResearch/gift-eval

Leaderboard: https://huggingface.co/spaces/Salesforce/GIFT-Eval

Use the official evaluation and aggregation implementations as the source of truth.

---

# 5. Phase 0 — Establish a reliable experimental foundation

Priority: Critical.

Before implementing new architectures, inspect the existing repository.

Relevant locations include:

- `src/tsfm/models/jepa.py`
- `src/tsfm/models/patch_v0.py`
- `scripts/probe_anchoring.py`
- `configs/`
- `runs/approach1/`
- `reports/gift_eval/approach1/`

Discover the actual training, generation and evaluation entry points rather than assuming filenames or CLI arguments.

## 5.1 Baseline reproducibility

Repeat E0 V6 with different seeds.

| Run | Configuration | Seed |
|---|---|---:|
| baseline_v6_seed0 | Existing reference | 0 |
| baseline_v6_seed1 | Identical | 1 |
| baseline_v6_seed2 | Identical | 2 |

Measure:

- Mean MASE.
- Standard deviation.
- Relative WQL.
- Performance by horizon.
- Performance by frequency.
- Random-walk probe.
- Training stability.

Do not assume improvements of 0.003–0.005 are meaningful until baseline variance is measured.

## 5.2 Audit the existing implementation

Check for:

- Future information leaking through normalization.
- Padding tokens participating in attention or loss.
- Incorrect attention masks.
- Incorrect patch alignment.
- Off-by-one errors at forecast origins.
- Incorrect handling of missing observations.
- Incorrect last-observation anchoring.
- Numerical instability on nearly constant series.
- Incorrect loss denominators.
- Unequal weighting caused by padding.
- Incorrect quantile inversion during symmetric averaging.
- Differences between local and official GIFT-Eval aggregation.
- Training and inference preprocessing inconsistencies.
- Low-precision issues in normalization and residual computations.

Previous experiments identified numerical problems involving BF16 and ROCm. Preserve FP32 as the reference until mixed precision has been independently validated.

## 5.3 Forecast horizon consistency

For the same history, request horizons of:

`16, 24, 48, 96, 192, 336, 720, 1024`

Compare the overlapping predictions.

For example:

`forecast(x, H=24)` versus `forecast(x, H=1024)[:24]`

A forecasting model should ideally produce similar marginal predictions for overlapping future timestamps.

The current bidirectional future-token predictor may depend on the number of future queries.

Measure:

- Median forecast disagreement.
- Quantile disagreement.
- Changes in calibration.
- Changes in short-horizon MASE on synthetic holdouts.

If inconsistency is substantial, investigate fixed-size future query sets or alternative future-token attention masks.

Do not assume that exact consistency is mandatory; determine whether the inconsistency harms forecasting performance.

## 5.4 Baseline failure analysis

Analyze the existing per-configuration evaluation results.

Group errors by:

- Dataset.
- Frequency.
- Forecast horizon.
- Context length.
- Relative performance against Seasonal Naive.
- Relative performance against Timestral-5M, where comparable.

Compute each configuration's contribution to the global log-MASE gap.

Use existing GIFT-Eval results for retrospective diagnosis, not as an unlimited hyperparameter optimization objective.

---

# 6. Phase 1 — Normalization experiments

Priority: Very high.

The current median/MAD normalization may behave poorly on intermittent, nearly constant and highly nonstationary series.

Before changing normalization, log the distribution of normalized inputs and targets.

Measure:

- Scale values.
- Frequency of zero or near-zero scales.
- Maximum normalized magnitudes.
- Percentiles of absolute normalized values.
- Gradient norms.
- Loss contribution by generator family.

## Experiment N1 — Median/MAD + asinh

Retain the current robust normalization and apply:

`z = asinh((x - median) / scale)`

Inverse transformation:

`x = median + scale * sinh(z)`

Hypothesis:

Compressing extreme normalized values improves numerical stability and forecasting on heavy-tailed processes.

## Experiment N2 — Mean/Std

Replace median/MAD with:

`z = (x - mean) / std`

Use observed historical values only.

Handle constant and nearly constant series explicitly.

## Experiment N3 — Mean/Std + asinh

Apply:

`z = asinh((x - mean) / std)`

This is motivated by normalization techniques used in recent foundation models.

## Experiment N4 — Last-value and difference-based normalization

Use the last observed value as the center and a robust scale based on historical first differences.

`z = (x - last_value) / scale_of_differences`

Potential scale estimators:

- RMS of differences.
- Mean absolute difference.
- Robust MAD of differences with a fallback scale.

Hypothesis:

Explicitly representing increments improves persistence forecasting and nonstationary level estimation.

### Implementation requirements

- Normalization statistics must depend exclusively on observed history.
- Missing observations must be excluded from statistics.
- All transformations must be reversible.
- Quantile ordering must remain valid after inverse transformation.
- Preserve last-observation anchoring.
- Prevent overflow during inverse transformations.
- Evaluate all forecasts in the original data space.

Note that applying pinball loss in transformed space changes the effective weighting of forecast errors. Treat the transformation and loss space as explicit experimental choices.

### Runs

| Run | Modification |
|---|---|
| E0_N1 | MAD + asinh |
| E0_N2 | Mean/Std |
| E0_N3 | Mean/Std + asinh |
| E0_N4 | Last-value/difference normalization |

All other settings must initially remain identical to E0 V6.

---

# 7. Phase 2 — Improve synthetic data generation

Priority: Very high.

The project must remain synthetic-only.

Do not incorporate real-world series into training, including through distillation, resampling or reconstruction of benchmark observations.

## 7.1 Preserve the current V6 mixture

| Generator | Weight |
|---|---:|
| Trend and seasonal | 0.10 |
| Complex periodic | 0.10 |
| Gaussian process | 0.08 |
| Autoregressive | 0.13 |
| Regime SDE | 0.20 |
| Events and counts | 0.09 |
| Composite | 0.10 |
| Calendar seasonal | 0.20 |

Avoid reducing the AR/SDE proportions in the initial experiments because previous runs demonstrated sensitivity to their representation.

When adding a generator, explicitly document which existing families lose probability mass.

## 7.2 G9 — SARIMA-2 / SarSim

Implement a generator inspired by the SarSim paper.

Include:

- ARIMA processes.
- Seasonal ARIMA processes.
- Seasonal differencing.
- Stochastic seasonal patterns.
- Multiple seasonal periods.
- Additive composition.
- Multiplicative composition.
- Non-Gaussian innovations.

Example additive process:

`y = base_process + secondary_process`

Example multiplicative process:

`y = base_process * (1 + omega * normalized_secondary_process)`

Generate series where seasonal structures evolve over time instead of repeating perfectly.

Start with mixture weights of 5% and 10%, preserving AR/SDE proportions.

Use the paper and reference implementation to determine valid parameter distributions.

Ensure that sampled processes are numerically stable and computationally efficient.

## 7.3 G10 — CauKer / Temporal causal generators

Implement synthetic processes based on causal computational graphs.

Potential operations:

- Additive combinations.
- Multiplicative interactions.
- Lagged dependencies.
- Nonlinear transformations.
- Stochastic innovations.
- Time-dependent coefficients.
- Latent processes.
- Multiple interacting temporal scales.

Even in the univariate setting, generate hidden interacting processes and expose their combined observations as the target series.

Consult TempoPFN, Chronos-2 and TimeH2O for relevant implementations.

## 7.4 G11 — Nonstationary SDE processes

Extend the existing SDE family rather than simply increasing its probability.

Introduce time-varying:

- Drift.
- Mean-reversion strength.
- Long-term equilibrium.
- Volatility.
- Jump intensity.
- Regime duration.

Include transitions that are gradual, abrupt and recurrent.

Preserve a dedicated subset of pure random walks to maintain persistence forecasting capabilities.

## 7.5 G12 — Stochastic rhythms and multi-scale signals

Investigate TempoPFN-inspired generators.

Potential components:

- Amplitude modulation.
- Frequency modulation.
- Phase drift.
- Bursty periodic activity.
- Irregular rhythms.
- Hierarchical cycles.
- Correlated multi-scale noise.
- Long-memory processes.
- Stochastic event clusters.

The objective is to generate complex but learnable temporal structure rather than simply increase randomness.

## 7.6 G13 — Statistical forecasting priors

Investigate generators based on classical statistical forecasting models:

- ETS.
- Holt's linear trend.
- Damped trend.
- Seasonal exponential smoothing.
- Local level models.
- Local linear trend models.
- Structural state-space models.
- Seasonal random walks.
- Intermittent demand processes.

These provide useful inductive biases for a foundation model expected to approximate a broad range of forecasting algorithms.

## 7.7 Generator quality assessment

Every new generator must be evaluated independently.

Record:

- Generation throughput.
- Numerical stability.
- Autocorrelation.
- Spectral characteristics.
- Stationarity.
- Distribution of first differences.
- Forecastability.
- Seasonal strength.
- Trend strength.
- Frequency of constant or degenerate samples.

Produce visual samples before training.

Do not assume that more complex generators are automatically more useful.

---

# 8. Phase 3 — Improve forecast task sampling

Priority: High.

## 8.1 Short-horizon sampling

The current horizon distribution is:

| Horizon | Probability |
|---:|---:|
| 24 | 0.10 |
| 48 | 0.12 |
| 96 | 0.18 |
| 192 | 0.18 |
| 336 | 0.14 |
| 720 | 0.16 |
| 1024 | 0.12 |

Approximately 60% of training tasks have horizons of at least 192.

The minimum sampled horizon is 24.

Test a broader distribution emphasizing short forecasting tasks.

| Horizon range | Proposed probability |
|---|---:|
| 1–16 | 0.15 |
| 17–32 | 0.20 |
| 33–64 | 0.20 |
| 65–128 | 0.15 |
| 129–256 | 0.10 |
| 257–512 | 0.08 |
| 513–1024 | 0.12 |

Sample individual horizons within each interval instead of using only fixed lengths.

Correctly mask incomplete output patches.

Hypothesis:

Explicit short-horizon training may improve short-term dynamics and level anchoring without changing the loss weighting function.

Previous inverse-horizon loss weighting failed. This experiment modifies the task distribution, not the per-timestep weighting.

## 8.2 Context-to-horizon ratio

Investigate sampling forecasting tasks according to both absolute context lengths and context-to-horizon ratios.

Ensure training covers:

- Short context / short horizon.
- Long context / short horizon.
- Short context / long horizon.
- Long context / long horizon.

Also consider the number of historical seasonal cycles visible in the context.

## 8.3 Partial patch handling

Audit forecasting performance when:

- Context length is not divisible by patch size.
- Horizon is shorter than patch size.
- Horizon is not divisible by patch size.
- Observations are missing near the forecast origin.

Pay particular attention to whether the final observed values always receive the same representation regardless of context length.

---

# 9. Phase 4 — Dense forecasting supervision

Priority: High research potential.

This phase is motivated primarily by Timestral's Decoupled Horizon Forecasting and TimeH2O's training strategy.

Currently, a generated sequence appears to provide one primary forecast origin.

Investigate extracting more training supervision from each sequence.

## 9.1 E0-Dense

Implement a causal encoder with an auxiliary next-patch prediction head.

Retain the main multi-horizon forecasting objective.

Conceptually:

`loss = forecast_loss + lambda_dense * next_patch_loss`

Test small auxiliary loss weights, such as:

`0.05, 0.10, 0.25`

The auxiliary task must predict actual future observations, unlike the previously unsuccessful JEPA latent representation objective.

Introduce separate ablations for causal attention and auxiliary supervision so their effects can be distinguished.

## 9.2 E0-DHF

Implement a more complete Decoupled Horizon Forecasting strategy.

Requirements:

1. Encode the historical sequence causally.
2. Sample multiple forecast origins.
3. Create independent forecast query blocks for each origin.
4. Allow each forecast block to access only its valid historical prefix.
5. Prevent access to true future values.
6. Prevent indirect leakage between forecast blocks.
7. Compute the forecasting loss across multiple origins.
8. Preserve direct multi-horizon prediction.

Conceptual architecture:

- Shared causal context encoder.
- Multiple independent horizon-query blocks.
- Origin-specific attention masks.
- Shared probabilistic forecast head.

Normalization requires special attention: statistics computed over a complete sequence can leak future information into earlier forecasting origins.

Use causal, prefix-specific or otherwise provably leakage-free normalization.

## 9.3 Evaluation

Compare:

- Original E0.
- Causal E0 without auxiliary supervision.
- E0-Dense.
- E0-DHF.

Report:

- Forecast targets processed.
- Training episodes.
- Optimizer steps.
- Wall-clock training time.
- GPU memory.
- Forecasting accuracy.
- Training throughput.

A model trained on more forecast origins should not be declared more computationally efficient based solely on episode count.

---

# 10. Phase 5 — Long-context post-training

Priority: High.

The current maximum training context is 2048.

This is insufficient to observe multiple long seasonal cycles for several high-frequency datasets.

| Frequency | Daily period | Weekly period |
|---|---:|---:|
| 5 minutes | 288 | 2016 |
| 10 minutes | 144 | 1008 |
| 15 minutes | 96 | 672 |
| 1 hour | 24 | 168 |

At 5-minute frequency, a 2048-point context represents approximately one week.

## Proposed curriculum

Stage 1:

- Train using the current context distribution.

Stage 2:

- Continue training from the best checkpoint.
- Introduce 4096-point contexts.

Stage 3:

- Introduce 8192-point contexts.
- Retain a substantial proportion of shorter contexts.

Example experimental post-training distribution:

| Context range | Probability |
|---|---:|
| 32–512 | 0.30 |
| 513–2048 | 0.40 |
| 2049–4096 | 0.20 |
| 4097–8192 | 0.10 |

This distribution is a starting hypothesis, not an established optimum.

Use length bucketing or token-budget-based batching to manage memory consumption.

Measure:

- High-frequency forecasting.
- Long seasonal extrapolation.
- Short-context regression.
- Nonstationary forecasting.
- GPU memory.
- Training and inference costs.

Ensure that synthetic generators can efficiently produce sufficiently long histories and seasonal periods.

---

# 11. Phase 6 — Architectural improvements

Only begin this phase after the higher-priority normalization and data experiments.

## 11.1 Patch-size ablation

Test:

- Patch size 8.
- Patch size 16.
- Patch size 32.

Smaller patches may better preserve local dynamics.

Larger patches may allow longer histories at lower attention cost.

Keep parameter counts and computational budgets comparable where possible.

## 11.2 Multi-resolution patching

If fixed patch-size ablations reveal complementary strengths, investigate shared-backbone multi-resolution patching.

Potential approach:

- Patch-specific input embeddings.
- Shared Transformer.
- Patch-specific output heads.
- Resolution conditioning.
- Optional inference aggregation across resolutions.

Report inference costs separately.

## 11.3 Gated attention

Test input-dependent gating of attention outputs.

Conceptually:

`output = attention(Q, K, V) * sigmoid(W_gate * x)`

Hypothesis:

Gating may help suppress outdated or irrelevant historical information, particularly after regime changes.

Inspect the exact Timestral implementation before claiming to reproduce its gated attention mechanism.

## 11.4 Improved level anchoring

The current last-value residual is effective but imperfect.

Investigate richer anchoring mechanisms using:

- Last observed value.
- Local historical mean.
- Estimated local trend.
- Candidate seasonal anchors.
- Learned combinations of these components.

A possible model:

`forecast = learned_baseline + learned_residual`

The learned baseline could interpolate between persistence, seasonal persistence and local trend extrapolation.

This is an experimental proposal, not a verified SOTA method.

Preserve probabilistic calibration and avoid introducing hard-coded behavior specific to benchmark datasets.

## 11.5 Quantile resolution

Current model: nine quantiles.

Investigate 19 or 21 quantiles only after improving point forecasting.

Possible advantages:

- Better distribution modeling.
- More detailed uncertainty estimates.
- Improved tail calibration.

Maintain non-crossing quantiles.

The official GIFT-Eval quantile grid must still be evaluated correctly.

---

# 12. Experimental protocol

## 12.1 Standard experiment budget

Unless justified otherwise:

- Architecture: E0.
- Parameters: approximately 4–6M.
- Training episodes: 4M.
- Precision: FP32.
- Reference generator mixture: V6.
- Reference optimizer and scheduler: unchanged.
- Initial seed: 0.

Promising experiments must subsequently be repeated using additional seeds.

## 12.2 Change one variable at a time

Do not simultaneously modify:

- Normalization.
- Generator mixture.
- Architecture.
- Loss.
- Optimizer.
- Training duration.

Otherwise, it becomes impossible to identify the source of improvements.

After confirming independent improvements, combine them incrementally.

## 12.3 Metrics to record

Every experiment must report:

- Global relative MASE.
- Relative WQL.
- Short, medium and long horizon MASE.
- MASE by frequency.
- Per-configuration results.
- Synthetic ID validation.
- Synthetic OOD validation.
- Random-walk probe at L=128, 512 and 1024.
- Quantile coverage.
- Forecast horizon consistency.
- Trainable parameters.
- Training episodes.
- Forecast targets processed.
- Training time.
- Peak GPU memory.
- Generation throughput.
- Training and inference throughput.

## 12.4 Experiment documentation

Every run must have:

- Unique experiment name.
- Complete configuration.
- Random seed.
- Git commit identifier.
- Training logs.
- Checkpoint.
- Evaluation results.
- Comparison against baseline.
- Research hypothesis.
- Observed outcome.
- Interpretation.
- Decision: retain, reject or investigate.

Never delete previous experimental results merely because an experiment failed.

Ensure checkpoints and logs are copied to persistent storage before terminating cloud instances.

---

# 13. Validation and benchmark integrity

The current synthetic validation does not reliably predict real-world transfer, as demonstrated by the JEPA experiment.

Construct a broader validation suite.

| Suite | Capability |
|---|---|
| Random walk | Level anchoring |
| AR / ETS | Local dynamics |
| Seasonal | Period identification |
| Multi-seasonal | Multiple interacting cycles |
| Stochastic seasonal | Evolving seasonal patterns |
| Regime shift | Nonstationary adaptation |
| Intermittent | Sparse and count observations |
| Short context | Limited historical information |
| Short horizon | Immediate forecasting |
| Long context | Exploitation of extended history |
| Long horizon | Stable extrapolation |
| Heavy-tailed | Robustness to outliers |
| External generators | Transfer to unseen simulator families |
| Calibration | Probabilistic reliability |

Keep validation and test generator seeds strictly separated.

Where possible, also hold out entire generator mechanisms rather than only parameter ranges.

### Benchmark integrity

GIFT-Eval is publicly accessible, but its test observations must not be used to train the model.

Repeatedly selecting architectures, data distributions and hyperparameters using GIFT-Eval test performance can introduce benchmark overfitting even if no real observations are used during training.

Therefore:

- Use synthetic development suites for routine experimentation.
- Use GIFT-Eval at predefined research milestones.
- Preserve an independent external evaluation.
- Do not tailor generators to reproduce individual benchmark test series.
- Document previous benchmark-driven research decisions transparently.
- Verify potential overlap before describing an external benchmark as independent.

Evaluate benchmark performance using the official 97-configuration protocol.

The global score must follow the official aggregation implementation, not a simple arithmetic mean of per-configuration MASE.

---

# 14. Experiment priority queue

Execute experiments in approximately this order.

| Priority | Experiment | Description |
|---:|---|---|
| P0 | E0_V6_seed1 | Baseline reproduction |
| P0 | E0_V6_seed2 | Baseline variance |
| P0 | Audit | Numerical and evaluation checks |
| P0 | HorizonProbe | Forecast consistency |
| P1 | E0_N1 | MAD + asinh |
| P1 | E0_N2 | Mean/Std |
| P1 | E0_N3 | Mean/Std + asinh |
| P1 | E0_N4 | Difference normalization |
| P1 | E0_H1 | Short-horizon sampling |
| P1 | E0_G9 | SARIMA-2 |
| P1 | E0_G10 | Causal generators |
| P2 | E0_G11 | Nonstationary SDE |
| P2 | E0_G12 | Stochastic rhythms |
| P2 | E0_G13 | Statistical forecasting priors |
| P2 | E0_Combined1 | Confirmed data improvements |
| P2 | E0_Long | Long-context post-training |
| P2 | E0_P8 | Patch size 8 |
| P2 | E0_P32 | Patch size 32 |
| P2 | E0_Gate | Gated attention |
| P3 | E0_Dense | Dense supervision |
| P3 | E0_DHF | Decoupled Horizon Forecasting |
| P3 | E0_MultiPatch | Adaptive resolution |
| P3 | E0_Anchor | Improved anchoring |
| P4 | E0_Final | Combined validated improvements |
| P4 | E0_Final_Long | Extended final training |

The queue is adaptive. Reorder experiments based on measured outcomes, scientific relevance and computational cost.

---

# 15. Research milestones

| Milestone | Global relative MASE |
|---|---:|
| Current baseline | 0.865 |
| Milestone 1 | < 0.850 |
| Milestone 2 | < 0.830 |
| Primary objective | < 0.800 |
| Stretch objective | < 0.750 |
| Long-term objective | < 0.700 |

These are research targets, not predicted outcomes.

Do not sacrifice experimental integrity to reach a milestone.

---

# 16. Instructions for Claude Code

Act as a machine learning research engineer working on this repository.

Your responsibility is to improve forecasting performance through controlled, reproducible experiments rather than arbitrary architectural modifications.

## Initial tasks

1. Read the existing experiment journal.
2. Read this research roadmap.
3. Inspect the current repository structure.
4. Understand the E0 architecture.
5. Understand the V6 generator distribution.
6. Inspect the training and evaluation pipelines.
7. Identify missing tests and possible implementation issues.
8. Study relevant SOTA implementations.
9. Produce a concrete implementation plan referencing actual repository files.
10. Begin with low-cost diagnostics and baseline reproducibility.

## Implementation rules

- Preserve existing working baselines.
- Prefer configuration-driven experiments.
- Avoid unnecessary code duplication.
- Write modular and reusable generator implementations.
- Add unit tests for new preprocessing and attention mechanisms.
- Verify parameter counts.
- Verify that no future values enter model inputs or normalization.
- Preserve synthetic-only training.
- Keep computational costs manageable.
- Avoid expensive training runs before performing smoke tests.
- Do not start paid cloud GPU jobs without explicit authorization.
- Do not silently introduce changes outside the experiment's scope.

## Research rules

- Distinguish established findings from hypotheses.
- Read original papers and actual reference code.
- Do not invent results or architectural details.
- Do not assume that a technique improves performance merely because a SOTA model uses it.
- Report negative results.
- Account for random seed variance.
- Compare both forecasting quality and computational efficiency.
- Prioritize changes that can improve generalization rather than benchmark-specific optimization.

## First implementation sprint

Focus on:

1. Baseline reproducibility.
2. Normalization audit.
3. Forecast horizon consistency.
4. Normalization experiments N1, N2 and N3.
5. Short-horizon sampling.
6. SARIMA-2 generator.

Do not begin by scaling model size, increasing training to hundreds of millions of episodes, or reintroducing JEPA.

The current evidence suggests that the most promising directions are better synthetic priors, improved input representations, better forecasting task sampling and more efficient supervision.

The immediate goal is to obtain a statistically credible improvement over E0 V6 and progressively reach a global relative MASE below 0.800 while maintaining approximately 5M parameters and exclusively synthetic training data.

## Campagne ancre saisonnière (2026-11-30)

Contrainte : entraînement entièrement synthétique, plafond de 6 M de paramètres.
1. Mesurer sans apprentissage la dernière valeur, la médiane de trois cycles alignés et leur oracle par série sur les suites gelées. Tester une sélection sur une fenêtre passée.
2. Comparer les candidats aux erreurs individuelles de N3-long avant tout entraînement. Vérifier les résultats des runs anchor, causal, dense et p8/p32 disponibles. Anchor mélange dernière valeur, moyenne récente et tendance amortie.
3. Si le candidat saisonnier corrige les erreurs du modèle, tester une pondération apprise sur deux seeds, à mélange et budget constants. Contrôler marches aléatoires et ruptures.
4. Construire des paires synthétiques à phase/amplitude modifiée, puis comparer un encodeur à deux résolutions à un N3 élargi de même taille. Réserver GIFT-Eval aux finalistes.

Résultats mesurés dans tsfm/reports/seasonal_anchor.md.
Pilote apparié terminé sur les deux checkpoints (768 fenêtres par seed). Sélecteur global rejeté ; résultats détaillés dans tsfm/reports/seasonal_anchor.md.

### Campagne pour dépasser Timestral-5M

Objectif opérationnel : battre la référence Timestral-5M sur les mêmes 97 configurations avec au plus 6 M de paramètres. Conserver les scores exacts, les rapprochements par clé et les poids du candidat. Toutes les variantes sont entraînées exclusivement sur les générateurs synthétiques. Les benchmarks réels servent uniquement à l'évaluation.

- Trois corrections testées sur deux seeds ; rapports par suite dans le dossier reports. Une évaluation GIFT complète du candidat multirésolution est en cours.
- Post-entraînement de 3072 épisodes avec/sans rupture de phase dans les profils calendaires. Validation indépendante par 12 suites de 192 épisodes, mêmes fenêtres pour chaque checkpoint.
- Extension à 5 576 160 paramètres par ajout de deux blocs encodeurs et un bloc prédicteur. Initialisation identité contrôlée sur les quantiles avant entraînement. Premier pilote de transfert : 12 288 épisodes synthétiques, 1024 pas, seed 401, LR maximal 8e-5, contexte du mélange v6. Comparer au checkpoint d'origine et au témoin de même budget avant d'attribuer un effet à la profondeur.

#### Résultats 2026-11-30 (protocole docs/campagne-timestral-5m.md, rapports tsfm/reports/research/)

Statistique : moyenne géométrique sur 12 suites du rapport de MASE médiane candidat/témoin, holdout_v2 (11 000 séries).
- 00, encodeur causal (seed 0, 4 M ép.) : R = 1,029 [1,019 ; 1,042]. Rejeté.
- 01, supervision multi-origines (poids 0,10, seed 0, 4 M ép.) : R = 1,003 [0,988 ; 1,012] ; ciblé AR + horizon court 0,987 ; MASE moyenne 0,983 ; regime_shift 1,037. Porte pilote échouée, rejeté. Surcoût +55 %. Témoin réentraîné ≈ N3 d'origine (R = 1,002) : bruit entre runs ≈ ±1 %.
- 02, profondeur 8+4 (5,58 M) après transfert de 1024 pas : R = 0,999 [0,997 ; 1,001], validate_phase 1,000. Rejeté.
- 03, encodeur à deux résolutions (natif sur les 512 derniers pas, blocs de 4 avant ; seed 0, 4 M ép.) : R = 1,029 [1,016 ; 1,040] ; ciblé long_context + multi_seasonal 1,064 (long_context 1,081, multi_seasonal 1,047, long_horizon 1,070). Porte pilote échouée, rejeté. Entraînement 21 % plus rapide (56 tokens au lieu de 128 à 2048 pas).
- 04, prior de persistance du niveau (choc récent qui persiste ou revient, 20 % des épisodes regime_sde, même flux que le témoin ; seed 0, 4 M ép.) : R = 1,001 [0,986 ; 1,009] ; suite de chocs (2 000 séries, demi-vies et amplitudes inédites) 1,008 [0,979 ; 1,032]. Par âge du choc : pas d'adaptation croissante. À 17-64 pas, gain sur les chocs persistants (0,914) et perte sur ceux qui reviennent (1,058) : le modèle penche vers la persistance au lieu de discriminer. Couverture 10-90 % à 68 % juste après un choc, dans les deux bras. Rejeté.
- Aucun nouveau candidat GIFT. Les trois expériences du protocole et les deux vérifications (causal, profondeur) sont rejetées ; aucune ne sort du bruit (±1 %).
- 05, analyse de l'écart GIFT (sans entraînement) : écart uniforme à Timestral-5M (rapport 1,12 ; config médiane +10 % ; 9 configs gagnées sur 97). Les pires configs, bizitobs_l2c et loop_seattle en 5T, sont des cycles hebdomadaires de 2016 pas vus une seule fois dans un contexte de 2048. Les priors n'imposent jamais moins de 1,5 cycle visible. L'utilisateur garde l'entraînement 100 % synthétique.
- 06, cycles vus une fois (15 % des périodes dans [L/1,5 ; L] et 25 % des séries calendaires infra-journalières réduites à un cycle hebdomadaire ; seed 0, 4 M ép.) : capacité ciblée apprise (suites dédiées T = 0,787 [0,734 ; 0,819]). Sur holdout_v2, R médian = 1,012 [0,997 ; 1,022], mais MASE moyenne 0,988 : les grosses erreurs reculent (long_context, moyenne 10,1 -> 8,8), le cas typique saisonnier recule un peu (long_context 1,048, seasonal 1,036). Porte pilote échouée (R > 1,00) : inconclusif. Suite à décider : 06b, calendrier hebdomadaire seul, ou diagnostic GIFT déclaré.
- 06b, calendrier hebdomadaire seul (25 % des séries calendaires infra-journalières réduites à un cycle hebdomadaire, sans le prior un cycle général ; seeds 0 et 1, 4 M ép. puis post-entraînement long) : portes pilote et finaliste passées par la voie ciblée (T = 0,924 / 0,921 ; R = 0,999 / 0,996). GIFT après post-entraînement long : témoin 0,787 / 0,793, hebdo 0,792 / 0,789 ; rapport apparié 1,006 [0,998 ; 1,015] (s0) et 0,995 [0,988 ; 1,002] (s1), moyenne 1,0007. Configs 5T : 1,007 / 0,993. Non retenu (règle : moyenne des seeds < 1). Rapport tsfm/reports/research/06b_hebdo/verdict.md.
- 07a, plafond d'un ensemble de deux enseignants (moyenne des quantiles des deux N3-long témoins de 06b, sans entraînement ; deux tirages indépendants holdout_v2 et holdout_v2b) : ensemble / moyenne des enseignants 0,9906 [0,9858 ; 0,9955] et 0,9916 [0,9852 ; 0,9966] (seuil 0,98) ; face à s0 0,9987 et 1,0006, face à s1 0,9828 et 0,9827. Porte 07a échouée, 07b (distillation) non lancé. Diagnostic : les enseignants divergent surtout là où l'erreur est déjà basse face au saisonnier naïf (seasonal, multi_seasonal, external, long_context) ; erreur commune la plus haute face au saisonnier naïf sur les deux tirages : random_walk (0,969) et regime_shift (0,872). Rapport tsfm/reports/research/07_distillation/verdict.md.
