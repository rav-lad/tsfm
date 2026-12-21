# Evaluation protocol and limits

## Metric

For each of the 97 GIFT-Eval configurations, the model's MASE is divided by the MASE of Seasonal
Naive on the same windows. The reported score is the geometric mean of these ratios (below 1 beats
Seasonal Naive). WQL, the mean weighted quantile loss over 0.1 … 0.9, is aggregated the same way.
The model only reads the `target` column: no covariates, multivariate datasets split into
univariate series.

## The evaluator

[`benchmarks/gift_eval.py`](../tsfm/src/tsfm/benchmarks/gift_eval.py) re-implements the official
windows and metrics without GluonTS. [`validate_gluonts.py`](../tsfm/scripts/validate_gluonts.py)
checks it against the official `gift_eval` package and GluonTS: on the saved forecasts of the
reported model, MASE and WQL differ by at most 2·10⁻⁷ (relative) on each of the 97 configurations.

## Splits

| split | windows | use |
|:--|:--|:--|
| `test` | official GIFT-Eval test windows | reported scores |
| `dev` | just before each configuration's test region | model selection during most experiments |
| `dev_clean` | before the earliest test region of the whole dataset family | replaces `dev` after the leak below |

Model and training choices were first screened on frozen synthetic suites, then on a dev split.

## Limits

- **The test split is not blind.** Early experiments chose between variants from GIFT-Eval test
  scores; later ones used a dev split first. The reference models were not re-run here: their numbers
  are the official leaderboard ones, each with its own context length and inference settings.
- **`dev` leaked.** On 65 of 96 configurations, some `dev` labels fall in the test region of another
  horizon or frequency of the same series. This was found late; `dev_clean` fixes it. Choices made
  before that were selected on the leaky split.
- **The last gains are small.** Seed-to-seed spread is about 0.002 to 0.007 on the aggregate; the
  last stage gains 0.005 over its control, confirmed on two seeds but close to that noise.
- **Not uniform.** The model is weakest where persistence or regime shifts dominate, and on long
  horizons at 10-second to 15-minute frequencies.
