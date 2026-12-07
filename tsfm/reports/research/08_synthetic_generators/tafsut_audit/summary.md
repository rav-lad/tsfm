# Training-episode audit

3000 episodes per config (training path, seed of the config).

| group | n | ctx const | fut const | trivial | ctx zeros (mean) | z_max p50 / p99 | naive MASE p50 / p90 / >10 | history missing |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **train_v6** | 3000 | 0.0% | 0.0% | 0.0% | 2.2% | 2.8 / 25 | 2.35 / 13.26 / 13.4% | 2.8% |
| train_v6 L ≤64 | 428 | 0.0% | 0.0% | 0.0% | 2.3% | 3.4 / 53 | 1.92 / 11.11 / 10.7% | 3.0% |
| train_v6 L 65-512 | 1304 | 0.0% | 0.0% | 0.0% | 2.3% | 2.9 / 20 | 2.50 / 13.46 / 13.1% | 2.6% |
| train_v6 L >512 | 1268 | 0.0% | 0.0% | 0.0% | 2.0% | 2.6 / 11 | 2.39 / 13.56 / 14.6% | 3.0% |
| **train_gen_e1_tafsut** | 3000 | 0.0% | 2.1% | 1.9% | 8.7% | 2.6 / 21 | 1.87 / 9.03 / 8.9% | 2.8% |
| train_gen_e1_tafsut L ≤64 | 428 | 0.2% | 0.2% | 0.2% | 7.4% | 2.8 / 58 | 1.35 / 4.66 / 3.5% | 3.0% |
| train_gen_e1_tafsut L 65-512 | 1304 | 0.0% | 1.3% | 1.3% | 9.2% | 2.8 / 19 | 1.83 / 7.63 / 6.4% | 2.6% |
| train_gen_e1_tafsut L >512 | 1268 | 0.0% | 3.5% | 3.2% | 8.7% | 2.5 / 18 | 2.41 / 13.35 / 13.3% | 3.0% |
| train_gen_e1_tafsut [tafsut only] | 3000 | 0.0% | 2.1% | 1.9% | 8.7% | 2.6 / 21 | 1.87 / 9.03 / 8.9% | 2.8% |
| **train_gen_e2_cauker** | 3000 | 0.0% | 0.6% | 0.6% | 3.0% | 2.7 / 30 | 1.80 / 10.18 / 10.1% | 2.8% |
| train_gen_e2_cauker L ≤64 | 428 | 0.0% | 0.2% | 0.2% | 1.9% | 3.3 / 139 | 1.87 / 12.62 / 12.9% | 3.0% |
| train_gen_e2_cauker L 65-512 | 1304 | 0.0% | 0.5% | 0.5% | 3.0% | 2.8 / 28 | 1.79 / 9.53 / 9.7% | 2.6% |
| train_gen_e2_cauker L >512 | 1268 | 0.0% | 0.8% | 0.7% | 3.3% | 2.5 / 13 | 1.76 / 9.85 / 9.7% | 3.0% |
| train_gen_e2_cauker [cauker only] | 3000 | 0.0% | 0.6% | 0.6% | 3.0% | 2.7 / 30 | 1.80 / 10.18 / 10.1% | 2.8% |

## Tafsut components: empirical frequency vs preset weight

NaN-filled share of points: mean 0.00%; episodes with a component fallback: 0.23%.

| component | preset weight | empirical | ctx const | trivial | naive MASE p50 | >10 | ctx zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| adapt__target__regular_recurrence | 0.383 | 0.400 | 0% | 0% | 2.43 | 9% | 1% |
| adapt__finetune__intermittent_count | 0.150 | 0.145 | 0% | 6% | 0.96 | 1% | 44% |
| adapt__target__regular_recurrence_hard_zero_exact | 0.047 | 0.049 | 0% | 2% | 2.80 | 16% | 29% |
| adapt__target__lagged_driver_response | 0.030 | 0.028 | 0% | 0% | 3.94 | 8% | 0% |
| adapt__target__long_memory | 0.030 | 0.029 | 0% | 0% | 1.16 | 0% | 0% |
| adapt__target__stable_latent_grammar | 0.030 | 0.029 | 0% | 0% | 1.78 | 5% | 0% |
| adapt__target__stationary_arma_sar | 0.030 | 0.039 | 0% | 0% | 1.03 | 1% | 1% |
| adapt__target__stochastic_volatility | 0.030 | 0.033 | 0% | 0% | 0.92 | 0% | 0% |
| adapt__target__trend_state_space | 0.030 | 0.027 | 0% | 0% | 2.81 | 9% | 0% |
| adapt__target__trend_structure | 0.022 | 0.018 | 0% | 0% | 3.92 | 21% | 0% |
| adapt__target__regular_recurrence_hard_zero_measured | 0.020 | 0.018 | 0% | 4% | 1.90 | 13% | 1% |
| adapt__target__hard_zero_periodic_shape | 0.020 | 0.021 | 0% | 5% | 2.54 | 9% | 0% |
| adapt__target__low_duty_active_window | 0.020 | 0.014 | 0% | 5% | 1.50 | 12% | 0% |
| adapt__target__near_context_cycle | 0.020 | 0.021 | 0% | 0% | 3.54 | 16% | 0% |
| adapt__target__observation_robust_structure | 0.020 | 0.016 | 0% | 2% | 3.00 | 12% | 0% |
| adapt__target__regime_impulse_structure | 0.020 | 0.023 | 0% | 0% | 4.08 | 29% | 0% |
| target__canonical_periodic_pulse | 0.020 | 0.017 | 0% | 20% | 0.55 | 0% | 0% |
| adapt__target__am_envelope_core | 0.018 | 0.016 | 0% | 0% | 2.00 | 4% | 0% |
| adapt__target__phase_elastic_fm_core | 0.016 | 0.015 | 0% | 0% | 1.84 | 9% | 0% |
| adapt__target__near_context_hard_zero | 0.014 | 0.014 | 0% | 0% | 2.25 | 2% | 0% |
| target__canonical_cumulative_counter | 0.010 | 0.010 | 0% | 13% | 14.51 | 53% | 14% |
| target__canonical_bounded_stock | 0.008 | 0.008 | 0% | 26% | 10.77 | 52% | 12% |
| target__canonical_threshold_hysteresis | 0.007 | 0.005 | 0% | 0% | 11.46 | 60% | 0% |
| target__canonical_refractory_renewal | 0.005 | 0.006 | 0% | 12% | 0.65 | 0% | 77% |
