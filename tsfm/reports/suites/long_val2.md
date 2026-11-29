# Capability suites (holdout_v2)

Median MASE per suite (single pass, full-horizon queries); last row: geometric mean over suites of median MASE / median seasonal-naive MASE. Coverage of [q0.1, q0.9] in parentheses (nominal 80 %).

| suite | seasonal naive | best baseline | init_jepa_e0_n3_long_best_ctx2048 | init_jepa_e0_n3_long_best_ctx8192 |
|---|---:|---:|---:|---:|
| val2_ar | 1.009 | 0.735 | 0.742 (80%) | 0.742 (80%) |
| val2_external | 1.496 | 1.202 | 0.974 (78%) | 0.974 (78%) |
| val2_heavy_tailed | 2.199 | 1.649 | 1.562 (82%) | 1.562 (82%) |
| val2_intermittent | 1.024 | 0.780 | 0.742 (82%) | 0.742 (82%) |
| val2_long_context | 2.455 | 2.034 | 1.000 (81%) | 1.045 (81%) |
| val2_long_horizon | 2.922 | 2.316 | 1.560 (79%) | 1.560 (79%) |
| val2_multi_seasonal | 1.723 | 1.353 | 0.805 (82%) | 0.805 (82%) |
| val2_random_walk | 5.583 | 4.509 | 5.447 (77%) | 5.447 (77%) |
| val2_regime_shift | 4.210 | 3.237 | 3.848 (77%) | 3.848 (77%) |
| val2_seasonal | 1.984 | 1.608 | 0.882 (81%) | 0.882 (81%) |
| val2_short_context | 1.663 | 1.328 | 1.312 (75%) | 1.312 (75%) |
| val2_short_horizon | 1.176 | 0.867 | 0.862 (81%) | 0.862 (81%) |
| **aggregate** | 1.000 | | **0.650** | **0.653** |
