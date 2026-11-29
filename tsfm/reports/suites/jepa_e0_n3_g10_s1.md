# Capability suites (holdout_v2)

Median MASE per suite (single pass, full-horizon queries); last row: geometric mean over suites of median MASE / median seasonal-naive MASE. Coverage of [q0.1, q0.9] in parentheses (nominal 80 %).

| suite | seasonal naive | best baseline | jepa_e0_n3_g10_s1_best |
|---|---:|---:|---:|
| val2_ar | 1.009 | 0.735 | 0.742 (80%) |
| val2_external | 1.496 | 1.202 | 1.001 (78%) |
| val2_heavy_tailed | 2.199 | 1.649 | 1.544 (83%) |
| val2_intermittent | 1.024 | 0.780 | 0.748 (86%) |
| val2_long_context | 2.455 | 2.034 | 2.141 (61%) |
| val2_long_horizon | 2.922 | 2.316 | 1.692 (80%) |
| val2_multi_seasonal | 1.723 | 1.353 | 0.828 (81%) |
| val2_random_walk | 5.583 | 4.509 | 5.294 (79%) |
| val2_regime_shift | 4.210 | 3.237 | 3.757 (79%) |
| val2_seasonal | 1.984 | 1.608 | 0.926 (81%) |
| val2_short_context | 1.663 | 1.328 | 1.313 (76%) |
| val2_short_horizon | 1.176 | 0.867 | 0.872 (81%) |
| **aggregate** | 1.000 | | **0.701** |
