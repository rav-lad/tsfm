# Capability suites (holdout_v2)

Median MASE per suite (single pass, full-horizon queries); last row: geometric mean over suites of median MASE / median seasonal-naive MASE. Coverage of [q0.1, q0.9] in parentheses (nominal 80 %).

| suite | seasonal naive | best baseline | init_jepa_e0_v6_best | init_jepa_e0_n3_best | init_jepa_e0_n3_post_best |
|---|---:|---:|---:|---:|---:|
| val2_ar | 1.009 | 0.735 | 0.747 (77%) | 0.739 (80%) | 0.741 (80%) |
| val2_external | 1.496 | 1.202 | 1.109 (76%) | 0.993 (79%) | 0.981 (77%) |
| val2_heavy_tailed | 2.199 | 1.649 | 1.617 (79%) | 1.537 (84%) | 1.537 (82%) |
| val2_intermittent | 1.024 | 0.780 | 0.754 (75%) | 0.751 (85%) | 0.744 (84%) |
| val2_long_context | 2.455 | 2.034 | 2.835 (67%) | 3.221 (55%) | 2.796 (50%) |
| val2_long_horizon | 2.922 | 2.316 | 1.778 (77%) | 1.652 (80%) | 1.608 (79%) |
| val2_multi_seasonal | 1.723 | 1.353 | 0.869 (78%) | 0.829 (82%) | 0.813 (80%) |
| val2_random_walk | 5.583 | 4.509 | 5.406 (73%) | 5.347 (79%) | 5.386 (77%) |
| val2_regime_shift | 4.210 | 3.237 | 3.745 (76%) | 3.888 (80%) | 3.826 (78%) |
| val2_seasonal | 1.984 | 1.608 | 1.079 (79%) | 0.933 (82%) | 0.883 (80%) |
| val2_short_context | 1.663 | 1.328 | 1.379 (76%) | 1.330 (78%) | 1.297 (77%) |
| val2_short_horizon | 1.176 | 0.867 | 0.937 (79%) | 0.868 (83%) | 0.855 (80%) |
| **aggregate** | 1.000 | | **0.752** | **0.727** | **0.708** |
