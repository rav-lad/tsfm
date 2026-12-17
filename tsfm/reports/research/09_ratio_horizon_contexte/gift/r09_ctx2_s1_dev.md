# GIFT-Eval dev split — r09_ctx2_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.780 (96) | 0.737 (54) | 0.814 (21) | 0.866 (21) |
| rel. WQL | 0.619 (96) | 0.576 (54) | 0.661 (21) | 0.698 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.280 | 5.145 | 0.098 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.301 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.967 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.424 | 2.898 | 0.043 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.305 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.220 | 1.228 | 0.030 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.802 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.952 | 1.140 | 0.076 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.037 | 1.206 | 0.079 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.775 | 0.884 | 0.063 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.076 | 1.479 | 0.084 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.167 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.408 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.308 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.703 | 0.909 | 0.703 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.130 | 1.039 | 0.414 | 0.474 |
| solar/10T/long | 720 | 685 | 1.323 | 1.575 | 0.477 | 0.691 |
| solar/H/short | 48 | 685 | 1.065 | 0.931 | 0.381 | 0.400 |
| solar/H/medium | 480 | 274 | 1.165 | 1.247 | 0.436 | 0.534 |
| solar/H/long | 720 | 274 | 1.017 | 1.008 | 0.320 | 0.365 |
| solar/D/short | 30 | 274 | 0.984 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.974 | 0.995 | 0.112 | 0.147 |
| hospital/M/short | 12 | 767 | 0.827 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.139 | 50.555 | 0.045 | 0.133 |
| us_births/D/short | 30 | 5 | 0.384 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.085 | 0.543 | 0.025 | 0.016 |
| us_births/W/short | 8 | 5 | 0.939 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.901 | 5.270 | 0.356 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.578 | 0.771 | 0.258 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.443 | 1.662 | 0.354 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.570 | 2.025 | 0.556 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.907 | 1.116 | 0.427 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.893 | 1.128 | 0.449 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.852 | 1.038 | 0.458 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.991 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.736 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.797 | 1.237 | 0.575 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.792 | 1.113 | 0.387 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.611 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.989 | 1.217 | 0.088 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.182 | 1.271 | 0.108 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.829 | 1.759 | 0.057 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.827 | 1.454 | 0.058 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.778 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.604 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.505 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.484 | 0.647 | 0.201 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.489 | 0.608 | 0.227 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.500 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.634 | 1.277 | 0.101 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.904 | 1.290 | 0.208 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.932 | 1.189 | 0.203 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.887 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.634 | 0.685 | 0.110 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.335 | 1.435 | 0.304 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.540 | 1.730 | 0.376 | 0.548 |
| ett1/H/short | 48 | 35 | 1.155 | 1.422 | 0.254 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.450 | 1.582 | 0.353 | 0.501 |
| ett1/H/long | 720 | 21 | 1.456 | 1.553 | 0.367 | 0.513 |
| ett1/D/short | 30 | 21 | 1.632 | 1.760 | 0.307 | 0.423 |
| ett1/W/short | 8 | 14 | 1.311 | 1.375 | 0.260 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.753 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.116 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.128 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.739 | 0.789 | 0.065 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.117 | 2.249 | 0.208 | 0.283 |
| ett2/H/long | 720 | 21 | 2.118 | 2.153 | 0.213 | 0.282 |
| ett2/D/short | 30 | 21 | 2.816 | 2.846 | 0.173 | 0.227 |
| ett2/W/short | 8 | 14 | 1.307 | 1.350 | 0.152 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.429 | 1.374 | 0.054 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.715 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.905 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.616 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.124 | 1.281 | 0.090 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.232 | 1.249 | 0.119 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.332 | 1.518 | 0.086 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.540 | 0.809 | 0.326 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.035 | 1.225 | 0.625 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.306 | 1.507 | 0.481 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.376 | 1.472 | 0.493 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.503 | 0.825 | 0.489 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.117 | 1.244 | 0.751 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.026 | 1.166 | 0.727 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.330 | 1.406 | 0.578 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.874 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.029 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.425 | 1.003 | 0.019 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.770 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.919 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.140 | 0.969 | 0.018 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.156 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.884 | 1.572 | 0.568 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.601 | 1.854 | 0.847 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.480 | 1.676 | 0.283 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.545 | 1.529 | 0.265 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.462 | 1.280 | 0.229 | 0.825 |
