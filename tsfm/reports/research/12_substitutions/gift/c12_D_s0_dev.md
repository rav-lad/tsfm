# GIFT-Eval dev split — c12_D_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.756 (96) | 0.719 (54) | 0.800 (21) | 0.814 (21) |
| rel. WQL | 0.602 (96) | 0.568 (54) | 0.644 (21) | 0.653 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.322 | 5.145 | 0.099 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.300 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.956 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.482 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.323 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.985 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.733 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.884 | 1.140 | 0.069 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.942 | 1.206 | 0.073 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.787 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.054 | 1.479 | 0.091 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.171 | 1.333 | 0.088 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.364 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.270 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.656 | 0.909 | 0.682 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.071 | 1.039 | 0.410 | 0.474 |
| solar/10T/long | 720 | 685 | 1.221 | 1.575 | 0.452 | 0.691 |
| solar/H/short | 48 | 685 | 1.068 | 0.931 | 0.364 | 0.400 |
| solar/H/medium | 480 | 274 | 1.185 | 1.247 | 0.434 | 0.534 |
| solar/H/long | 720 | 274 | 1.002 | 1.008 | 0.313 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.892 | 0.995 | 0.103 | 0.147 |
| hospital/M/short | 12 | 767 | 0.820 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.377 | 50.555 | 0.036 | 0.133 |
| us_births/D/short | 30 | 5 | 0.369 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.825 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.998 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.761 | 5.270 | 0.436 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.560 | 0.771 | 0.244 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.594 | 1.662 | 0.381 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.521 | 2.025 | 0.548 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.905 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.896 | 1.128 | 0.453 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.848 | 1.038 | 0.458 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.997 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.735 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.787 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.764 | 1.113 | 0.376 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.567 | 0.954 | 0.048 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.918 | 1.217 | 0.082 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 0.994 | 1.271 | 0.090 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.828 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.792 | 1.454 | 0.055 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.746 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.596 | 1.143 | 0.028 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.502 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.483 | 0.647 | 0.196 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.497 | 0.608 | 0.224 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.501 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.601 | 1.277 | 0.098 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.856 | 1.290 | 0.198 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.915 | 1.189 | 0.197 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.901 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.576 | 0.685 | 0.108 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.352 | 1.435 | 0.295 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.493 | 1.730 | 0.351 | 0.548 |
| ett1/H/short | 48 | 35 | 1.142 | 1.422 | 0.246 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.439 | 1.582 | 0.349 | 0.501 |
| ett1/H/long | 720 | 21 | 1.413 | 1.553 | 0.354 | 0.513 |
| ett1/D/short | 30 | 21 | 1.557 | 1.760 | 0.294 | 0.423 |
| ett1/W/short | 8 | 14 | 1.329 | 1.375 | 0.278 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.719 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.141 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.155 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.739 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.141 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.122 | 2.153 | 0.210 | 0.282 |
| ett2/D/short | 30 | 21 | 2.692 | 2.846 | 0.163 | 0.227 |
| ett2/W/short | 8 | 14 | 1.405 | 1.350 | 0.167 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.429 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.679 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.852 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.615 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.178 | 1.281 | 0.092 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.162 | 1.249 | 0.122 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.289 | 1.518 | 0.083 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.526 | 0.809 | 0.309 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.040 | 1.225 | 0.638 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.281 | 1.507 | 0.461 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.298 | 1.472 | 0.478 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.493 | 0.825 | 0.486 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.089 | 1.244 | 0.689 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.987 | 1.166 | 0.650 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.265 | 1.406 | 0.551 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.768 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.057 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.112 | 1.003 | 0.014 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.708 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.888 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.898 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.153 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.834 | 1.572 | 0.527 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.291 | 1.854 | 0.703 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.463 | 1.676 | 0.277 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.536 | 1.529 | 0.262 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.473 | 1.280 | 0.236 | 0.825 |
