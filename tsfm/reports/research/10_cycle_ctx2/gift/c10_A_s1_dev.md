# GIFT-Eval dev split — c10_A_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.762 (96) | 0.725 (54) | 0.793 (21) | 0.831 (21) |
| rel. WQL | 0.607 (96) | 0.572 (54) | 0.640 (21) | 0.670 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.816 | 5.145 | 0.109 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.297 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.960 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.450 | 2.898 | 0.043 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.325 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.977 | 1.228 | 0.041 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.744 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.891 | 1.140 | 0.069 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.952 | 1.206 | 0.074 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.785 | 0.884 | 0.063 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.058 | 1.479 | 0.089 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.160 | 1.333 | 0.087 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.368 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.310 | 1.264 | 0.061 | 0.076 |
| solar/10T/short | 48 | 685 | 0.680 | 0.909 | 0.690 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.018 | 1.039 | 0.385 | 0.474 |
| solar/10T/long | 720 | 685 | 1.173 | 1.575 | 0.420 | 0.691 |
| solar/H/short | 48 | 685 | 1.018 | 0.931 | 0.355 | 0.400 |
| solar/H/medium | 480 | 274 | 1.157 | 1.247 | 0.427 | 0.534 |
| solar/H/long | 720 | 274 | 0.993 | 1.008 | 0.313 | 0.365 |
| solar/D/short | 30 | 274 | 0.980 | 1.030 | 0.222 | 0.299 |
| solar/W/short | 8 | 137 | 0.945 | 0.995 | 0.110 | 0.147 |
| hospital/M/short | 12 | 767 | 0.815 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 39.708 | 50.555 | 0.049 | 0.133 |
| us_births/D/short | 30 | 5 | 0.396 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 1.122 | 0.543 | 0.025 | 0.016 |
| us_births/W/short | 8 | 5 | 0.925 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.671 | 5.270 | 0.338 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.561 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.455 | 1.662 | 0.352 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.532 | 2.025 | 0.556 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.887 | 1.116 | 0.413 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.897 | 1.128 | 0.453 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.851 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.984 | 1.362 | 0.379 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.792 | 1.237 | 0.575 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.782 | 1.113 | 0.379 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.607 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.946 | 1.217 | 0.084 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.073 | 1.271 | 0.097 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.809 | 1.759 | 0.056 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.800 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.746 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.609 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.500 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.474 | 0.647 | 0.192 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.506 | 0.608 | 0.222 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.494 | 0.651 | 0.125 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.600 | 1.277 | 0.095 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.846 | 1.290 | 0.196 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.907 | 1.189 | 0.197 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.876 | 1.242 | 0.109 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.591 | 0.685 | 0.109 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.332 | 1.435 | 0.290 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.456 | 1.730 | 0.349 | 0.548 |
| ett1/H/short | 48 | 35 | 1.176 | 1.422 | 0.252 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.452 | 1.582 | 0.352 | 0.501 |
| ett1/H/long | 720 | 21 | 1.466 | 1.553 | 0.370 | 0.513 |
| ett1/D/short | 30 | 21 | 1.549 | 1.760 | 0.295 | 0.423 |
| ett1/W/short | 8 | 14 | 1.283 | 1.375 | 0.279 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.747 | 0.953 | 0.058 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.108 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.158 | 1.379 | 0.136 | 0.209 |
| ett2/H/short | 48 | 35 | 0.736 | 0.789 | 0.064 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.149 | 2.249 | 0.213 | 0.283 |
| ett2/H/long | 720 | 21 | 2.095 | 2.153 | 0.211 | 0.282 |
| ett2/D/short | 30 | 21 | 2.732 | 2.846 | 0.170 | 0.227 |
| ett2/W/short | 8 | 14 | 1.408 | 1.350 | 0.168 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.434 | 1.374 | 0.053 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.644 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.829 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.620 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.149 | 1.281 | 0.094 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.177 | 1.249 | 0.121 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.351 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.528 | 0.809 | 0.322 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.020 | 1.225 | 0.612 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.288 | 1.507 | 0.463 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.280 | 1.472 | 0.474 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.484 | 0.825 | 0.420 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.079 | 1.244 | 0.654 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.991 | 1.166 | 0.691 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.278 | 1.406 | 0.559 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.741 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.022 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.357 | 1.003 | 0.018 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.725 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.886 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.042 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.158 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.833 | 1.572 | 0.525 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.396 | 1.854 | 0.742 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.488 | 1.676 | 0.285 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.563 | 1.529 | 0.277 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.455 | 1.280 | 0.226 | 0.825 |
