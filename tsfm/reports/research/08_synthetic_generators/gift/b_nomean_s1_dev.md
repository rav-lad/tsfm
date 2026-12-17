# GIFT-Eval dev split — b_nomean_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.810 (96) | 0.762 (54) | 0.851 (21) | 0.904 (21) |
| rel. WQL | 0.640 (96) | 0.598 (54) | 0.683 (21) | 0.714 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.546 | 5.145 | 0.103 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.345 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.999 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.610 | 2.898 | 0.047 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.267 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.284 | 1.228 | 0.046 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.795 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.955 | 1.140 | 0.076 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.020 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.823 | 0.884 | 0.066 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.132 | 1.479 | 0.099 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.209 | 1.333 | 0.093 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.394 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.314 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.759 | 0.909 | 0.782 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.074 | 1.039 | 0.401 | 0.474 |
| solar/10T/long | 720 | 685 | 1.441 | 1.575 | 0.520 | 0.691 |
| solar/H/short | 48 | 685 | 1.038 | 0.931 | 0.372 | 0.400 |
| solar/H/medium | 480 | 274 | 1.209 | 1.247 | 0.447 | 0.534 |
| solar/H/long | 720 | 274 | 1.064 | 1.008 | 0.333 | 0.365 |
| solar/D/short | 30 | 274 | 0.977 | 1.030 | 0.222 | 0.299 |
| solar/W/short | 8 | 137 | 0.966 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.820 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 40.583 | 50.555 | 0.051 | 0.133 |
| us_births/D/short | 30 | 5 | 0.357 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.920 | 0.543 | 0.021 | 0.016 |
| us_births/W/short | 8 | 5 | 1.133 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.515 | 5.270 | 0.343 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.630 | 0.771 | 0.282 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.429 | 1.662 | 0.356 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.565 | 2.025 | 0.558 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.922 | 1.116 | 0.437 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.909 | 1.128 | 0.461 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.867 | 1.038 | 0.467 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.992 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.747 | 1.000 | 0.285 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.802 | 1.237 | 0.578 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.774 | 1.113 | 0.376 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.625 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.004 | 1.217 | 0.090 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.169 | 1.271 | 0.107 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.892 | 1.759 | 0.062 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.855 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.810 | 1.174 | 0.056 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.604 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.507 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.501 | 0.647 | 0.208 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.504 | 0.608 | 0.234 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.507 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.689 | 1.277 | 0.112 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.942 | 1.290 | 0.218 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.970 | 1.189 | 0.212 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.980 | 1.242 | 0.125 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.726 | 0.685 | 0.135 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.378 | 1.435 | 0.323 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.508 | 1.730 | 0.375 | 0.548 |
| ett1/H/short | 48 | 35 | 1.204 | 1.422 | 0.257 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.494 | 1.582 | 0.367 | 0.501 |
| ett1/H/long | 720 | 21 | 1.483 | 1.553 | 0.380 | 0.513 |
| ett1/D/short | 30 | 21 | 1.590 | 1.760 | 0.297 | 0.423 |
| ett1/W/short | 8 | 14 | 1.404 | 1.375 | 0.288 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.890 | 0.953 | 0.074 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.162 | 1.213 | 0.138 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.159 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.793 | 0.789 | 0.071 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.169 | 2.249 | 0.218 | 0.283 |
| ett2/H/long | 720 | 21 | 2.159 | 2.153 | 0.218 | 0.282 |
| ett2/D/short | 30 | 21 | 2.684 | 2.846 | 0.174 | 0.227 |
| ett2/W/short | 8 | 14 | 1.458 | 1.350 | 0.156 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.453 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.688 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.871 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.623 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.192 | 1.281 | 0.090 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.263 | 1.249 | 0.118 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.287 | 1.518 | 0.077 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.556 | 0.809 | 0.336 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.057 | 1.225 | 0.658 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.320 | 1.507 | 0.483 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.345 | 1.472 | 0.501 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.530 | 0.825 | 0.472 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.157 | 1.244 | 0.703 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.035 | 1.166 | 0.735 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.363 | 1.406 | 0.559 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.148 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.464 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.218 | 1.003 | 0.021 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.928 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.100 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.495 | 0.969 | 0.020 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.153 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.887 | 1.572 | 0.563 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.317 | 1.854 | 0.728 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.537 | 1.676 | 0.313 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.550 | 1.529 | 0.271 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.493 | 1.280 | 0.242 | 0.825 |
