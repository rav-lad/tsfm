# GIFT-Eval dev split — c10_C_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.767 (96) | 0.726 (54) | 0.812 (21) | 0.835 (21) |
| rel. WQL | 0.611 (96) | 0.574 (54) | 0.654 (21) | 0.671 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.566 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.300 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.958 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.507 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.324 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.006 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.740 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.890 | 1.140 | 0.070 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.964 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.784 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.051 | 1.479 | 0.092 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.162 | 1.333 | 0.088 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.368 | 1.673 | 0.056 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.290 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.689 | 0.909 | 0.721 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.050 | 1.039 | 0.401 | 0.474 |
| solar/10T/long | 720 | 685 | 1.185 | 1.575 | 0.432 | 0.691 |
| solar/H/short | 48 | 685 | 1.040 | 0.931 | 0.357 | 0.400 |
| solar/H/medium | 480 | 274 | 1.188 | 1.247 | 0.440 | 0.534 |
| solar/H/long | 720 | 274 | 1.022 | 1.008 | 0.320 | 0.365 |
| solar/D/short | 30 | 274 | 0.997 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.932 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.821 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.330 | 50.555 | 0.041 | 0.133 |
| us_births/D/short | 30 | 5 | 0.374 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.799 | 0.543 | 0.018 | 0.016 |
| us_births/W/short | 8 | 5 | 0.995 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.779 | 5.270 | 0.439 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.546 | 0.771 | 0.245 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.543 | 1.662 | 0.372 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.524 | 2.025 | 0.545 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.908 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.898 | 1.128 | 0.455 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.853 | 1.038 | 0.461 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.011 | 1.362 | 0.386 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.790 | 1.237 | 0.573 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.777 | 1.113 | 0.382 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.571 | 0.954 | 0.049 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.930 | 1.217 | 0.082 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.058 | 1.271 | 0.096 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.835 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.800 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.759 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.607 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.481 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.503 | 0.608 | 0.226 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.505 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.615 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.870 | 1.290 | 0.203 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.925 | 1.189 | 0.201 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.898 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.564 | 0.685 | 0.102 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.363 | 1.435 | 0.298 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.503 | 1.730 | 0.355 | 0.548 |
| ett1/H/short | 48 | 35 | 1.159 | 1.422 | 0.250 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.442 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.419 | 1.553 | 0.356 | 0.513 |
| ett1/D/short | 30 | 21 | 1.599 | 1.760 | 0.295 | 0.423 |
| ett1/W/short | 8 | 14 | 1.378 | 1.375 | 0.295 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.752 | 0.953 | 0.059 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.134 | 1.213 | 0.134 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.160 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.737 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.117 | 2.249 | 0.207 | 0.283 |
| ett2/H/long | 720 | 21 | 2.110 | 2.153 | 0.209 | 0.282 |
| ett2/D/short | 30 | 21 | 2.702 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.358 | 1.350 | 0.158 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.433 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.679 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.828 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.626 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.160 | 1.281 | 0.091 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.154 | 1.249 | 0.120 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.261 | 1.518 | 0.086 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.535 | 0.809 | 0.307 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.048 | 1.225 | 0.642 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.298 | 1.507 | 0.467 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.309 | 1.472 | 0.479 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.507 | 0.825 | 0.482 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.105 | 1.244 | 0.682 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.000 | 1.166 | 0.667 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.262 | 1.406 | 0.562 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.843 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.256 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.464 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.731 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.001 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.086 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.150 | 1.276 | 0.065 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.839 | 1.572 | 0.526 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.247 | 1.854 | 0.677 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.455 | 1.676 | 0.271 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.530 | 1.529 | 0.261 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.469 | 1.280 | 0.238 | 0.825 |
