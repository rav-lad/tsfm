# GIFT-Eval dev split — c13_V_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.758 (96) | 0.722 (54) | 0.795 (21) | 0.817 (21) |
| rel. WQL | 0.602 (96) | 0.568 (54) | 0.642 (21) | 0.654 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.498 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.294 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.954 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.498 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.334 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.998 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.733 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.883 | 1.140 | 0.068 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.943 | 1.206 | 0.074 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.794 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.058 | 1.479 | 0.092 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.174 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.371 | 1.673 | 0.056 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.285 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.625 | 0.909 | 0.629 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.117 | 1.039 | 0.415 | 0.474 |
| solar/10T/long | 720 | 685 | 1.330 | 1.575 | 0.472 | 0.691 |
| solar/H/short | 48 | 685 | 1.052 | 0.931 | 0.361 | 0.400 |
| solar/H/medium | 480 | 274 | 1.193 | 1.247 | 0.441 | 0.534 |
| solar/H/long | 720 | 274 | 1.016 | 1.008 | 0.316 | 0.365 |
| solar/D/short | 30 | 274 | 0.989 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.928 | 0.995 | 0.110 | 0.147 |
| hospital/M/short | 12 | 767 | 0.816 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.579 | 50.555 | 0.038 | 0.133 |
| us_births/D/short | 30 | 5 | 0.381 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.846 | 0.543 | 0.020 | 0.016 |
| us_births/W/short | 8 | 5 | 0.952 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.784 | 5.270 | 0.435 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.568 | 0.771 | 0.246 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.517 | 1.662 | 0.364 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.521 | 2.025 | 0.547 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.904 | 1.116 | 0.427 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.452 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.850 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.002 | 1.362 | 0.383 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.735 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.789 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.773 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.573 | 0.954 | 0.049 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.897 | 1.217 | 0.079 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.031 | 1.271 | 0.093 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.822 | 1.759 | 0.057 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.795 | 1.454 | 0.055 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.744 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.599 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.502 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.478 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.499 | 0.608 | 0.225 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.498 | 0.651 | 0.126 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.620 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.870 | 1.290 | 0.201 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.915 | 1.189 | 0.195 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.903 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.576 | 0.685 | 0.106 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.380 | 1.435 | 0.301 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.507 | 1.730 | 0.353 | 0.548 |
| ett1/H/short | 48 | 35 | 1.151 | 1.422 | 0.248 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.429 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.402 | 1.553 | 0.350 | 0.513 |
| ett1/D/short | 30 | 21 | 1.549 | 1.760 | 0.290 | 0.423 |
| ett1/W/short | 8 | 14 | 1.271 | 1.375 | 0.271 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.771 | 0.953 | 0.062 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.141 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.154 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.720 | 0.789 | 0.062 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.112 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.097 | 2.153 | 0.208 | 0.282 |
| ett2/D/short | 30 | 21 | 2.695 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.325 | 1.350 | 0.156 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.436 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.658 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.837 | 0.998 | 0.059 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.630 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.188 | 1.281 | 0.096 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.171 | 1.249 | 0.125 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.267 | 1.518 | 0.087 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.529 | 0.809 | 0.307 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.034 | 1.225 | 0.644 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.278 | 1.507 | 0.469 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.303 | 1.472 | 0.471 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.497 | 0.825 | 0.463 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.086 | 1.244 | 0.687 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.985 | 1.166 | 0.665 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.272 | 1.406 | 0.555 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.779 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.984 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.122 | 1.003 | 0.013 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.739 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.854 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.906 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.157 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.836 | 1.572 | 0.519 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.253 | 1.854 | 0.670 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.455 | 1.676 | 0.271 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.530 | 1.529 | 0.259 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.462 | 1.280 | 0.231 | 0.825 |
