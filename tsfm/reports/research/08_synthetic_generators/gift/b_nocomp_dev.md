# GIFT-Eval dev split — b_nocomp_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.822 (96) | 0.774 (54) | 0.855 (21) | 0.921 (21) |
| rel. WQL | 0.656 (96) | 0.610 (54) | 0.696 (21) | 0.744 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.543 | 5.145 | 0.103 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.353 | 1.593 | 0.086 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.996 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.649 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.295 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.281 | 1.228 | 0.048 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.789 | 1.050 | 0.054 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.932 | 1.140 | 0.073 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.001 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.819 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.137 | 1.479 | 0.096 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.226 | 1.333 | 0.097 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.445 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.251 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.628 | 0.909 | 0.648 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.221 | 1.039 | 0.448 | 0.474 |
| solar/10T/long | 720 | 685 | 1.467 | 1.575 | 0.503 | 0.691 |
| solar/H/short | 48 | 685 | 1.252 | 0.931 | 0.451 | 0.400 |
| solar/H/medium | 480 | 274 | 1.282 | 1.247 | 0.471 | 0.534 |
| solar/H/long | 720 | 274 | 1.065 | 1.008 | 0.333 | 0.365 |
| solar/D/short | 30 | 274 | 1.018 | 1.030 | 0.231 | 0.299 |
| solar/W/short | 8 | 137 | 0.944 | 0.995 | 0.107 | 0.147 |
| hospital/M/short | 12 | 767 | 0.821 | 0.933 | 0.062 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 36.918 | 50.555 | 0.048 | 0.133 |
| us_births/D/short | 30 | 5 | 0.378 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.907 | 0.543 | 0.021 | 0.016 |
| us_births/W/short | 8 | 5 | 1.020 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 6.153 | 5.270 | 0.562 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.665 | 0.771 | 0.310 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.603 | 1.662 | 0.400 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.604 | 2.025 | 0.571 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.929 | 1.116 | 0.438 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.907 | 1.128 | 0.462 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.871 | 1.038 | 0.468 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.989 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.743 | 1.000 | 0.283 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.806 | 1.237 | 0.587 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.781 | 1.113 | 0.385 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.637 | 0.954 | 0.055 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.981 | 1.217 | 0.088 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.228 | 1.271 | 0.113 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.895 | 1.759 | 0.063 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.836 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.809 | 1.174 | 0.058 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.608 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.509 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.486 | 0.647 | 0.202 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.526 | 0.608 | 0.246 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.514 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.638 | 1.277 | 0.111 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.010 | 1.290 | 0.235 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.044 | 1.189 | 0.235 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.956 | 1.242 | 0.122 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.660 | 0.685 | 0.121 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.416 | 1.435 | 0.324 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.536 | 1.730 | 0.372 | 0.548 |
| ett1/H/short | 48 | 35 | 1.269 | 1.422 | 0.262 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.518 | 1.582 | 0.366 | 0.501 |
| ett1/H/long | 720 | 21 | 1.510 | 1.553 | 0.384 | 0.513 |
| ett1/D/short | 30 | 21 | 1.604 | 1.760 | 0.304 | 0.423 |
| ett1/W/short | 8 | 14 | 1.362 | 1.375 | 0.273 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.963 | 0.953 | 0.079 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.189 | 1.213 | 0.141 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.136 | 1.379 | 0.132 | 0.209 |
| ett2/H/short | 48 | 35 | 0.821 | 0.789 | 0.075 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.178 | 2.249 | 0.222 | 0.283 |
| ett2/H/long | 720 | 21 | 2.207 | 2.153 | 0.224 | 0.282 |
| ett2/D/short | 30 | 21 | 2.628 | 2.846 | 0.164 | 0.227 |
| ett2/W/short | 8 | 14 | 1.374 | 1.350 | 0.155 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.457 | 1.374 | 0.062 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.730 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.899 | 0.998 | 0.067 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.637 | 0.883 | 0.046 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.135 | 1.281 | 0.089 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.280 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.185 | 1.518 | 0.076 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.572 | 0.809 | 0.347 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.097 | 1.225 | 0.652 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.347 | 1.507 | 0.511 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.382 | 1.472 | 0.480 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.540 | 0.825 | 0.458 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.200 | 1.244 | 0.817 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.071 | 1.166 | 0.755 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.403 | 1.406 | 0.573 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.258 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.239 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.234 | 1.003 | 0.026 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.019 | 0.869 | 0.014 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.024 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.501 | 0.969 | 0.025 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.160 | 1.276 | 0.072 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.914 | 1.572 | 0.584 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.520 | 1.854 | 0.790 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.543 | 1.676 | 0.316 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.545 | 1.529 | 0.271 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.455 | 1.280 | 0.230 | 0.825 |
