# GIFT-Eval dev split — b_ks_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.814 (96) | 0.768 (54) | 0.854 (21) | 0.899 (21) |
| rel. WQL | 0.646 (96) | 0.609 (54) | 0.686 (21) | 0.710 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.764 | 5.145 | 0.108 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.336 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.980 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.623 | 2.898 | 0.049 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.287 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.236 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.770 | 1.050 | 0.053 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.945 | 1.140 | 0.073 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.040 | 1.206 | 0.081 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.786 | 0.884 | 0.063 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.097 | 1.479 | 0.094 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.198 | 1.333 | 0.094 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.436 | 1.673 | 0.060 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.253 | 1.264 | 0.054 | 0.076 |
| solar/10T/short | 48 | 685 | 0.627 | 0.909 | 0.641 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.195 | 1.039 | 0.430 | 0.474 |
| solar/10T/long | 720 | 685 | 1.439 | 1.575 | 0.495 | 0.691 |
| solar/H/short | 48 | 685 | 1.317 | 0.931 | 0.493 | 0.400 |
| solar/H/medium | 480 | 274 | 1.327 | 1.247 | 0.498 | 0.534 |
| solar/H/long | 720 | 274 | 1.083 | 1.008 | 0.344 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 0.940 | 0.995 | 0.113 | 0.147 |
| hospital/M/short | 12 | 767 | 0.821 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 39.136 | 50.555 | 0.053 | 0.133 |
| us_births/D/short | 30 | 5 | 0.411 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 1.318 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.029 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.846 | 5.270 | 0.372 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.623 | 0.771 | 0.297 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.719 | 1.662 | 0.435 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.610 | 2.025 | 0.579 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.920 | 1.116 | 0.440 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.897 | 1.128 | 0.459 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.869 | 1.038 | 0.468 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.984 | 1.362 | 0.376 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.742 | 1.000 | 0.283 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.797 | 1.237 | 0.580 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.775 | 1.113 | 0.395 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.618 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.981 | 1.217 | 0.086 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.235 | 1.271 | 0.114 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.854 | 1.759 | 0.061 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.810 | 1.454 | 0.058 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.778 | 1.174 | 0.055 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.607 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.506 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.485 | 0.647 | 0.198 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.499 | 0.608 | 0.230 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.517 | 0.651 | 0.134 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.611 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.933 | 1.290 | 0.219 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.947 | 1.189 | 0.210 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.970 | 1.242 | 0.122 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.693 | 0.685 | 0.121 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.357 | 1.435 | 0.306 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.470 | 1.730 | 0.355 | 0.548 |
| ett1/H/short | 48 | 35 | 1.261 | 1.422 | 0.275 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.501 | 1.582 | 0.370 | 0.501 |
| ett1/H/long | 720 | 21 | 1.499 | 1.553 | 0.382 | 0.513 |
| ett1/D/short | 30 | 21 | 1.582 | 1.760 | 0.299 | 0.423 |
| ett1/W/short | 8 | 14 | 1.366 | 1.375 | 0.298 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.821 | 0.953 | 0.064 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.152 | 1.213 | 0.137 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.150 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.804 | 0.789 | 0.070 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.126 | 2.249 | 0.214 | 0.283 |
| ett2/H/long | 720 | 21 | 2.176 | 2.153 | 0.217 | 0.282 |
| ett2/D/short | 30 | 21 | 2.578 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.444 | 1.350 | 0.158 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.448 | 1.374 | 0.061 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.714 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.897 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.637 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.181 | 1.281 | 0.090 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.256 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.280 | 1.518 | 0.088 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.571 | 0.809 | 0.352 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.075 | 1.225 | 0.700 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.360 | 1.507 | 0.530 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.420 | 1.472 | 0.538 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.557 | 0.825 | 0.586 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.209 | 1.244 | 0.733 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.166 | 1.166 | 0.751 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.375 | 1.406 | 0.610 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.134 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.433 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.891 | 1.003 | 0.018 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.925 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.094 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.323 | 0.969 | 0.018 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.155 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.890 | 1.572 | 0.589 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.499 | 1.854 | 0.820 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.526 | 1.676 | 0.309 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.570 | 1.529 | 0.285 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.435 | 1.280 | 0.213 | 0.825 |
