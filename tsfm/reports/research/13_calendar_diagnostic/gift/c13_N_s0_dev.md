# GIFT-Eval dev split — c13_N_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.769 (96) | 0.720 (54) | 0.822 (21) | 0.849 (21) |
| rel. WQL | 0.610 (96) | 0.567 (54) | 0.664 (21) | 0.677 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.570 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.291 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.953 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.503 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.317 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.070 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.733 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.880 | 1.140 | 0.069 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.935 | 1.206 | 0.073 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.798 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.053 | 1.479 | 0.091 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.168 | 1.333 | 0.088 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.373 | 1.673 | 0.055 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.286 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.659 | 0.909 | 0.690 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.023 | 1.039 | 0.394 | 0.474 |
| solar/10T/long | 720 | 685 | 1.215 | 1.575 | 0.449 | 0.691 |
| solar/H/short | 48 | 685 | 1.062 | 0.931 | 0.365 | 0.400 |
| solar/H/medium | 480 | 274 | 1.197 | 1.247 | 0.441 | 0.534 |
| solar/H/long | 720 | 274 | 1.010 | 1.008 | 0.314 | 0.365 |
| solar/D/short | 30 | 274 | 0.990 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.922 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.815 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.586 | 50.555 | 0.038 | 0.133 |
| us_births/D/short | 30 | 5 | 0.382 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.797 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.990 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.238 | 5.270 | 0.385 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.564 | 0.771 | 0.246 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.511 | 1.662 | 0.364 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.526 | 2.025 | 0.548 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.903 | 1.116 | 0.426 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.893 | 1.128 | 0.452 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.849 | 1.038 | 0.459 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.001 | 1.362 | 0.382 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.735 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.789 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.773 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.566 | 0.954 | 0.048 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.933 | 1.217 | 0.083 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.015 | 1.271 | 0.092 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.826 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.791 | 1.454 | 0.055 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.746 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.599 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.477 | 0.647 | 0.194 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.497 | 0.608 | 0.224 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.496 | 0.651 | 0.126 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.618 | 1.277 | 0.099 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.863 | 1.290 | 0.199 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.920 | 1.189 | 0.196 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.919 | 1.242 | 0.113 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.579 | 0.685 | 0.107 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.354 | 1.435 | 0.296 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.481 | 1.730 | 0.349 | 0.548 |
| ett1/H/short | 48 | 35 | 1.131 | 1.422 | 0.243 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.431 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.414 | 1.553 | 0.354 | 0.513 |
| ett1/D/short | 30 | 21 | 1.573 | 1.760 | 0.293 | 0.423 |
| ett1/W/short | 8 | 14 | 1.289 | 1.375 | 0.274 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.732 | 0.953 | 0.058 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.135 | 1.213 | 0.135 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.152 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.728 | 0.789 | 0.062 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.116 | 2.249 | 0.209 | 0.283 |
| ett2/H/long | 720 | 21 | 2.105 | 2.153 | 0.209 | 0.282 |
| ett2/D/short | 30 | 21 | 2.676 | 2.846 | 0.161 | 0.227 |
| ett2/W/short | 8 | 14 | 1.314 | 1.350 | 0.154 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.435 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.664 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.833 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.619 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.166 | 1.281 | 0.093 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.163 | 1.249 | 0.122 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.265 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.528 | 0.809 | 0.309 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.032 | 1.225 | 0.639 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.280 | 1.507 | 0.467 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.297 | 1.472 | 0.470 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.497 | 0.825 | 0.466 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.083 | 1.244 | 0.683 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.985 | 1.166 | 0.681 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.268 | 1.406 | 0.553 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.761 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.578 | 0.843 | 0.017 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.924 | 1.003 | 0.021 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.734 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.183 | 0.880 | 0.018 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.360 | 0.969 | 0.021 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.155 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.828 | 1.572 | 0.515 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.248 | 1.854 | 0.664 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.459 | 1.676 | 0.272 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.531 | 1.529 | 0.260 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.465 | 1.280 | 0.232 | 0.825 |
