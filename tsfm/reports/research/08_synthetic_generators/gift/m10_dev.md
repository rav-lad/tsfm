# GIFT-Eval dev split — m10_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.806 (96) | 0.767 (54) | 0.845 (21) | 0.874 (21) |
| rel. WQL | 0.637 (96) | 0.602 (54) | 0.675 (21) | 0.696 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.278 | 5.145 | 0.115 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.351 | 1.593 | 0.086 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.990 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.607 | 2.898 | 0.053 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.309 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.295 | 1.228 | 0.039 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.845 | 1.050 | 0.058 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.964 | 1.140 | 0.076 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.046 | 1.206 | 0.079 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.835 | 0.884 | 0.067 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.146 | 1.479 | 0.096 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.221 | 1.333 | 0.095 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.435 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.223 | 1.264 | 0.054 | 0.076 |
| solar/10T/short | 48 | 685 | 0.612 | 0.909 | 0.666 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.090 | 1.039 | 0.413 | 0.474 |
| solar/10T/long | 720 | 685 | 1.300 | 1.575 | 0.469 | 0.691 |
| solar/H/short | 48 | 685 | 1.054 | 0.931 | 0.379 | 0.400 |
| solar/H/medium | 480 | 274 | 1.221 | 1.247 | 0.458 | 0.534 |
| solar/H/long | 720 | 274 | 1.038 | 1.008 | 0.327 | 0.365 |
| solar/D/short | 30 | 274 | 0.993 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.967 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.804 | 0.933 | 0.057 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.553 | 50.555 | 0.053 | 0.133 |
| us_births/D/short | 30 | 5 | 0.400 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 1.185 | 0.543 | 0.026 | 0.016 |
| us_births/W/short | 8 | 5 | 1.177 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.214 | 5.270 | 0.308 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.646 | 0.771 | 0.286 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.509 | 1.662 | 0.383 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.542 | 2.025 | 0.556 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.922 | 1.116 | 0.435 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.904 | 1.128 | 0.459 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.857 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.996 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.742 | 1.000 | 0.283 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.803 | 1.237 | 0.580 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.778 | 1.113 | 0.385 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.617 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.050 | 1.217 | 0.093 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.206 | 1.271 | 0.109 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.936 | 1.759 | 0.065 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.896 | 1.454 | 0.063 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.849 | 1.174 | 0.059 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.602 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.505 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.197 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.496 | 0.608 | 0.230 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.506 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.815 | 1.277 | 0.137 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.998 | 1.290 | 0.224 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.032 | 1.189 | 0.218 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.999 | 1.242 | 0.119 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.612 | 0.685 | 0.116 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.374 | 1.435 | 0.319 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.510 | 1.730 | 0.376 | 0.548 |
| ett1/H/short | 48 | 35 | 1.166 | 1.422 | 0.245 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.518 | 1.582 | 0.367 | 0.501 |
| ett1/H/long | 720 | 21 | 1.481 | 1.553 | 0.376 | 0.513 |
| ett1/D/short | 30 | 21 | 1.668 | 1.760 | 0.312 | 0.423 |
| ett1/W/short | 8 | 14 | 1.360 | 1.375 | 0.293 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.754 | 0.953 | 0.060 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.147 | 1.213 | 0.138 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.123 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.794 | 0.789 | 0.071 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.112 | 2.249 | 0.213 | 0.283 |
| ett2/H/long | 720 | 21 | 2.161 | 2.153 | 0.216 | 0.282 |
| ett2/D/short | 30 | 21 | 2.848 | 2.846 | 0.176 | 0.227 |
| ett2/W/short | 8 | 14 | 1.568 | 1.350 | 0.181 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.456 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.695 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.862 | 0.998 | 0.061 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.631 | 0.883 | 0.046 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.149 | 1.281 | 0.092 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.214 | 1.249 | 0.124 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.322 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.565 | 0.809 | 0.339 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.056 | 1.225 | 0.645 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.330 | 1.507 | 0.491 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.397 | 1.472 | 0.514 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.549 | 0.825 | 0.529 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.165 | 1.244 | 0.678 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.079 | 1.166 | 0.724 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.411 | 1.406 | 0.562 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.099 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.233 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.480 | 1.003 | 0.015 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.852 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.977 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.113 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.149 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.931 | 1.572 | 0.585 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.335 | 1.854 | 0.726 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.519 | 1.676 | 0.306 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.546 | 1.529 | 0.276 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.495 | 1.280 | 0.252 | 0.825 |
