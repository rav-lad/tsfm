# GIFT-Eval dev split — r09_ctx2_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.781 (96) | 0.739 (54) | 0.827 (21) | 0.852 (21) |
| rel. WQL | 0.618 (96) | 0.578 (54) | 0.666 (21) | 0.683 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.279 | 5.145 | 0.099 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.306 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.970 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.499 | 2.898 | 0.046 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.284 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.286 | 1.228 | 0.042 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.773 | 1.050 | 0.054 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.923 | 1.140 | 0.073 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.998 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.778 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.073 | 1.479 | 0.095 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.163 | 1.333 | 0.091 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.401 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.292 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.724 | 0.909 | 0.733 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.093 | 1.039 | 0.407 | 0.474 |
| solar/10T/long | 720 | 685 | 1.235 | 1.575 | 0.441 | 0.691 |
| solar/H/short | 48 | 685 | 1.052 | 0.931 | 0.360 | 0.400 |
| solar/H/medium | 480 | 274 | 1.200 | 1.247 | 0.439 | 0.534 |
| solar/H/long | 720 | 274 | 1.031 | 1.008 | 0.323 | 0.365 |
| solar/D/short | 30 | 274 | 0.998 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 0.958 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.819 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.201 | 50.555 | 0.036 | 0.133 |
| us_births/D/short | 30 | 5 | 0.407 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.858 | 0.543 | 0.020 | 0.016 |
| us_births/W/short | 8 | 5 | 0.973 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.998 | 5.270 | 0.368 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.589 | 0.771 | 0.257 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.515 | 1.662 | 0.373 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.524 | 2.025 | 0.545 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.924 | 1.116 | 0.437 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.898 | 1.128 | 0.453 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.856 | 1.038 | 0.461 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.018 | 1.362 | 0.388 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.739 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.796 | 1.237 | 0.574 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.781 | 1.113 | 0.383 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.609 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.956 | 1.217 | 0.085 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.148 | 1.271 | 0.104 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.843 | 1.759 | 0.059 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.803 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.773 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.605 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.504 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.200 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.501 | 0.608 | 0.236 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.512 | 0.651 | 0.129 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.622 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.909 | 1.290 | 0.214 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.941 | 1.189 | 0.205 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.912 | 1.242 | 0.112 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.617 | 0.685 | 0.112 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.323 | 1.435 | 0.306 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.548 | 1.730 | 0.384 | 0.548 |
| ett1/H/short | 48 | 35 | 1.137 | 1.422 | 0.240 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.480 | 1.582 | 0.355 | 0.501 |
| ett1/H/long | 720 | 21 | 1.459 | 1.553 | 0.365 | 0.513 |
| ett1/D/short | 30 | 21 | 1.634 | 1.760 | 0.307 | 0.423 |
| ett1/W/short | 8 | 14 | 1.361 | 1.375 | 0.276 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.742 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.123 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.142 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.732 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.130 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.142 | 2.153 | 0.215 | 0.282 |
| ett2/D/short | 30 | 21 | 2.783 | 2.846 | 0.168 | 0.227 |
| ett2/W/short | 8 | 14 | 1.257 | 1.350 | 0.147 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.442 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.704 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.916 | 0.998 | 0.062 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.618 | 0.883 | 0.042 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.136 | 1.281 | 0.089 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.196 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.273 | 1.518 | 0.084 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.544 | 0.809 | 0.312 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.049 | 1.225 | 0.638 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.298 | 1.507 | 0.486 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.346 | 1.472 | 0.495 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.508 | 0.825 | 0.492 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.123 | 1.244 | 0.725 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.018 | 1.166 | 0.725 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.309 | 1.406 | 0.563 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.100 | 0.874 | 0.013 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.299 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.282 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.824 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.049 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.091 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.155 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.895 | 1.572 | 0.584 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.452 | 1.854 | 0.804 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.469 | 1.676 | 0.278 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.551 | 1.529 | 0.272 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.466 | 1.280 | 0.231 | 0.825 |
