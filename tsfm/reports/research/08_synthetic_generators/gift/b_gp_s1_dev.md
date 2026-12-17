# GIFT-Eval dev split — b_gp_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.856 (96) | 0.814 (54) | 0.904 (21) | 0.921 (21) |
| rel. WQL | 0.674 (96) | 0.638 (54) | 0.724 (21) | 0.723 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.476 | 5.145 | 0.101 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.391 | 1.593 | 0.088 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.028 | 1.238 | 0.095 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.765 | 2.898 | 0.053 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.318 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.534 | 1.228 | 0.051 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.899 | 1.050 | 0.061 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 1.055 | 1.140 | 0.087 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.097 | 1.206 | 0.084 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.933 | 0.884 | 0.079 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.243 | 1.479 | 0.099 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.339 | 1.333 | 0.103 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.492 | 1.673 | 0.065 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.279 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.838 | 0.909 | 0.877 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.242 | 1.039 | 0.474 | 0.474 |
| solar/10T/long | 720 | 685 | 1.404 | 1.575 | 0.519 | 0.691 |
| solar/H/short | 48 | 685 | 1.305 | 0.931 | 0.468 | 0.400 |
| solar/H/medium | 480 | 274 | 1.327 | 1.247 | 0.487 | 0.534 |
| solar/H/long | 720 | 274 | 1.115 | 1.008 | 0.348 | 0.365 |
| solar/D/short | 30 | 274 | 0.980 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.983 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.815 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.233 | 50.555 | 0.040 | 0.133 |
| us_births/D/short | 30 | 5 | 0.586 | 1.856 | 0.030 | 0.122 |
| us_births/M/short | 12 | 2 | 1.249 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.126 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.930 | 5.270 | 0.396 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.745 | 0.771 | 0.346 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.558 | 1.662 | 0.419 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.596 | 2.025 | 0.582 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.949 | 1.116 | 0.454 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.941 | 1.128 | 0.480 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.875 | 1.038 | 0.470 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.004 | 1.362 | 0.387 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.776 | 1.000 | 0.297 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.810 | 1.237 | 0.597 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.759 | 1.113 | 0.386 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.613 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.017 | 1.217 | 0.091 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.240 | 1.271 | 0.116 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 1.020 | 1.759 | 0.072 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.981 | 1.454 | 0.069 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.917 | 1.174 | 0.065 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.663 | 1.143 | 0.031 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.518 | 0.682 | 0.194 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.499 | 0.647 | 0.208 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.518 | 0.608 | 0.242 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.521 | 0.651 | 0.137 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.933 | 1.277 | 0.154 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.056 | 1.290 | 0.238 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.136 | 1.189 | 0.248 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.135 | 1.242 | 0.138 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.736 | 0.685 | 0.121 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.428 | 1.435 | 0.332 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.575 | 1.730 | 0.384 | 0.548 |
| ett1/H/short | 48 | 35 | 1.261 | 1.422 | 0.256 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.547 | 1.582 | 0.375 | 0.501 |
| ett1/H/long | 720 | 21 | 1.491 | 1.553 | 0.380 | 0.513 |
| ett1/D/short | 30 | 21 | 1.582 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.313 | 1.375 | 0.281 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.957 | 0.953 | 0.079 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.196 | 1.213 | 0.144 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.191 | 1.379 | 0.139 | 0.209 |
| ett2/H/short | 48 | 35 | 0.800 | 0.789 | 0.070 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.212 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.226 | 2.153 | 0.222 | 0.282 |
| ett2/D/short | 30 | 21 | 2.585 | 2.846 | 0.180 | 0.227 |
| ett2/W/short | 8 | 14 | 1.479 | 1.350 | 0.165 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.465 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.706 | 0.800 | 0.058 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.868 | 0.998 | 0.069 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.683 | 0.883 | 0.053 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.189 | 1.281 | 0.108 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.317 | 1.249 | 0.135 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.194 | 1.518 | 0.080 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.625 | 0.809 | 0.382 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.137 | 1.225 | 0.751 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.406 | 1.507 | 0.506 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.448 | 1.472 | 0.475 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.627 | 0.825 | 0.521 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.265 | 1.244 | 0.743 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.143 | 1.166 | 0.717 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.511 | 1.406 | 0.619 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.243 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.568 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.584 | 1.003 | 0.014 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.050 | 0.869 | 0.014 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.166 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.166 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.156 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.950 | 1.572 | 0.593 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.307 | 1.854 | 0.684 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.530 | 1.676 | 0.308 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.576 | 1.529 | 0.279 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.546 | 1.280 | 0.268 | 0.825 |
