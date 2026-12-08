# GIFT-Eval dev split — m75_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.804 (96) | 0.755 (54) | 0.836 (21) | 0.909 (21) |
| rel. WQL | 0.635 (96) | 0.593 (54) | 0.669 (21) | 0.722 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.311 | 5.145 | 0.099 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.317 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.982 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.464 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.360 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.173 | 1.228 | 0.038 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.771 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.942 | 1.140 | 0.076 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.027 | 1.206 | 0.079 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.799 | 0.884 | 0.067 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.086 | 1.479 | 0.090 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.216 | 1.333 | 0.097 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.384 | 1.673 | 0.060 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.334 | 1.264 | 0.055 | 0.076 |
| solar/10T/short | 48 | 685 | 0.585 | 0.909 | 0.566 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.135 | 1.039 | 0.423 | 0.474 |
| solar/10T/long | 720 | 685 | 1.499 | 1.575 | 0.535 | 0.691 |
| solar/H/short | 48 | 685 | 1.187 | 0.931 | 0.414 | 0.400 |
| solar/H/medium | 480 | 274 | 1.204 | 1.247 | 0.438 | 0.534 |
| solar/H/long | 720 | 274 | 1.060 | 1.008 | 0.331 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 1.003 | 0.995 | 0.113 | 0.147 |
| hospital/M/short | 12 | 767 | 0.818 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.759 | 50.555 | 0.034 | 0.133 |
| us_births/D/short | 30 | 5 | 0.390 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.047 | 0.543 | 0.024 | 0.016 |
| us_births/W/short | 8 | 5 | 0.978 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.939 | 5.270 | 0.375 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.631 | 0.771 | 0.282 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.469 | 1.662 | 0.353 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.531 | 2.025 | 0.553 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.930 | 1.116 | 0.438 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.893 | 1.128 | 0.449 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.862 | 1.038 | 0.461 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.987 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.744 | 1.000 | 0.284 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.803 | 1.237 | 0.586 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.785 | 1.113 | 0.384 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.628 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.997 | 1.217 | 0.089 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.213 | 1.271 | 0.110 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.898 | 1.759 | 0.062 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.867 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.832 | 1.174 | 0.058 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.625 | 1.143 | 0.030 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.508 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.487 | 0.647 | 0.198 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.491 | 0.608 | 0.223 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.518 | 0.651 | 0.131 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.639 | 1.277 | 0.108 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.966 | 1.290 | 0.227 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.972 | 1.189 | 0.218 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.941 | 1.242 | 0.119 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.598 | 0.685 | 0.108 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.315 | 1.435 | 0.309 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.554 | 1.730 | 0.397 | 0.548 |
| ett1/H/short | 48 | 35 | 1.174 | 1.422 | 0.249 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.501 | 1.582 | 0.363 | 0.501 |
| ett1/H/long | 720 | 21 | 1.510 | 1.553 | 0.381 | 0.513 |
| ett1/D/short | 30 | 21 | 1.651 | 1.760 | 0.311 | 0.423 |
| ett1/W/short | 8 | 14 | 1.357 | 1.375 | 0.283 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.788 | 0.953 | 0.064 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.108 | 1.213 | 0.131 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.148 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.751 | 0.789 | 0.066 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.081 | 2.249 | 0.208 | 0.283 |
| ett2/H/long | 720 | 21 | 2.138 | 2.153 | 0.214 | 0.282 |
| ett2/D/short | 30 | 21 | 2.767 | 2.846 | 0.177 | 0.227 |
| ett2/W/short | 8 | 14 | 1.527 | 1.350 | 0.180 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.451 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.731 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.906 | 0.998 | 0.067 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.627 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.080 | 1.281 | 0.088 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.216 | 1.249 | 0.115 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.355 | 1.518 | 0.084 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.563 | 0.809 | 0.343 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.072 | 1.225 | 0.637 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.325 | 1.507 | 0.505 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.333 | 1.472 | 0.519 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.524 | 0.825 | 0.514 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.160 | 1.244 | 0.731 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.048 | 1.166 | 0.745 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.342 | 1.406 | 0.553 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.186 | 0.874 | 0.013 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.210 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.124 | 1.003 | 0.020 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.930 | 0.869 | 0.014 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.996 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.499 | 0.969 | 0.020 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.162 | 1.276 | 0.072 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.932 | 1.572 | 0.589 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.424 | 1.854 | 0.781 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.515 | 1.676 | 0.302 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.569 | 1.529 | 0.286 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.476 | 1.280 | 0.240 | 0.825 |
