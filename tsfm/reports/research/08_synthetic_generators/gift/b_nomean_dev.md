# GIFT-Eval dev split — b_nomean_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.802 (96) | 0.759 (54) | 0.837 (21) | 0.884 (21) |
| rel. WQL | 0.636 (96) | 0.599 (54) | 0.674 (21) | 0.698 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.128 | 5.145 | 0.113 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.347 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.995 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.624 | 2.898 | 0.048 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.301 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.194 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.776 | 1.050 | 0.054 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.915 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.991 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.824 | 0.884 | 0.067 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.103 | 1.479 | 0.096 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.190 | 1.333 | 0.094 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.414 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.309 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.625 | 0.909 | 0.636 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.198 | 1.039 | 0.420 | 0.474 |
| solar/10T/long | 720 | 685 | 1.378 | 1.575 | 0.466 | 0.691 |
| solar/H/short | 48 | 685 | 1.135 | 0.931 | 0.392 | 0.400 |
| solar/H/medium | 480 | 274 | 1.224 | 1.247 | 0.447 | 0.534 |
| solar/H/long | 720 | 274 | 1.045 | 1.008 | 0.326 | 0.365 |
| solar/D/short | 30 | 274 | 0.994 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.931 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.823 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 42.132 | 50.555 | 0.056 | 0.133 |
| us_births/D/short | 30 | 5 | 0.400 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.290 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.135 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.285 | 5.270 | 0.310 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.626 | 0.771 | 0.288 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.576 | 1.662 | 0.382 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.561 | 2.025 | 0.557 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.895 | 1.116 | 0.423 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.456 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.983 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.740 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.804 | 1.237 | 0.583 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.785 | 1.113 | 0.390 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.601 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.983 | 1.217 | 0.088 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.138 | 1.271 | 0.103 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.886 | 1.759 | 0.062 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.830 | 1.454 | 0.058 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.782 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.619 | 1.143 | 0.030 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.483 | 0.647 | 0.199 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.487 | 0.608 | 0.228 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.510 | 0.651 | 0.131 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.696 | 1.277 | 0.114 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.985 | 1.290 | 0.229 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.988 | 1.189 | 0.215 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.881 | 1.242 | 0.112 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.635 | 0.685 | 0.117 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.317 | 1.435 | 0.295 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.484 | 1.730 | 0.358 | 0.548 |
| ett1/H/short | 48 | 35 | 1.210 | 1.422 | 0.268 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.513 | 1.582 | 0.366 | 0.501 |
| ett1/H/long | 720 | 21 | 1.481 | 1.553 | 0.373 | 0.513 |
| ett1/D/short | 30 | 21 | 1.601 | 1.760 | 0.298 | 0.423 |
| ett1/W/short | 8 | 14 | 1.301 | 1.375 | 0.270 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.859 | 0.953 | 0.070 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.128 | 1.213 | 0.134 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.125 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.774 | 0.789 | 0.068 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.122 | 2.249 | 0.212 | 0.283 |
| ett2/H/long | 720 | 21 | 2.220 | 2.153 | 0.219 | 0.282 |
| ett2/D/short | 30 | 21 | 2.629 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.494 | 1.350 | 0.157 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.440 | 1.374 | 0.055 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.709 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.859 | 0.998 | 0.061 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.629 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.165 | 1.281 | 0.089 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.241 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.285 | 1.518 | 0.078 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.550 | 0.809 | 0.341 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.050 | 1.225 | 0.668 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.310 | 1.507 | 0.517 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.341 | 1.472 | 0.509 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.524 | 0.825 | 0.504 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.139 | 1.244 | 0.718 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.039 | 1.166 | 0.693 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.357 | 1.406 | 0.576 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.092 | 0.874 | 0.013 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.210 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.006 | 1.003 | 0.020 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.839 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.989 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.378 | 0.969 | 0.020 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.150 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.914 | 1.572 | 0.574 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.342 | 1.854 | 0.724 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.522 | 1.676 | 0.299 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.560 | 1.529 | 0.279 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.468 | 1.280 | 0.234 | 0.825 |
