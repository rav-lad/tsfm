# GIFT-Eval dev split — m25_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.810 (96) | 0.770 (54) | 0.844 (21) | 0.884 (21) |
| rel. WQL | 0.645 (96) | 0.606 (54) | 0.688 (21) | 0.712 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.322 | 5.145 | 0.099 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.368 | 1.593 | 0.087 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.992 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.563 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.297 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.211 | 1.228 | 0.045 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.814 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.947 | 1.140 | 0.075 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.023 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.809 | 0.884 | 0.066 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.160 | 1.479 | 0.103 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.227 | 1.333 | 0.096 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.437 | 1.673 | 0.060 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.303 | 1.264 | 0.054 | 0.076 |
| solar/10T/short | 48 | 685 | 0.785 | 0.909 | 0.831 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.121 | 1.039 | 0.435 | 0.474 |
| solar/10T/long | 720 | 685 | 1.330 | 1.575 | 0.488 | 0.691 |
| solar/H/short | 48 | 685 | 1.119 | 0.931 | 0.407 | 0.400 |
| solar/H/medium | 480 | 274 | 1.223 | 1.247 | 0.455 | 0.534 |
| solar/H/long | 720 | 274 | 1.033 | 1.008 | 0.322 | 0.365 |
| solar/D/short | 30 | 274 | 0.990 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 0.957 | 0.995 | 0.110 | 0.147 |
| hospital/M/short | 12 | 767 | 0.810 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.759 | 50.555 | 0.048 | 0.133 |
| us_births/D/short | 30 | 5 | 0.398 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 1.360 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.011 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.564 | 5.270 | 0.325 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.648 | 0.771 | 0.288 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.707 | 1.662 | 0.431 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.538 | 2.025 | 0.555 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.947 | 1.116 | 0.452 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.913 | 1.128 | 0.464 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.869 | 1.038 | 0.466 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.989 | 1.362 | 0.381 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.742 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.800 | 1.237 | 0.583 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.767 | 1.113 | 0.369 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.630 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.024 | 1.217 | 0.091 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.203 | 1.271 | 0.110 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.886 | 1.759 | 0.062 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.841 | 1.454 | 0.059 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.813 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.605 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.508 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.483 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.492 | 0.608 | 0.222 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.506 | 0.651 | 0.128 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.706 | 1.277 | 0.116 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.931 | 1.290 | 0.214 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.976 | 1.189 | 0.212 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.025 | 1.242 | 0.125 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.663 | 0.685 | 0.136 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.363 | 1.435 | 0.320 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.534 | 1.730 | 0.394 | 0.548 |
| ett1/H/short | 48 | 35 | 1.204 | 1.422 | 0.245 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.523 | 1.582 | 0.364 | 0.501 |
| ett1/H/long | 720 | 21 | 1.509 | 1.553 | 0.379 | 0.513 |
| ett1/D/short | 30 | 21 | 1.685 | 1.760 | 0.316 | 0.423 |
| ett1/W/short | 8 | 14 | 1.294 | 1.375 | 0.277 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.903 | 0.953 | 0.075 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.163 | 1.213 | 0.140 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.144 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.767 | 0.789 | 0.070 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.136 | 2.249 | 0.212 | 0.283 |
| ett2/H/long | 720 | 21 | 2.153 | 2.153 | 0.216 | 0.282 |
| ett2/D/short | 30 | 21 | 3.043 | 2.846 | 0.212 | 0.227 |
| ett2/W/short | 8 | 14 | 1.468 | 1.350 | 0.162 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.455 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.687 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.910 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.642 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.099 | 1.281 | 0.086 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.195 | 1.249 | 0.118 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.331 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.554 | 0.809 | 0.333 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.058 | 1.225 | 0.653 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.321 | 1.507 | 0.495 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.369 | 1.472 | 0.479 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.529 | 0.825 | 0.522 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.133 | 1.244 | 0.733 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.027 | 1.166 | 0.763 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.398 | 1.406 | 0.555 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.180 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.309 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.660 | 1.003 | 0.019 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.835 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.040 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.220 | 0.969 | 0.018 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.150 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.943 | 1.572 | 0.619 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.496 | 1.854 | 0.830 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.523 | 1.676 | 0.306 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.556 | 1.529 | 0.280 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.480 | 1.280 | 0.239 | 0.825 |
