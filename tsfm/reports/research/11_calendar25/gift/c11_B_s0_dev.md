# GIFT-Eval dev split — c11_B_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.756 (96) | 0.722 (54) | 0.793 (21) | 0.812 (21) |
| rel. WQL | 0.602 (96) | 0.570 (54) | 0.641 (21) | 0.651 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.556 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.294 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.954 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.499 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.325 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.025 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.731 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.879 | 1.140 | 0.068 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.937 | 1.206 | 0.072 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.794 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.052 | 1.479 | 0.092 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.166 | 1.333 | 0.088 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.371 | 1.673 | 0.056 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.289 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 0.631 | 0.909 | 0.659 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.065 | 1.039 | 0.409 | 0.474 |
| solar/10T/long | 720 | 685 | 1.215 | 1.575 | 0.450 | 0.691 |
| solar/H/short | 48 | 685 | 1.066 | 0.931 | 0.366 | 0.400 |
| solar/H/medium | 480 | 274 | 1.194 | 1.247 | 0.440 | 0.534 |
| solar/H/long | 720 | 274 | 1.011 | 1.008 | 0.315 | 0.365 |
| solar/D/short | 30 | 274 | 0.990 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.929 | 0.995 | 0.110 | 0.147 |
| hospital/M/short | 12 | 767 | 0.816 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.632 | 50.555 | 0.040 | 0.133 |
| us_births/D/short | 30 | 5 | 0.383 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.810 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 1.002 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.826 | 5.270 | 0.439 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.568 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.512 | 1.662 | 0.366 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.525 | 2.025 | 0.548 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.906 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.452 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.850 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.002 | 1.362 | 0.382 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.734 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.789 | 1.237 | 0.571 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.772 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.570 | 0.954 | 0.048 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.912 | 1.217 | 0.081 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.025 | 1.271 | 0.092 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.823 | 1.759 | 0.057 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.790 | 1.454 | 0.055 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.748 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.598 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.477 | 0.647 | 0.194 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.498 | 0.608 | 0.225 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.497 | 0.651 | 0.126 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.619 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.867 | 1.290 | 0.200 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.923 | 1.189 | 0.197 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.900 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.576 | 0.685 | 0.106 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.364 | 1.435 | 0.298 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.487 | 1.730 | 0.349 | 0.548 |
| ett1/H/short | 48 | 35 | 1.132 | 1.422 | 0.243 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.434 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.415 | 1.553 | 0.354 | 0.513 |
| ett1/D/short | 30 | 21 | 1.571 | 1.760 | 0.292 | 0.423 |
| ett1/W/short | 8 | 14 | 1.286 | 1.375 | 0.274 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.739 | 0.953 | 0.059 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.141 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.156 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.726 | 0.789 | 0.062 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.120 | 2.249 | 0.209 | 0.283 |
| ett2/H/long | 720 | 21 | 2.108 | 2.153 | 0.209 | 0.282 |
| ett2/D/short | 30 | 21 | 2.687 | 2.846 | 0.161 | 0.227 |
| ett2/W/short | 8 | 14 | 1.327 | 1.350 | 0.157 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.435 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.666 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.839 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.619 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.165 | 1.281 | 0.094 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.165 | 1.249 | 0.124 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.262 | 1.518 | 0.087 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.528 | 0.809 | 0.308 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.039 | 1.225 | 0.642 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.280 | 1.507 | 0.466 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.303 | 1.472 | 0.471 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.496 | 0.825 | 0.467 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.086 | 1.244 | 0.694 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.986 | 1.166 | 0.665 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.270 | 1.406 | 0.557 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.781 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.985 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.088 | 1.003 | 0.013 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.750 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.856 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.893 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.157 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.833 | 1.572 | 0.518 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.256 | 1.854 | 0.669 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.460 | 1.676 | 0.274 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.531 | 1.529 | 0.259 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.467 | 1.280 | 0.233 | 0.825 |
