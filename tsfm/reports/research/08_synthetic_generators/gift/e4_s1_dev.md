# GIFT-Eval dev split — e4_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.809 (96) | 0.760 (54) | 0.844 (21) | 0.912 (21) |
| rel. WQL | 0.640 (96) | 0.600 (54) | 0.675 (21) | 0.716 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.574 | 5.145 | 0.103 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.313 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.986 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.637 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.280 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.208 | 1.228 | 0.042 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.790 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.921 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.012 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.822 | 0.884 | 0.068 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.121 | 1.479 | 0.097 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.216 | 1.333 | 0.093 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.406 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.303 | 1.264 | 0.055 | 0.076 |
| solar/10T/short | 48 | 685 | 0.681 | 0.909 | 0.702 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.095 | 1.039 | 0.395 | 0.474 |
| solar/10T/long | 720 | 685 | 1.395 | 1.575 | 0.480 | 0.691 |
| solar/H/short | 48 | 685 | 1.111 | 0.931 | 0.386 | 0.400 |
| solar/H/medium | 480 | 274 | 1.255 | 1.247 | 0.447 | 0.534 |
| solar/H/long | 720 | 274 | 1.071 | 1.008 | 0.327 | 0.365 |
| solar/D/short | 30 | 274 | 0.980 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.956 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.807 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 41.311 | 50.555 | 0.053 | 0.133 |
| us_births/D/short | 30 | 5 | 0.389 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.173 | 0.543 | 0.026 | 0.016 |
| us_births/W/short | 8 | 5 | 1.065 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.778 | 5.270 | 0.362 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.618 | 0.771 | 0.282 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.409 | 1.662 | 0.349 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.553 | 2.025 | 0.562 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.912 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.907 | 1.128 | 0.464 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.865 | 1.038 | 0.465 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.977 | 1.362 | 0.374 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.746 | 1.000 | 0.284 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.796 | 1.237 | 0.572 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.776 | 1.113 | 0.386 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.615 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.007 | 1.217 | 0.089 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.208 | 1.271 | 0.111 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.918 | 1.759 | 0.064 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.863 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.820 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.603 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.504 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.194 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.487 | 0.608 | 0.223 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.500 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.713 | 1.277 | 0.120 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.985 | 1.290 | 0.229 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.014 | 1.189 | 0.224 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.944 | 1.242 | 0.118 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.669 | 0.685 | 0.123 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.321 | 1.435 | 0.291 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.463 | 1.730 | 0.352 | 0.548 |
| ett1/H/short | 48 | 35 | 1.197 | 1.422 | 0.255 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.528 | 1.582 | 0.374 | 0.501 |
| ett1/H/long | 720 | 21 | 1.513 | 1.553 | 0.385 | 0.513 |
| ett1/D/short | 30 | 21 | 1.571 | 1.760 | 0.295 | 0.423 |
| ett1/W/short | 8 | 14 | 1.233 | 1.375 | 0.260 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.911 | 0.953 | 0.076 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.128 | 1.213 | 0.135 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.127 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.785 | 0.789 | 0.068 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.111 | 2.249 | 0.215 | 0.283 |
| ett2/H/long | 720 | 21 | 2.141 | 2.153 | 0.215 | 0.282 |
| ett2/D/short | 30 | 21 | 2.665 | 2.846 | 0.170 | 0.227 |
| ett2/W/short | 8 | 14 | 1.570 | 1.350 | 0.167 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.449 | 1.374 | 0.057 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.714 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.887 | 0.998 | 0.062 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.619 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.103 | 1.281 | 0.083 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.210 | 1.249 | 0.110 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.348 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.559 | 0.809 | 0.355 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.061 | 1.225 | 0.641 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.321 | 1.507 | 0.506 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.352 | 1.472 | 0.498 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.533 | 0.825 | 0.577 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.155 | 1.244 | 0.733 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.054 | 1.166 | 0.760 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.363 | 1.406 | 0.570 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.080 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.360 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.463 | 1.003 | 0.023 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.862 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.090 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.655 | 0.969 | 0.022 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.151 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.904 | 1.572 | 0.568 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.370 | 1.854 | 0.748 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.512 | 1.676 | 0.307 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.539 | 1.529 | 0.271 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.477 | 1.280 | 0.235 | 0.825 |
