# GIFT-Eval dev split — c_e0_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.797 (96) | 0.758 (54) | 0.831 (21) | 0.871 (21) |
| rel. WQL | 0.638 (96) | 0.603 (54) | 0.673 (21) | 0.698 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.434 | 5.145 | 0.118 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.355 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.978 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.617 | 2.898 | 0.048 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.299 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.284 | 1.228 | 0.045 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.810 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.951 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.022 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.857 | 0.884 | 0.068 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.170 | 1.479 | 0.100 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.245 | 1.333 | 0.097 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.439 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.193 | 1.264 | 0.053 | 0.076 |
| solar/10T/short | 48 | 685 | 0.715 | 0.909 | 0.728 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.265 | 1.039 | 0.473 | 0.474 |
| solar/10T/long | 720 | 685 | 1.490 | 1.575 | 0.533 | 0.691 |
| solar/H/short | 48 | 685 | 1.167 | 0.931 | 0.417 | 0.400 |
| solar/H/medium | 480 | 274 | 1.216 | 1.247 | 0.448 | 0.534 |
| solar/H/long | 720 | 274 | 1.054 | 1.008 | 0.327 | 0.365 |
| solar/D/short | 30 | 274 | 0.993 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.956 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.797 | 0.933 | 0.056 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 41.215 | 50.555 | 0.050 | 0.133 |
| us_births/D/short | 30 | 5 | 0.417 | 1.856 | 0.023 | 0.122 |
| us_births/M/short | 12 | 2 | 1.076 | 0.543 | 0.025 | 0.016 |
| us_births/W/short | 8 | 5 | 1.264 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.467 | 5.270 | 0.327 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.646 | 0.771 | 0.300 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.303 | 1.662 | 0.339 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.579 | 2.025 | 0.563 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.913 | 1.116 | 0.436 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.907 | 1.128 | 0.461 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.038 | 0.463 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.992 | 1.362 | 0.383 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.738 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.803 | 1.237 | 0.580 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.774 | 1.113 | 0.386 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.596 | 0.954 | 0.051 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.978 | 1.217 | 0.087 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.145 | 1.271 | 0.104 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.899 | 1.759 | 0.063 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.865 | 1.454 | 0.061 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.816 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.603 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.509 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.485 | 0.647 | 0.199 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.504 | 0.608 | 0.238 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.512 | 0.651 | 0.132 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.736 | 1.277 | 0.123 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.985 | 1.290 | 0.223 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.977 | 1.189 | 0.211 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.967 | 1.242 | 0.117 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.695 | 0.685 | 0.137 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.363 | 1.435 | 0.301 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.531 | 1.730 | 0.372 | 0.548 |
| ett1/H/short | 48 | 35 | 1.162 | 1.422 | 0.253 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.532 | 1.582 | 0.368 | 0.501 |
| ett1/H/long | 720 | 21 | 1.508 | 1.553 | 0.374 | 0.513 |
| ett1/D/short | 30 | 21 | 1.620 | 1.760 | 0.308 | 0.423 |
| ett1/W/short | 8 | 14 | 1.249 | 1.375 | 0.277 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.832 | 0.953 | 0.068 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.144 | 1.213 | 0.137 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.162 | 1.379 | 0.136 | 0.209 |
| ett2/H/short | 48 | 35 | 0.786 | 0.789 | 0.070 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.158 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.111 | 2.153 | 0.212 | 0.282 |
| ett2/D/short | 30 | 21 | 2.691 | 2.846 | 0.176 | 0.227 |
| ett2/W/short | 8 | 14 | 1.351 | 1.350 | 0.159 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.433 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.717 | 0.800 | 0.057 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.877 | 0.998 | 0.068 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.627 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.227 | 1.281 | 0.097 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.241 | 1.249 | 0.127 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.256 | 1.518 | 0.083 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.563 | 0.809 | 0.331 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.063 | 1.225 | 0.645 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.329 | 1.507 | 0.470 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.427 | 1.472 | 0.492 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.547 | 0.825 | 0.738 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.147 | 1.244 | 0.680 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.108 | 1.166 | 0.736 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.403 | 1.406 | 0.557 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.862 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.912 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.301 | 1.003 | 0.015 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.755 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.856 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.034 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.148 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.886 | 1.572 | 0.571 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.433 | 1.854 | 0.753 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.472 | 1.676 | 0.278 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.541 | 1.529 | 0.267 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.460 | 1.280 | 0.228 | 0.825 |
