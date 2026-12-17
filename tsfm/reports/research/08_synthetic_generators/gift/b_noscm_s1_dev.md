# GIFT-Eval dev split — b_noscm_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.803 (96) | 0.755 (54) | 0.842 (21) | 0.895 (21) |
| rel. WQL | 0.637 (96) | 0.593 (54) | 0.687 (21) | 0.712 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.591 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.306 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.991 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.619 | 2.898 | 0.051 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.302 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.193 | 1.228 | 0.040 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.823 | 1.050 | 0.059 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 1.000 | 1.140 | 0.077 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.072 | 1.206 | 0.083 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.804 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.126 | 1.479 | 0.095 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.228 | 1.333 | 0.094 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.411 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.275 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 0.685 | 0.909 | 0.720 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.120 | 1.039 | 0.429 | 0.474 |
| solar/10T/long | 720 | 685 | 1.344 | 1.575 | 0.491 | 0.691 |
| solar/H/short | 48 | 685 | 1.059 | 0.931 | 0.391 | 0.400 |
| solar/H/medium | 480 | 274 | 1.245 | 1.247 | 0.465 | 0.534 |
| solar/H/long | 720 | 274 | 1.064 | 1.008 | 0.337 | 0.365 |
| solar/D/short | 30 | 274 | 0.986 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.948 | 0.995 | 0.107 | 0.147 |
| hospital/M/short | 12 | 767 | 0.811 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 39.841 | 50.555 | 0.040 | 0.133 |
| us_births/D/short | 30 | 5 | 0.397 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 1.095 | 0.543 | 0.024 | 0.016 |
| us_births/W/short | 8 | 5 | 0.903 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.199 | 5.270 | 0.298 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.618 | 0.771 | 0.294 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.528 | 1.662 | 0.386 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.607 | 2.025 | 0.581 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.906 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.895 | 1.128 | 0.455 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.855 | 1.038 | 0.457 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.992 | 1.362 | 0.385 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.747 | 1.000 | 0.285 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.803 | 1.237 | 0.582 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.783 | 1.113 | 0.392 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.627 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.035 | 1.217 | 0.093 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.199 | 1.271 | 0.111 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.907 | 1.759 | 0.065 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.883 | 1.454 | 0.063 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.854 | 1.174 | 0.061 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.616 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.510 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.490 | 0.647 | 0.204 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.505 | 0.608 | 0.240 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.516 | 0.651 | 0.134 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.765 | 1.277 | 0.128 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.975 | 1.290 | 0.229 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.996 | 1.189 | 0.222 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.971 | 1.242 | 0.123 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.638 | 0.685 | 0.113 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.338 | 1.435 | 0.302 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.519 | 1.730 | 0.379 | 0.548 |
| ett1/H/short | 48 | 35 | 1.213 | 1.422 | 0.253 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.509 | 1.582 | 0.372 | 0.501 |
| ett1/H/long | 720 | 21 | 1.494 | 1.553 | 0.382 | 0.513 |
| ett1/D/short | 30 | 21 | 1.600 | 1.760 | 0.299 | 0.423 |
| ett1/W/short | 8 | 14 | 1.430 | 1.375 | 0.291 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.831 | 0.953 | 0.066 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.131 | 1.213 | 0.135 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.142 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.753 | 0.789 | 0.067 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.129 | 2.249 | 0.217 | 0.283 |
| ett2/H/long | 720 | 21 | 2.181 | 2.153 | 0.217 | 0.282 |
| ett2/D/short | 30 | 21 | 2.598 | 2.846 | 0.167 | 0.227 |
| ett2/W/short | 8 | 14 | 1.389 | 1.350 | 0.153 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.433 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.714 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.901 | 0.998 | 0.066 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.614 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.115 | 1.281 | 0.093 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.240 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.266 | 1.518 | 0.079 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.572 | 0.809 | 0.369 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.069 | 1.225 | 0.669 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.366 | 1.507 | 0.510 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.413 | 1.472 | 0.499 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.553 | 0.825 | 0.559 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.177 | 1.244 | 0.759 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.080 | 1.166 | 0.758 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.413 | 1.406 | 0.586 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.008 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.160 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.699 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.860 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.975 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.235 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.156 | 1.276 | 0.070 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.917 | 1.572 | 0.585 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.381 | 1.854 | 0.757 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.516 | 1.676 | 0.311 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.549 | 1.529 | 0.274 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.500 | 1.280 | 0.247 | 0.825 |
