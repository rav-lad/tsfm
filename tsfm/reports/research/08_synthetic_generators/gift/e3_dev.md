# GIFT-Eval dev split — e3_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.838 (96) | 0.792 (54) | 0.863 (21) | 0.940 (21) |
| rel. WQL | 0.663 (96) | 0.624 (54) | 0.694 (21) | 0.743 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 5.110 | 5.145 | 0.133 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.415 | 1.593 | 0.087 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.033 | 1.238 | 0.094 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.720 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.316 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.643 | 1.228 | 0.038 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.835 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.967 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.079 | 1.206 | 0.082 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.955 | 0.884 | 0.083 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.236 | 1.479 | 0.104 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.291 | 1.333 | 0.101 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.488 | 1.673 | 0.062 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.261 | 1.264 | 0.055 | 0.076 |
| solar/10T/short | 48 | 685 | 0.725 | 0.909 | 0.784 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.071 | 1.039 | 0.390 | 0.474 |
| solar/10T/long | 720 | 685 | 1.342 | 1.575 | 0.458 | 0.691 |
| solar/H/short | 48 | 685 | 1.158 | 0.931 | 0.406 | 0.400 |
| solar/H/medium | 480 | 274 | 1.220 | 1.247 | 0.441 | 0.534 |
| solar/H/long | 720 | 274 | 1.058 | 1.008 | 0.326 | 0.365 |
| solar/D/short | 30 | 274 | 0.989 | 1.030 | 0.226 | 0.299 |
| solar/W/short | 8 | 137 | 0.955 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.805 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 47.062 | 50.555 | 0.083 | 0.133 |
| us_births/D/short | 30 | 5 | 0.705 | 1.856 | 0.035 | 0.122 |
| us_births/M/short | 12 | 2 | 1.006 | 0.543 | 0.023 | 0.016 |
| us_births/W/short | 8 | 5 | 1.354 | 1.510 | 0.015 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.191 | 5.270 | 0.301 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.678 | 0.771 | 0.309 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.666 | 1.662 | 0.416 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.522 | 2.025 | 0.559 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.943 | 1.116 | 0.452 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.919 | 1.128 | 0.465 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.874 | 1.038 | 0.472 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.997 | 1.362 | 0.385 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.771 | 1.000 | 0.294 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.807 | 1.237 | 0.584 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.772 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.613 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.013 | 1.217 | 0.090 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.220 | 1.271 | 0.112 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.983 | 1.759 | 0.068 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.946 | 1.454 | 0.066 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.916 | 1.174 | 0.063 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.689 | 1.143 | 0.032 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.509 | 0.682 | 0.191 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.491 | 0.647 | 0.206 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.527 | 0.608 | 0.251 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.522 | 0.651 | 0.136 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.774 | 1.277 | 0.132 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.118 | 1.290 | 0.255 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.085 | 1.189 | 0.240 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.004 | 1.242 | 0.126 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.729 | 0.685 | 0.130 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.349 | 1.435 | 0.294 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.517 | 1.730 | 0.358 | 0.548 |
| ett1/H/short | 48 | 35 | 1.220 | 1.422 | 0.252 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.583 | 1.582 | 0.383 | 0.501 |
| ett1/H/long | 720 | 21 | 1.561 | 1.553 | 0.388 | 0.513 |
| ett1/D/short | 30 | 21 | 1.672 | 1.760 | 0.314 | 0.423 |
| ett1/W/short | 8 | 14 | 1.292 | 1.375 | 0.273 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.895 | 0.953 | 0.074 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.142 | 1.213 | 0.137 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.147 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.802 | 0.789 | 0.073 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.167 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.194 | 2.153 | 0.222 | 0.282 |
| ett2/D/short | 30 | 21 | 2.688 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.460 | 1.350 | 0.161 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.435 | 1.374 | 0.054 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.752 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.848 | 0.998 | 0.067 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.636 | 0.883 | 0.054 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.228 | 1.281 | 0.107 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.259 | 1.249 | 0.124 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.254 | 1.518 | 0.081 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.566 | 0.809 | 0.319 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.032 | 1.225 | 0.641 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.307 | 1.507 | 0.471 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.353 | 1.472 | 0.531 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.549 | 0.825 | 0.617 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.146 | 1.244 | 0.732 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.032 | 1.166 | 0.713 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.426 | 1.406 | 0.620 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.860 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.355 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.826 | 1.003 | 0.027 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.757 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.061 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.857 | 0.969 | 0.025 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.142 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.833 | 1.572 | 0.544 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.296 | 1.854 | 0.715 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.483 | 1.676 | 0.285 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.551 | 1.529 | 0.269 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.485 | 1.280 | 0.236 | 0.825 |
