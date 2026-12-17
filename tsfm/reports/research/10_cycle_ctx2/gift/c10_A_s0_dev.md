# GIFT-Eval dev split — c10_A_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.756 (96) | 0.718 (54) | 0.795 (21) | 0.819 (21) |
| rel. WQL | 0.605 (96) | 0.570 (54) | 0.644 (21) | 0.662 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.635 | 5.145 | 0.107 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.300 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.961 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.449 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.292 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.996 | 1.228 | 0.041 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.733 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.887 | 1.140 | 0.069 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.949 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.800 | 0.884 | 0.066 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.049 | 1.479 | 0.088 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.166 | 1.333 | 0.087 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.377 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.309 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.611 | 0.909 | 0.631 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.044 | 1.039 | 0.396 | 0.474 |
| solar/10T/long | 720 | 685 | 1.243 | 1.575 | 0.453 | 0.691 |
| solar/H/short | 48 | 685 | 1.031 | 0.931 | 0.361 | 0.400 |
| solar/H/medium | 480 | 274 | 1.187 | 1.247 | 0.442 | 0.534 |
| solar/H/long | 720 | 274 | 0.993 | 1.008 | 0.318 | 0.365 |
| solar/D/short | 30 | 274 | 0.992 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.950 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.813 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.563 | 50.555 | 0.043 | 0.133 |
| us_births/D/short | 30 | 5 | 0.362 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.822 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.936 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.555 | 5.270 | 0.429 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.549 | 0.771 | 0.243 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.553 | 1.662 | 0.371 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.526 | 2.025 | 0.552 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.898 | 1.116 | 0.421 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.897 | 1.128 | 0.454 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.847 | 1.038 | 0.458 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.008 | 1.362 | 0.386 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.738 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.787 | 1.237 | 0.567 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.767 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.569 | 0.954 | 0.048 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.925 | 1.217 | 0.082 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.005 | 1.271 | 0.090 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.830 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.794 | 1.454 | 0.055 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.743 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.611 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.499 | 0.682 | 0.186 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.478 | 0.647 | 0.193 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.499 | 0.608 | 0.222 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.501 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.629 | 1.277 | 0.100 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.849 | 1.290 | 0.198 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.912 | 1.189 | 0.196 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.904 | 1.242 | 0.112 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.568 | 0.685 | 0.104 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.364 | 1.435 | 0.296 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.511 | 1.730 | 0.356 | 0.548 |
| ett1/H/short | 48 | 35 | 1.148 | 1.422 | 0.250 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.423 | 1.582 | 0.343 | 0.501 |
| ett1/H/long | 720 | 21 | 1.413 | 1.553 | 0.353 | 0.513 |
| ett1/D/short | 30 | 21 | 1.543 | 1.760 | 0.292 | 0.423 |
| ett1/W/short | 8 | 14 | 1.415 | 1.375 | 0.305 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.724 | 0.953 | 0.058 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.119 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.165 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.717 | 0.789 | 0.061 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.125 | 2.249 | 0.211 | 0.283 |
| ett2/H/long | 720 | 21 | 2.103 | 2.153 | 0.211 | 0.282 |
| ett2/D/short | 30 | 21 | 2.700 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.303 | 1.350 | 0.156 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.436 | 1.374 | 0.061 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.689 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.830 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.620 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.158 | 1.281 | 0.092 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.164 | 1.249 | 0.123 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.295 | 1.518 | 0.087 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.526 | 0.809 | 0.312 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.023 | 1.225 | 0.633 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.269 | 1.507 | 0.468 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.267 | 1.472 | 0.466 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.488 | 0.825 | 0.466 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.079 | 1.244 | 0.680 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.986 | 1.166 | 0.676 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.258 | 1.406 | 0.541 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.766 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.039 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.227 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.708 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.887 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.960 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.151 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.823 | 1.572 | 0.517 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.236 | 1.854 | 0.672 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.454 | 1.676 | 0.272 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.541 | 1.529 | 0.267 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.481 | 1.280 | 0.243 | 0.825 |
