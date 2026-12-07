# GIFT-Eval dev split — e0_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.818 (96) | 0.785 (54) | 0.857 (21) | 0.869 (21) |
| rel. WQL | 0.646 (96) | 0.613 (54) | 0.690 (21) | 0.692 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.676 | 5.145 | 0.122 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.389 | 1.593 | 0.086 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.006 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.642 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.335 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.441 | 1.228 | 0.038 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.835 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.963 | 1.140 | 0.075 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.040 | 1.206 | 0.079 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.865 | 0.884 | 0.070 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.201 | 1.479 | 0.098 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.246 | 1.333 | 0.095 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.448 | 1.673 | 0.060 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.281 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.635 | 0.909 | 0.630 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.221 | 1.039 | 0.461 | 0.474 |
| solar/10T/long | 720 | 685 | 1.347 | 1.575 | 0.488 | 0.691 |
| solar/H/short | 48 | 685 | 1.083 | 0.931 | 0.393 | 0.400 |
| solar/H/medium | 480 | 274 | 1.253 | 1.247 | 0.467 | 0.534 |
| solar/H/long | 720 | 274 | 1.057 | 1.008 | 0.329 | 0.365 |
| solar/D/short | 30 | 274 | 0.989 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 0.997 | 0.995 | 0.113 | 0.147 |
| hospital/M/short | 12 | 767 | 0.805 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 42.498 | 50.555 | 0.061 | 0.133 |
| us_births/D/short | 30 | 5 | 0.510 | 1.856 | 0.027 | 0.122 |
| us_births/M/short | 12 | 2 | 1.441 | 0.543 | 0.030 | 0.016 |
| us_births/W/short | 8 | 5 | 1.272 | 1.510 | 0.015 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.844 | 5.270 | 0.346 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.671 | 0.771 | 0.308 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.665 | 1.662 | 0.421 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.605 | 2.025 | 0.573 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.912 | 1.116 | 0.431 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.897 | 1.128 | 0.458 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.851 | 1.038 | 0.456 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.999 | 1.362 | 0.382 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.744 | 1.000 | 0.284 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.807 | 1.237 | 0.582 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.782 | 1.113 | 0.392 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.602 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.074 | 1.217 | 0.095 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.114 | 1.271 | 0.101 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.944 | 1.759 | 0.066 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.882 | 1.454 | 0.062 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.837 | 1.174 | 0.058 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.609 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.513 | 0.682 | 0.192 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.494 | 0.647 | 0.205 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.520 | 0.608 | 0.242 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.511 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.802 | 1.277 | 0.135 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.995 | 1.290 | 0.223 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.026 | 1.189 | 0.218 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.042 | 1.242 | 0.126 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.698 | 0.685 | 0.132 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.372 | 1.435 | 0.318 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.518 | 1.730 | 0.379 | 0.548 |
| ett1/H/short | 48 | 35 | 1.169 | 1.422 | 0.245 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.472 | 1.582 | 0.353 | 0.501 |
| ett1/H/long | 720 | 21 | 1.494 | 1.553 | 0.374 | 0.513 |
| ett1/D/short | 30 | 21 | 1.714 | 1.760 | 0.309 | 0.423 |
| ett1/W/short | 8 | 14 | 1.336 | 1.375 | 0.280 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.823 | 0.953 | 0.066 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.139 | 1.213 | 0.137 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.115 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.805 | 0.789 | 0.072 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.149 | 2.249 | 0.214 | 0.283 |
| ett2/H/long | 720 | 21 | 2.169 | 2.153 | 0.221 | 0.282 |
| ett2/D/short | 30 | 21 | 2.754 | 2.846 | 0.172 | 0.227 |
| ett2/W/short | 8 | 14 | 1.414 | 1.350 | 0.154 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.438 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.730 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.886 | 0.998 | 0.065 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.664 | 0.883 | 0.048 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.185 | 1.281 | 0.094 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.201 | 1.249 | 0.120 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.274 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.589 | 0.809 | 0.361 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.093 | 1.225 | 0.733 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.352 | 1.507 | 0.515 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.412 | 1.472 | 0.497 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.576 | 0.825 | 0.522 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.216 | 1.244 | 0.704 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.120 | 1.166 | 0.701 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.426 | 1.406 | 0.590 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.843 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.196 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.309 | 1.003 | 0.015 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.767 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.970 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.024 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.154 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.921 | 1.572 | 0.587 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.350 | 1.854 | 0.739 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.506 | 1.676 | 0.295 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.555 | 1.529 | 0.275 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.480 | 1.280 | 0.236 | 0.825 |
