# GIFT-Eval dev split — e0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.838 (96) | 0.798 (54) | 0.867 (21) | 0.919 (21) |
| rel. WQL | 0.663 (96) | 0.626 (54) | 0.697 (21) | 0.733 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.129 | 5.145 | 0.113 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.373 | 1.593 | 0.086 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.013 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.694 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.313 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.812 | 1.228 | 0.042 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.843 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.952 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.035 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.911 | 0.884 | 0.072 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.236 | 1.479 | 0.103 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.261 | 1.333 | 0.097 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.455 | 1.673 | 0.062 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.293 | 1.264 | 0.061 | 0.076 |
| solar/10T/short | 48 | 685 | 0.848 | 0.909 | 0.859 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.132 | 1.039 | 0.422 | 0.474 |
| solar/10T/long | 720 | 685 | 1.350 | 1.575 | 0.484 | 0.691 |
| solar/H/short | 48 | 685 | 1.132 | 0.931 | 0.401 | 0.400 |
| solar/H/medium | 480 | 274 | 1.257 | 1.247 | 0.468 | 0.534 |
| solar/H/long | 720 | 274 | 1.064 | 1.008 | 0.332 | 0.365 |
| solar/D/short | 30 | 274 | 0.989 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.956 | 0.995 | 0.112 | 0.147 |
| hospital/M/short | 12 | 767 | 0.805 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 42.373 | 50.555 | 0.061 | 0.133 |
| us_births/D/short | 30 | 5 | 0.422 | 1.856 | 0.023 | 0.122 |
| us_births/M/short | 12 | 2 | 1.302 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.268 | 1.510 | 0.015 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.829 | 5.270 | 0.352 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.628 | 0.771 | 0.280 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.544 | 1.662 | 0.383 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.646 | 2.025 | 0.581 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.907 | 1.116 | 0.432 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.914 | 1.128 | 0.466 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.859 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.002 | 1.362 | 0.386 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.746 | 1.000 | 0.284 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.807 | 1.237 | 0.587 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.777 | 1.113 | 0.384 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.605 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.032 | 1.217 | 0.092 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.187 | 1.271 | 0.109 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.973 | 1.759 | 0.068 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.929 | 1.454 | 0.065 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.879 | 1.174 | 0.061 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.594 | 1.143 | 0.028 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.197 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.518 | 0.608 | 0.238 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.508 | 0.651 | 0.132 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.918 | 1.277 | 0.154 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.060 | 1.290 | 0.243 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.076 | 1.189 | 0.233 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.023 | 1.242 | 0.124 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.663 | 0.685 | 0.119 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.373 | 1.435 | 0.312 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.505 | 1.730 | 0.366 | 0.548 |
| ett1/H/short | 48 | 35 | 1.216 | 1.422 | 0.258 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.505 | 1.582 | 0.360 | 0.501 |
| ett1/H/long | 720 | 21 | 1.524 | 1.553 | 0.386 | 0.513 |
| ett1/D/short | 30 | 21 | 1.646 | 1.760 | 0.309 | 0.423 |
| ett1/W/short | 8 | 14 | 1.326 | 1.375 | 0.276 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.878 | 0.953 | 0.072 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.130 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.121 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.813 | 0.789 | 0.073 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.153 | 2.249 | 0.213 | 0.283 |
| ett2/H/long | 720 | 21 | 2.169 | 2.153 | 0.218 | 0.282 |
| ett2/D/short | 30 | 21 | 2.836 | 2.846 | 0.181 | 0.227 |
| ett2/W/short | 8 | 14 | 1.395 | 1.350 | 0.158 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.443 | 1.374 | 0.061 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.738 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.886 | 0.998 | 0.067 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.657 | 0.883 | 0.049 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.124 | 1.281 | 0.098 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.227 | 1.249 | 0.128 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.323 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.579 | 0.809 | 0.347 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.079 | 1.225 | 0.684 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.356 | 1.507 | 0.521 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.439 | 1.472 | 0.501 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.561 | 0.825 | 0.553 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.184 | 1.244 | 0.689 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.095 | 1.166 | 0.758 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.433 | 1.406 | 0.557 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.252 | 0.874 | 0.014 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.355 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.195 | 1.003 | 0.022 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.003 | 0.869 | 0.015 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.067 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.504 | 0.969 | 0.021 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.149 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.962 | 1.572 | 0.605 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.425 | 1.854 | 0.768 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.506 | 1.676 | 0.298 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.567 | 1.529 | 0.278 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.489 | 1.280 | 0.244 | 0.825 |
