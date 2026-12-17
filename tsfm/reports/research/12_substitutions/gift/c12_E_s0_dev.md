# GIFT-Eval dev split — c12_E_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.762 (96) | 0.722 (54) | 0.803 (21) | 0.830 (21) |
| rel. WQL | 0.607 (96) | 0.570 (54) | 0.648 (21) | 0.665 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.402 | 5.145 | 0.101 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.286 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.952 | 1.238 | 0.089 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.504 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.305 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.024 | 1.228 | 0.040 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.734 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.882 | 1.140 | 0.068 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.943 | 1.206 | 0.074 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.788 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.053 | 1.479 | 0.095 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.165 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.373 | 1.673 | 0.056 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.285 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 0.694 | 0.909 | 0.726 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.042 | 1.039 | 0.396 | 0.474 |
| solar/10T/long | 720 | 685 | 1.190 | 1.575 | 0.431 | 0.691 |
| solar/H/short | 48 | 685 | 1.071 | 0.931 | 0.372 | 0.400 |
| solar/H/medium | 480 | 274 | 1.184 | 1.247 | 0.439 | 0.534 |
| solar/H/long | 720 | 274 | 1.011 | 1.008 | 0.319 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.949 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.815 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.345 | 50.555 | 0.043 | 0.133 |
| us_births/D/short | 30 | 5 | 0.374 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.814 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.981 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.339 | 5.270 | 0.403 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.571 | 0.771 | 0.248 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.500 | 1.662 | 0.364 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.533 | 2.025 | 0.547 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.912 | 1.116 | 0.433 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.452 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.852 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.004 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.734 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.790 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.770 | 1.113 | 0.376 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.573 | 0.954 | 0.049 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.969 | 1.217 | 0.086 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.063 | 1.271 | 0.096 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.836 | 1.759 | 0.059 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.797 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.755 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.600 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.196 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.500 | 0.608 | 0.227 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.500 | 0.651 | 0.126 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.616 | 1.277 | 0.102 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.871 | 1.290 | 0.202 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.925 | 1.189 | 0.200 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.900 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.601 | 0.685 | 0.111 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.368 | 1.435 | 0.298 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.500 | 1.730 | 0.354 | 0.548 |
| ett1/H/short | 48 | 35 | 1.142 | 1.422 | 0.244 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.438 | 1.582 | 0.347 | 0.501 |
| ett1/H/long | 720 | 21 | 1.433 | 1.553 | 0.358 | 0.513 |
| ett1/D/short | 30 | 21 | 1.549 | 1.760 | 0.293 | 0.423 |
| ett1/W/short | 8 | 14 | 1.316 | 1.375 | 0.282 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.743 | 0.953 | 0.059 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.142 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.151 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.729 | 0.789 | 0.062 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.156 | 2.249 | 0.211 | 0.283 |
| ett2/H/long | 720 | 21 | 2.122 | 2.153 | 0.210 | 0.282 |
| ett2/D/short | 30 | 21 | 2.654 | 2.846 | 0.161 | 0.227 |
| ett2/W/short | 8 | 14 | 1.309 | 1.350 | 0.153 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.427 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.674 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.836 | 0.998 | 0.061 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.614 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.164 | 1.281 | 0.091 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.150 | 1.249 | 0.120 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.283 | 1.518 | 0.084 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.528 | 0.809 | 0.310 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.035 | 1.225 | 0.640 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.300 | 1.507 | 0.475 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.314 | 1.472 | 0.475 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.494 | 0.825 | 0.471 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.085 | 1.244 | 0.667 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.983 | 1.166 | 0.650 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.269 | 1.406 | 0.561 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.784 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.110 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.405 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.759 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.921 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.038 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.153 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.817 | 1.572 | 0.508 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.225 | 1.854 | 0.657 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.475 | 1.676 | 0.284 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.536 | 1.529 | 0.265 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.471 | 1.280 | 0.235 | 0.825 |
