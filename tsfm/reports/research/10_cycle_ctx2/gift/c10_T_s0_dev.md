# GIFT-Eval dev split — c10_T_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.764 (96) | 0.724 (54) | 0.809 (21) | 0.829 (21) |
| rel. WQL | 0.608 (96) | 0.572 (54) | 0.650 (21) | 0.666 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.524 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.295 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.956 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.503 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.330 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.976 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.739 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.893 | 1.140 | 0.070 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.955 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.787 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.046 | 1.479 | 0.091 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.162 | 1.333 | 0.088 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.373 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.294 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 0.669 | 0.909 | 0.701 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.043 | 1.039 | 0.395 | 0.474 |
| solar/10T/long | 720 | 685 | 1.214 | 1.575 | 0.442 | 0.691 |
| solar/H/short | 48 | 685 | 1.044 | 0.931 | 0.358 | 0.400 |
| solar/H/medium | 480 | 274 | 1.180 | 1.247 | 0.436 | 0.534 |
| solar/H/long | 720 | 274 | 1.007 | 1.008 | 0.316 | 0.365 |
| solar/D/short | 30 | 274 | 0.996 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.933 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.820 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.963 | 50.555 | 0.039 | 0.133 |
| us_births/D/short | 30 | 5 | 0.376 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.817 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.968 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.849 | 5.270 | 0.446 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.556 | 0.771 | 0.246 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.526 | 1.662 | 0.365 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.516 | 2.025 | 0.547 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.907 | 1.116 | 0.427 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.895 | 1.128 | 0.454 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.852 | 1.038 | 0.461 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.006 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.790 | 1.237 | 0.573 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.773 | 1.113 | 0.376 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.574 | 0.954 | 0.049 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.929 | 1.217 | 0.082 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.067 | 1.271 | 0.097 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.832 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.796 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.756 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.608 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.502 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.502 | 0.608 | 0.225 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.503 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.630 | 1.277 | 0.102 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.872 | 1.290 | 0.204 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.930 | 1.189 | 0.201 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.895 | 1.242 | 0.110 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.564 | 0.685 | 0.103 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.357 | 1.435 | 0.296 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.482 | 1.730 | 0.350 | 0.548 |
| ett1/H/short | 48 | 35 | 1.160 | 1.422 | 0.249 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.437 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.424 | 1.553 | 0.356 | 0.513 |
| ett1/D/short | 30 | 21 | 1.588 | 1.760 | 0.292 | 0.423 |
| ett1/W/short | 8 | 14 | 1.376 | 1.375 | 0.291 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.742 | 0.953 | 0.059 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.135 | 1.213 | 0.134 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.162 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.734 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.111 | 2.249 | 0.207 | 0.283 |
| ett2/H/long | 720 | 21 | 2.107 | 2.153 | 0.208 | 0.282 |
| ett2/D/short | 30 | 21 | 2.711 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.319 | 1.350 | 0.154 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.434 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.679 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.830 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.616 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.161 | 1.281 | 0.091 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.149 | 1.249 | 0.119 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.266 | 1.518 | 0.086 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.529 | 0.809 | 0.308 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.040 | 1.225 | 0.633 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.279 | 1.507 | 0.466 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.297 | 1.472 | 0.477 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.499 | 0.825 | 0.474 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.090 | 1.244 | 0.675 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.989 | 1.166 | 0.678 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.264 | 1.406 | 0.554 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.821 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.243 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.372 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.726 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.994 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.041 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.152 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.836 | 1.572 | 0.521 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.247 | 1.854 | 0.666 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.463 | 1.676 | 0.275 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.533 | 1.529 | 0.261 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.469 | 1.280 | 0.237 | 0.825 |
