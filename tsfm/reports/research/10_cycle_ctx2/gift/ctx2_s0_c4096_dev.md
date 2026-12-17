# GIFT-Eval dev split — ctx2_s0_c4096_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.764 (96) | 0.723 (54) | 0.809 (21) | 0.831 (21) |
| rel. WQL | 0.608 (96) | 0.572 (54) | 0.649 (21) | 0.665 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.486 | 5.145 | 0.103 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.293 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.957 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.503 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.311 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.982 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.743 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.892 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.960 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.780 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.043 | 1.479 | 0.090 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.156 | 1.333 | 0.087 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.369 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.302 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.729 | 0.909 | 0.758 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.026 | 1.039 | 0.388 | 0.474 |
| solar/10T/long | 720 | 685 | 1.184 | 1.575 | 0.424 | 0.691 |
| solar/H/short | 48 | 685 | 1.035 | 0.931 | 0.356 | 0.400 |
| solar/H/medium | 480 | 274 | 1.169 | 1.247 | 0.434 | 0.534 |
| solar/H/long | 720 | 274 | 1.003 | 1.008 | 0.317 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.919 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.818 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.077 | 50.555 | 0.041 | 0.133 |
| us_births/D/short | 30 | 5 | 0.384 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.767 | 0.543 | 0.018 | 0.016 |
| us_births/W/short | 8 | 5 | 0.991 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.513 | 5.270 | 0.414 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.562 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.541 | 1.662 | 0.368 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.505 | 2.025 | 0.544 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.905 | 1.116 | 0.425 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.896 | 1.128 | 0.454 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.853 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.007 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.790 | 1.237 | 0.571 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.767 | 1.113 | 0.374 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.584 | 0.954 | 0.050 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.947 | 1.217 | 0.084 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.082 | 1.271 | 0.098 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.833 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.798 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.759 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.608 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.502 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.478 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.501 | 0.608 | 0.226 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.505 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.640 | 1.277 | 0.104 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.871 | 1.290 | 0.204 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.929 | 1.189 | 0.200 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.903 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.566 | 0.685 | 0.103 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.354 | 1.435 | 0.298 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.495 | 1.730 | 0.357 | 0.548 |
| ett1/H/short | 48 | 35 | 1.160 | 1.422 | 0.250 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.441 | 1.582 | 0.348 | 0.501 |
| ett1/H/long | 720 | 21 | 1.426 | 1.553 | 0.355 | 0.513 |
| ett1/D/short | 30 | 21 | 1.587 | 1.760 | 0.295 | 0.423 |
| ett1/W/short | 8 | 14 | 1.363 | 1.375 | 0.289 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.738 | 0.953 | 0.059 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.137 | 1.213 | 0.134 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.160 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.737 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.126 | 2.249 | 0.208 | 0.283 |
| ett2/H/long | 720 | 21 | 2.111 | 2.153 | 0.208 | 0.282 |
| ett2/D/short | 30 | 21 | 2.712 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.326 | 1.350 | 0.158 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.427 | 1.374 | 0.057 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.678 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.831 | 0.998 | 0.059 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.623 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.148 | 1.281 | 0.089 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.139 | 1.249 | 0.118 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.264 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.530 | 0.809 | 0.309 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.038 | 1.225 | 0.633 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.287 | 1.507 | 0.466 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.294 | 1.472 | 0.472 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.500 | 0.825 | 0.465 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.093 | 1.244 | 0.671 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.989 | 1.166 | 0.665 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.275 | 1.406 | 0.553 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.792 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.252 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.412 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.722 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.999 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.075 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.153 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.836 | 1.572 | 0.521 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.229 | 1.854 | 0.659 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.466 | 1.676 | 0.276 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.537 | 1.529 | 0.263 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.472 | 1.280 | 0.239 | 0.825 |
