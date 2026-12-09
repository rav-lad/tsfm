# GIFT-Eval dev split — r09_ctx2_s0_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.768 (96) | 0.723 (54) | 0.814 (21) | 0.846 (21) |
| rel. WQL | 0.613 (96) | 0.572 (54) | 0.656 (21) | 0.682 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.486 | 5.145 | 0.103 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.293 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.957 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.502 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.291 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.982 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.748 | 1.050 | 0.052 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.900 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.980 | 1.206 | 0.076 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.761 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.033 | 1.479 | 0.087 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.150 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.369 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.302 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.716 | 0.909 | 0.742 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.079 | 1.039 | 0.406 | 0.474 |
| solar/10T/long | 720 | 685 | 1.211 | 1.575 | 0.434 | 0.691 |
| solar/H/short | 48 | 685 | 1.038 | 0.931 | 0.354 | 0.400 |
| solar/H/medium | 480 | 274 | 1.163 | 1.247 | 0.431 | 0.534 |
| solar/H/long | 720 | 274 | 1.009 | 1.008 | 0.317 | 0.365 |
| solar/D/short | 30 | 274 | 0.995 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.919 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.818 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.077 | 50.555 | 0.041 | 0.133 |
| us_births/D/short | 30 | 5 | 0.391 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.767 | 0.543 | 0.018 | 0.016 |
| us_births/W/short | 8 | 5 | 0.991 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.440 | 5.270 | 0.406 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.562 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.527 | 1.662 | 0.367 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.505 | 2.025 | 0.544 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.918 | 1.116 | 0.431 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.451 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.857 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.007 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.790 | 1.237 | 0.571 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.767 | 1.113 | 0.374 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.596 | 0.954 | 0.051 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.936 | 1.217 | 0.083 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.108 | 1.271 | 0.100 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.835 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.800 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.765 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.608 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.478 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.501 | 0.608 | 0.226 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.505 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.611 | 1.277 | 0.099 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.903 | 1.290 | 0.212 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.916 | 1.189 | 0.202 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.903 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.591 | 0.685 | 0.106 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.319 | 1.435 | 0.297 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.516 | 1.730 | 0.372 | 0.548 |
| ett1/H/short | 48 | 35 | 1.120 | 1.422 | 0.237 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.477 | 1.582 | 0.356 | 0.501 |
| ett1/H/long | 720 | 21 | 1.468 | 1.553 | 0.366 | 0.513 |
| ett1/D/short | 30 | 21 | 1.587 | 1.760 | 0.295 | 0.423 |
| ett1/W/short | 8 | 14 | 1.363 | 1.375 | 0.289 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.731 | 0.953 | 0.058 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.127 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.151 | 1.379 | 0.132 | 0.209 |
| ett2/H/short | 48 | 35 | 0.719 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.122 | 2.249 | 0.211 | 0.283 |
| ett2/H/long | 720 | 21 | 2.139 | 2.153 | 0.214 | 0.282 |
| ett2/D/short | 30 | 21 | 2.712 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.326 | 1.350 | 0.158 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.432 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.702 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.871 | 0.998 | 0.062 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.615 | 0.883 | 0.042 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.095 | 1.281 | 0.084 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.194 | 1.249 | 0.115 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.264 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.531 | 0.809 | 0.308 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.040 | 1.225 | 0.641 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.283 | 1.507 | 0.481 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.294 | 1.472 | 0.472 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.494 | 0.825 | 0.476 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.104 | 1.244 | 0.719 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.992 | 1.166 | 0.738 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.275 | 1.406 | 0.553 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.838 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.219 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.456 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.757 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.990 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.105 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.152 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.921 | 1.572 | 0.585 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.359 | 1.854 | 0.745 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.462 | 1.676 | 0.276 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.537 | 1.529 | 0.263 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.472 | 1.280 | 0.239 | 0.825 |
