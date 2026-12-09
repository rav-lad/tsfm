# GIFT-Eval dev split — r09_cap2_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.781 (96) | 0.734 (54) | 0.829 (21) | 0.864 (21) |
| rel. WQL | 0.624 (96) | 0.578 (54) | 0.675 (21) | 0.701 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.274 | 5.145 | 0.098 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.301 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.970 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.486 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.303 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.211 | 1.228 | 0.041 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.813 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.990 | 1.140 | 0.081 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.081 | 1.206 | 0.083 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.815 | 0.884 | 0.066 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.111 | 1.479 | 0.096 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.188 | 1.333 | 0.091 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.409 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.274 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.720 | 0.909 | 0.719 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.267 | 1.039 | 0.449 | 0.474 |
| solar/10T/long | 720 | 685 | 1.476 | 1.575 | 0.513 | 0.691 |
| solar/H/short | 48 | 685 | 1.148 | 0.931 | 0.398 | 0.400 |
| solar/H/medium | 480 | 274 | 1.192 | 1.247 | 0.443 | 0.534 |
| solar/H/long | 720 | 274 | 1.022 | 1.008 | 0.322 | 0.365 |
| solar/D/short | 30 | 274 | 0.997 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.967 | 0.995 | 0.113 | 0.147 |
| hospital/M/short | 12 | 767 | 0.817 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.537 | 50.555 | 0.046 | 0.133 |
| us_births/D/short | 30 | 5 | 0.393 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.822 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.838 | 1.510 | 0.010 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.537 | 5.270 | 0.338 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.628 | 0.771 | 0.283 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.329 | 1.662 | 0.326 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.530 | 2.025 | 0.550 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.914 | 1.116 | 0.432 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.903 | 1.128 | 0.457 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.851 | 1.038 | 0.458 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.991 | 1.362 | 0.380 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.739 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.796 | 1.237 | 0.574 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.780 | 1.113 | 0.383 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.595 | 0.954 | 0.051 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.944 | 1.217 | 0.085 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.100 | 1.271 | 0.100 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.883 | 1.759 | 0.061 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.853 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.814 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.609 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.507 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.483 | 0.647 | 0.200 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.499 | 0.608 | 0.233 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.514 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.735 | 1.277 | 0.117 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.937 | 1.290 | 0.221 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.957 | 1.189 | 0.214 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.841 | 1.242 | 0.107 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.631 | 0.685 | 0.116 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.347 | 1.435 | 0.307 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.571 | 1.730 | 0.386 | 0.548 |
| ett1/H/short | 48 | 35 | 1.172 | 1.422 | 0.248 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.480 | 1.582 | 0.356 | 0.501 |
| ett1/H/long | 720 | 21 | 1.457 | 1.553 | 0.363 | 0.513 |
| ett1/D/short | 30 | 21 | 1.604 | 1.760 | 0.307 | 0.423 |
| ett1/W/short | 8 | 14 | 1.331 | 1.375 | 0.270 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.783 | 0.953 | 0.062 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.119 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.129 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.725 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.141 | 2.249 | 0.212 | 0.283 |
| ett2/H/long | 720 | 21 | 2.152 | 2.153 | 0.215 | 0.282 |
| ett2/D/short | 30 | 21 | 2.727 | 2.846 | 0.165 | 0.227 |
| ett2/W/short | 8 | 14 | 1.275 | 1.350 | 0.146 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.448 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.660 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.887 | 0.998 | 0.066 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.606 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.147 | 1.281 | 0.095 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.241 | 1.249 | 0.121 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.293 | 1.518 | 0.080 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.540 | 0.809 | 0.320 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.045 | 1.225 | 0.627 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.330 | 1.507 | 0.486 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.401 | 1.472 | 0.501 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.497 | 0.825 | 0.503 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.108 | 1.244 | 0.687 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.031 | 1.166 | 0.736 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.351 | 1.406 | 0.566 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.812 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.059 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.261 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.728 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.918 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.034 | 0.969 | 0.017 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.164 | 1.276 | 0.071 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.939 | 1.572 | 0.590 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.501 | 1.854 | 0.803 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.499 | 1.676 | 0.292 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.583 | 1.529 | 0.291 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.464 | 1.280 | 0.235 | 0.825 |
