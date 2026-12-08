# GIFT-Eval dev split — c_e0_s0_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.786 (96) | 0.747 (54) | 0.821 (21) | 0.858 (21) |
| rel. WQL | 0.625 (96) | 0.589 (54) | 0.662 (21) | 0.690 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.934 | 5.145 | 0.110 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.342 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.973 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.587 | 2.898 | 0.046 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.278 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.208 | 1.228 | 0.041 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.793 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.923 | 1.140 | 0.070 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.987 | 1.206 | 0.074 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.826 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.127 | 1.479 | 0.093 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.227 | 1.333 | 0.096 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.414 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.218 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.680 | 0.909 | 0.704 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.325 | 1.039 | 0.492 | 0.474 |
| solar/10T/long | 720 | 685 | 1.502 | 1.575 | 0.544 | 0.691 |
| solar/H/short | 48 | 685 | 1.098 | 0.931 | 0.392 | 0.400 |
| solar/H/medium | 480 | 274 | 1.209 | 1.247 | 0.447 | 0.534 |
| solar/H/long | 720 | 274 | 1.010 | 1.008 | 0.319 | 0.365 |
| solar/D/short | 30 | 274 | 0.991 | 1.030 | 0.228 | 0.299 |
| solar/W/short | 8 | 137 | 0.958 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.801 | 0.933 | 0.057 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.294 | 50.555 | 0.039 | 0.133 |
| us_births/D/short | 30 | 5 | 0.382 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.091 | 0.543 | 0.025 | 0.016 |
| us_births/W/short | 8 | 5 | 1.255 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.304 | 5.270 | 0.318 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.641 | 0.771 | 0.293 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.326 | 1.662 | 0.336 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.535 | 2.025 | 0.553 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.906 | 1.116 | 0.428 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.904 | 1.128 | 0.458 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.856 | 1.038 | 0.466 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.993 | 1.362 | 0.383 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.739 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.799 | 1.237 | 0.574 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.775 | 1.113 | 0.384 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.591 | 0.954 | 0.050 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.966 | 1.217 | 0.087 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.081 | 1.271 | 0.097 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.877 | 1.759 | 0.061 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.845 | 1.454 | 0.059 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.800 | 1.174 | 0.056 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.588 | 1.143 | 0.028 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.506 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.483 | 0.647 | 0.199 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.499 | 0.608 | 0.233 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.507 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.715 | 1.277 | 0.119 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.984 | 1.290 | 0.221 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.976 | 1.189 | 0.207 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.975 | 1.242 | 0.116 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.714 | 0.685 | 0.142 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.335 | 1.435 | 0.295 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.499 | 1.730 | 0.360 | 0.548 |
| ett1/H/short | 48 | 35 | 1.146 | 1.422 | 0.246 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.520 | 1.582 | 0.368 | 0.501 |
| ett1/H/long | 720 | 21 | 1.528 | 1.553 | 0.380 | 0.513 |
| ett1/D/short | 30 | 21 | 1.564 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.307 | 1.375 | 0.281 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.747 | 0.953 | 0.061 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.134 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.159 | 1.379 | 0.136 | 0.209 |
| ett2/H/short | 48 | 35 | 0.774 | 0.789 | 0.068 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.157 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.110 | 2.153 | 0.212 | 0.282 |
| ett2/D/short | 30 | 21 | 2.735 | 2.846 | 0.172 | 0.227 |
| ett2/W/short | 8 | 14 | 1.310 | 1.350 | 0.149 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.439 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.710 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.884 | 0.998 | 0.068 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.641 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.172 | 1.281 | 0.091 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.258 | 1.249 | 0.120 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.279 | 1.518 | 0.081 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.546 | 0.809 | 0.319 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.047 | 1.225 | 0.662 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.325 | 1.507 | 0.493 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.373 | 1.472 | 0.487 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.518 | 0.825 | 0.625 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.133 | 1.244 | 0.676 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.078 | 1.166 | 0.730 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.383 | 1.406 | 0.557 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.945 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.898 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.292 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.780 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.820 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.985 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.147 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.882 | 1.572 | 0.565 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.387 | 1.854 | 0.748 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.472 | 1.676 | 0.275 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.533 | 1.529 | 0.265 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.446 | 1.280 | 0.223 | 0.825 |
