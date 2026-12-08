# GIFT-Eval dev split — b_linear_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.806 (96) | 0.751 (54) | 0.850 (21) | 0.914 (21) |
| rel. WQL | 0.641 (96) | 0.592 (54) | 0.691 (21) | 0.729 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.835 | 5.145 | 0.109 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.310 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.997 | 1.238 | 0.093 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.551 | 2.898 | 0.048 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.394 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.142 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.794 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.938 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.054 | 1.206 | 0.081 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.806 | 0.884 | 0.066 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.106 | 1.479 | 0.091 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.206 | 1.333 | 0.092 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.409 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.298 | 1.264 | 0.057 | 0.076 |
| solar/10T/short | 48 | 685 | 0.699 | 0.909 | 0.709 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.229 | 1.039 | 0.471 | 0.474 |
| solar/10T/long | 720 | 685 | 1.444 | 1.575 | 0.540 | 0.691 |
| solar/H/short | 48 | 685 | 1.182 | 0.931 | 0.428 | 0.400 |
| solar/H/medium | 480 | 274 | 1.222 | 1.247 | 0.457 | 0.534 |
| solar/H/long | 720 | 274 | 1.037 | 1.008 | 0.332 | 0.365 |
| solar/D/short | 30 | 274 | 0.979 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.917 | 0.995 | 0.107 | 0.147 |
| hospital/M/short | 12 | 767 | 0.805 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 39.684 | 50.555 | 0.041 | 0.133 |
| us_births/D/short | 30 | 5 | 0.403 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.862 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 1.148 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.428 | 5.270 | 0.337 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.668 | 0.771 | 0.307 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.407 | 1.662 | 0.354 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.618 | 2.025 | 0.578 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.911 | 1.116 | 0.431 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.900 | 1.128 | 0.462 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.994 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.744 | 1.000 | 0.284 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.803 | 1.237 | 0.579 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.766 | 1.113 | 0.379 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.630 | 0.954 | 0.055 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.928 | 1.217 | 0.083 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.151 | 1.271 | 0.105 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.915 | 1.759 | 0.065 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.875 | 1.454 | 0.063 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.841 | 1.174 | 0.059 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.614 | 1.143 | 0.030 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.512 | 0.682 | 0.191 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.492 | 0.647 | 0.206 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.503 | 0.608 | 0.242 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.518 | 0.651 | 0.135 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.707 | 1.277 | 0.125 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.978 | 1.290 | 0.225 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.995 | 1.189 | 0.222 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.888 | 1.242 | 0.116 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.614 | 0.685 | 0.110 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.360 | 1.435 | 0.312 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.535 | 1.730 | 0.387 | 0.548 |
| ett1/H/short | 48 | 35 | 1.184 | 1.422 | 0.257 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.498 | 1.582 | 0.367 | 0.501 |
| ett1/H/long | 720 | 21 | 1.472 | 1.553 | 0.374 | 0.513 |
| ett1/D/short | 30 | 21 | 1.579 | 1.760 | 0.296 | 0.423 |
| ett1/W/short | 8 | 14 | 1.234 | 1.375 | 0.254 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.878 | 0.953 | 0.070 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.150 | 1.213 | 0.138 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.144 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.759 | 0.789 | 0.066 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.131 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.160 | 2.153 | 0.216 | 0.282 |
| ett2/D/short | 30 | 21 | 2.628 | 2.846 | 0.176 | 0.227 |
| ett2/W/short | 8 | 14 | 1.381 | 1.350 | 0.156 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.447 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.735 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.890 | 0.998 | 0.066 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.627 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.139 | 1.281 | 0.092 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.210 | 1.249 | 0.115 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.324 | 1.518 | 0.080 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.573 | 0.809 | 0.357 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.058 | 1.225 | 0.680 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.337 | 1.507 | 0.503 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.426 | 1.472 | 0.501 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.548 | 0.825 | 0.524 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.170 | 1.244 | 0.746 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.070 | 1.166 | 0.747 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.412 | 1.406 | 0.595 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.880 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.335 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.398 | 1.003 | 0.022 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.772 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.042 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.560 | 0.969 | 0.021 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.155 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.937 | 1.572 | 0.598 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.386 | 1.854 | 0.758 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.521 | 1.676 | 0.309 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.561 | 1.529 | 0.282 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.489 | 1.280 | 0.251 | 0.825 |
