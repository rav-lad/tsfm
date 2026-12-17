# GIFT-Eval dev split — c16_T0_devclean

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.782 (96) | 0.758 (54) | 0.795 (21) | 0.831 (21) |
| rel. WQL | 0.620 (96) | 0.593 (54) | 0.648 (21) | 0.665 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.524 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.295 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.956 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.503 | 2.898 | 0.045 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.330 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.976 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.713 | 0.828 | 0.056 | 0.078 |
| electricity/15T/medium | 480 | 1850 | 1.033 | 1.305 | 0.103 | 0.137 |
| electricity/15T/long | 720 | 1850 | 0.923 | 1.067 | 0.083 | 0.107 |
| electricity/H/short | 48 | 1850 | 0.778 | 0.918 | 0.059 | 0.082 |
| electricity/H/medium | 480 | 1850 | 1.022 | 1.458 | 0.091 | 0.148 |
| electricity/H/long | 720 | 1850 | 1.088 | 1.284 | 0.086 | 0.116 |
| electricity/D/short | 30 | 1850 | 1.266 | 1.620 | 0.056 | 0.090 |
| electricity/W/short | 8 | 1110 | 1.294 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 1.549 | 0.842 | 1.723 | 1.141 |
| solar/10T/medium | 480 | 685 | 1.477 | 1.615 | 0.598 | 0.756 |
| solar/10T/long | 720 | 685 | 1.088 | 1.102 | 0.387 | 0.460 |
| solar/H/short | 48 | 685 | 1.379 | 1.146 | 0.560 | 0.552 |
| solar/H/medium | 480 | 274 | 1.078 | 1.095 | 0.336 | 0.399 |
| solar/H/long | 720 | 137 | 1.092 | 1.079 | 0.348 | 0.407 |
| solar/D/short | 30 | 137 | 1.004 | 1.134 | 0.222 | 0.332 |
| solar/W/short | 8 | 137 | 0.807 | 0.821 | 0.096 | 0.118 |
| hospital/M/short | 12 | 767 | 0.820 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.963 | 50.555 | 0.039 | 0.133 |
| us_births/D/short | 30 | 5 | 0.370 | 2.013 | 0.018 | 0.124 |
| us_births/M/short | 12 | 2 | 0.826 | 0.627 | 0.020 | 0.019 |
| us_births/W/short | 8 | 5 | 0.968 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 0.994 | 1.034 | 0.253 | 0.310 |
| saugeen/M/short | 12 | 5 | 0.556 | 0.771 | 0.246 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.642 | 1.407 | 0.524 | 0.548 |
| temperature_rain/D/short | 30 | 96216 | 1.516 | 2.025 | 0.547 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.742 | 1.113 | 0.434 | 0.851 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.869 | 1.194 | 0.447 | 0.752 |
| kdd_cup_2018/H/long | 720 | 540 | 0.861 | 1.147 | 0.464 | 0.839 |
| kdd_cup_2018/D/short | 30 | 540 | 1.022 | 1.916 | 0.404 | 1.062 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.808 | 1.130 | 0.559 | 0.909 |
| hierarchical_sales/W/short | 8 | 354 | 0.773 | 1.113 | 0.376 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.728 | 1.627 | 0.063 | 0.175 |
| loop_seattle/5T/medium | 480 | 1615 | 0.994 | 1.245 | 0.089 | 0.138 |
| loop_seattle/5T/long | 720 | 1615 | 0.917 | 1.131 | 0.083 | 0.127 |
| loop_seattle/H/short | 48 | 1615 | 0.793 | 1.427 | 0.055 | 0.122 |
| loop_seattle/H/medium | 480 | 646 | 0.771 | 1.476 | 0.054 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.764 | 1.284 | 0.053 | 0.107 |
| loop_seattle/D/short | 30 | 646 | 0.629 | 1.111 | 0.030 | 0.067 |
| sz_taxi/15T/short | 48 | 780 | 0.485 | 0.661 | 0.188 | 0.326 |
| sz_taxi/15T/medium | 480 | 156 | 0.478 | 0.635 | 0.201 | 0.328 |
| sz_taxi/15T/long | 720 | 156 | 0.502 | 0.608 | 0.225 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.475 | 0.593 | 0.128 | 0.200 |
| m_dense/H/short | 48 | 150 | 0.740 | 1.396 | 0.124 | 0.279 |
| m_dense/H/medium | 480 | 120 | 0.904 | 1.208 | 0.201 | 0.317 |
| m_dense/H/long | 720 | 90 | 0.964 | 1.483 | 0.208 | 0.417 |
| m_dense/D/short | 30 | 90 | 0.914 | 1.721 | 0.114 | 0.277 |
| ett1/15T/short | 48 | 35 | 0.519 | 0.672 | 0.201 | 0.314 |
| ett1/15T/medium | 480 | 35 | 1.001 | 1.036 | 0.308 | 0.404 |
| ett1/15T/long | 720 | 35 | 1.027 | 1.052 | 0.288 | 0.374 |
| ett1/H/short | 48 | 35 | 0.973 | 0.804 | 0.343 | 0.358 |
| ett1/H/medium | 480 | 28 | 1.108 | 1.125 | 0.282 | 0.363 |
| ett1/H/long | 720 | 21 | 1.102 | 1.222 | 0.286 | 0.396 |
| ett1/D/short | 30 | 21 | 1.167 | 1.345 | 0.230 | 0.351 |
| ett1/W/short | 8 | 14 | 1.376 | 1.375 | 0.291 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.653 | 0.950 | 0.092 | 0.167 |
| ett2/15T/medium | 480 | 35 | 1.389 | 1.393 | 0.184 | 0.230 |
| ett2/15T/long | 720 | 35 | 1.646 | 1.914 | 0.205 | 0.311 |
| ett2/H/short | 48 | 35 | 0.986 | 0.953 | 0.126 | 0.148 |
| ett2/H/medium | 480 | 28 | 2.011 | 2.281 | 0.213 | 0.309 |
| ett2/H/long | 720 | 21 | 1.857 | 2.146 | 0.195 | 0.278 |
| ett2/D/short | 30 | 21 | 2.777 | 3.135 | 0.184 | 0.272 |
| ett2/W/short | 8 | 14 | 1.319 | 1.350 | 0.154 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.353 | 1.052 | 0.056 | 0.149 |
| jena_weather/10T/medium | 480 | 105 | 0.693 | 0.923 | 0.083 | 0.116 |
| jena_weather/10T/long | 720 | 105 | 0.796 | 0.944 | 0.094 | 0.130 |
| jena_weather/H/short | 48 | 105 | 0.678 | 0.837 | 0.063 | 0.094 |
| jena_weather/H/medium | 480 | 42 | 1.067 | 1.209 | 0.116 | 0.136 |
| jena_weather/H/long | 720 | 42 | 1.150 | 1.334 | 0.115 | 0.177 |
| jena_weather/D/short | 30 | 42 | 1.226 | 1.474 | 0.075 | 0.119 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.766 | 1.262 | 0.288 | 1.513 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.056 | 1.236 | 0.455 | 0.813 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.279 | 1.507 | 0.466 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.164 | 1.310 | 0.466 | 0.679 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.691 | 0.907 | 0.419 | 1.254 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 0.921 | 1.041 | 0.608 | 0.833 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.989 | 1.166 | 0.678 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.519 | 1.667 | 0.536 | 0.702 |
| bizitobs_application/10S/short | 60 | 10 | 0.945 | 0.782 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.243 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.139 | 0.749 | 0.012 | 0.013 |
| bizitobs_service/10S/short | 60 | 210 | 0.741 | 0.858 | 0.012 | 0.017 |
| bizitobs_service/10S/medium | 600 | 84 | 0.994 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.971 | 0.832 | 0.014 | 0.015 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.252 | 0.800 | 0.078 | 0.272 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.644 | 1.171 | 0.313 | 0.750 |
| bizitobs_l2c/5T/long | 720 | 28 | 0.955 | 1.470 | 0.498 | 0.992 |
| bizitobs_l2c/H/short | 48 | 35 | 0.448 | 1.240 | 0.238 | 0.834 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.402 | 1.616 | 0.238 | 1.203 |
| bizitobs_l2c/H/long | 720 | 7 | 0.469 | 1.280 | 0.237 | 0.825 |
