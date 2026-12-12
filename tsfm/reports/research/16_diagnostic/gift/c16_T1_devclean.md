# GIFT-Eval dev split — c16_T1_devclean

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.778 (96) | 0.758 (54) | 0.787 (21) | 0.824 (21) |
| rel. WQL | 0.621 (96) | 0.596 (54) | 0.646 (21) | 0.664 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.651 | 5.145 | 0.106 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.292 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.960 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.471 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.322 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.978 | 1.228 | 0.038 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.719 | 0.828 | 0.058 | 0.078 |
| electricity/15T/medium | 480 | 1850 | 1.020 | 1.305 | 0.103 | 0.137 |
| electricity/15T/long | 720 | 1850 | 0.925 | 1.067 | 0.085 | 0.107 |
| electricity/H/short | 48 | 1850 | 0.776 | 0.918 | 0.058 | 0.082 |
| electricity/H/medium | 480 | 1850 | 1.027 | 1.458 | 0.089 | 0.148 |
| electricity/H/long | 720 | 1850 | 1.085 | 1.284 | 0.085 | 0.116 |
| electricity/D/short | 30 | 1850 | 1.249 | 1.620 | 0.057 | 0.090 |
| electricity/W/short | 8 | 1110 | 1.318 | 1.264 | 0.061 | 0.076 |
| solar/10T/short | 48 | 685 | 1.513 | 0.842 | 1.676 | 1.141 |
| solar/10T/medium | 480 | 685 | 1.567 | 1.615 | 0.626 | 0.756 |
| solar/10T/long | 720 | 685 | 1.133 | 1.102 | 0.396 | 0.460 |
| solar/H/short | 48 | 685 | 1.293 | 1.146 | 0.505 | 0.552 |
| solar/H/medium | 480 | 274 | 1.096 | 1.095 | 0.337 | 0.399 |
| solar/H/long | 720 | 137 | 1.058 | 1.079 | 0.340 | 0.407 |
| solar/D/short | 30 | 137 | 0.976 | 1.134 | 0.217 | 0.332 |
| solar/W/short | 8 | 137 | 0.794 | 0.821 | 0.097 | 0.118 |
| hospital/M/short | 12 | 767 | 0.824 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.080 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.389 | 2.013 | 0.019 | 0.124 |
| us_births/M/short | 12 | 2 | 1.057 | 0.627 | 0.025 | 0.019 |
| us_births/W/short | 8 | 5 | 0.947 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 1.067 | 1.034 | 0.262 | 0.310 |
| saugeen/M/short | 12 | 5 | 0.556 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.488 | 1.407 | 0.484 | 0.548 |
| temperature_rain/D/short | 30 | 96216 | 1.536 | 2.025 | 0.554 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.735 | 1.113 | 0.434 | 0.851 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.869 | 1.194 | 0.447 | 0.752 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.147 | 0.461 | 0.839 |
| kdd_cup_2018/D/short | 30 | 540 | 1.021 | 1.916 | 0.407 | 1.062 |
| restaurant/D/short | 30 | 800 | 0.736 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.811 | 1.130 | 0.560 | 0.909 |
| hierarchical_sales/W/short | 8 | 354 | 0.788 | 1.113 | 0.385 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.787 | 1.627 | 0.069 | 0.175 |
| loop_seattle/5T/medium | 480 | 1615 | 1.056 | 1.245 | 0.095 | 0.138 |
| loop_seattle/5T/long | 720 | 1615 | 0.985 | 1.131 | 0.088 | 0.127 |
| loop_seattle/H/short | 48 | 1615 | 0.789 | 1.427 | 0.055 | 0.122 |
| loop_seattle/H/medium | 480 | 646 | 0.788 | 1.476 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.765 | 1.284 | 0.053 | 0.107 |
| loop_seattle/D/short | 30 | 646 | 0.634 | 1.111 | 0.030 | 0.067 |
| sz_taxi/15T/short | 48 | 780 | 0.485 | 0.661 | 0.189 | 0.326 |
| sz_taxi/15T/medium | 480 | 156 | 0.481 | 0.635 | 0.202 | 0.328 |
| sz_taxi/15T/long | 720 | 156 | 0.493 | 0.608 | 0.221 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.473 | 0.593 | 0.128 | 0.200 |
| m_dense/H/short | 48 | 150 | 0.715 | 1.396 | 0.121 | 0.279 |
| m_dense/H/medium | 480 | 120 | 0.877 | 1.208 | 0.199 | 0.317 |
| m_dense/H/long | 720 | 90 | 0.945 | 1.483 | 0.204 | 0.417 |
| m_dense/D/short | 30 | 90 | 0.941 | 1.721 | 0.118 | 0.277 |
| ett1/15T/short | 48 | 35 | 0.508 | 0.672 | 0.202 | 0.314 |
| ett1/15T/medium | 480 | 35 | 0.950 | 1.036 | 0.285 | 0.404 |
| ett1/15T/long | 720 | 35 | 1.005 | 1.052 | 0.284 | 0.374 |
| ett1/H/short | 48 | 35 | 0.991 | 0.804 | 0.346 | 0.358 |
| ett1/H/medium | 480 | 28 | 1.124 | 1.125 | 0.289 | 0.363 |
| ett1/H/long | 720 | 21 | 1.106 | 1.222 | 0.287 | 0.396 |
| ett1/D/short | 30 | 21 | 1.202 | 1.345 | 0.232 | 0.351 |
| ett1/W/short | 8 | 14 | 1.357 | 1.375 | 0.296 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.630 | 0.950 | 0.092 | 0.167 |
| ett2/15T/medium | 480 | 35 | 1.370 | 1.393 | 0.182 | 0.230 |
| ett2/15T/long | 720 | 35 | 1.628 | 1.914 | 0.204 | 0.311 |
| ett2/H/short | 48 | 35 | 1.029 | 0.953 | 0.131 | 0.148 |
| ett2/H/medium | 480 | 28 | 2.029 | 2.281 | 0.217 | 0.309 |
| ett2/H/long | 720 | 21 | 1.872 | 2.146 | 0.198 | 0.278 |
| ett2/D/short | 30 | 21 | 2.655 | 3.135 | 0.177 | 0.272 |
| ett2/W/short | 8 | 14 | 1.430 | 1.350 | 0.168 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.357 | 1.052 | 0.063 | 0.149 |
| jena_weather/10T/medium | 480 | 105 | 0.696 | 0.923 | 0.083 | 0.116 |
| jena_weather/10T/long | 720 | 105 | 0.816 | 0.944 | 0.093 | 0.130 |
| jena_weather/H/short | 48 | 105 | 0.715 | 0.837 | 0.068 | 0.094 |
| jena_weather/H/medium | 480 | 42 | 1.101 | 1.209 | 0.118 | 0.136 |
| jena_weather/H/long | 720 | 42 | 1.170 | 1.334 | 0.115 | 0.177 |
| jena_weather/D/short | 30 | 42 | 1.280 | 1.474 | 0.078 | 0.119 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.767 | 1.262 | 0.263 | 1.513 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.047 | 1.236 | 0.447 | 0.813 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.290 | 1.507 | 0.453 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.181 | 1.310 | 0.463 | 0.679 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.691 | 0.907 | 0.416 | 1.254 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 0.926 | 1.041 | 0.624 | 0.833 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.010 | 1.166 | 0.713 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.533 | 1.667 | 0.535 | 0.702 |
| bizitobs_application/10S/short | 60 | 10 | 0.660 | 0.782 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.909 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 0.962 | 0.749 | 0.012 | 0.013 |
| bizitobs_service/10S/short | 60 | 210 | 0.648 | 0.858 | 0.011 | 0.017 |
| bizitobs_service/10S/medium | 600 | 84 | 0.837 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.889 | 0.832 | 0.013 | 0.015 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.253 | 0.800 | 0.078 | 0.272 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.648 | 1.171 | 0.317 | 0.750 |
| bizitobs_l2c/5T/long | 720 | 28 | 0.942 | 1.470 | 0.500 | 0.992 |
| bizitobs_l2c/H/short | 48 | 35 | 0.469 | 1.240 | 0.243 | 0.834 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.460 | 1.616 | 0.258 | 1.203 |
| bizitobs_l2c/H/long | 720 | 7 | 0.468 | 1.280 | 0.234 | 0.825 |
