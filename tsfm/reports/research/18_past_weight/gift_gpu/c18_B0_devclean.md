# GIFT-Eval dev split — c18_B0_devclean

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.770 (96) | 0.753 (54) | 0.777 (21) | 0.809 (21) |
| rel. WQL | 0.611 (96) | 0.588 (54) | 0.634 (21) | 0.650 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.556 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.294 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.954 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.499 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.325 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.025 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.699 | 0.828 | 0.055 | 0.078 |
| electricity/15T/medium | 480 | 1850 | 1.000 | 1.305 | 0.096 | 0.137 |
| electricity/15T/long | 720 | 1850 | 0.912 | 1.067 | 0.082 | 0.107 |
| electricity/H/short | 48 | 1850 | 0.770 | 0.918 | 0.057 | 0.082 |
| electricity/H/medium | 480 | 1850 | 1.020 | 1.458 | 0.089 | 0.148 |
| electricity/H/long | 720 | 1850 | 1.088 | 1.284 | 0.085 | 0.116 |
| electricity/D/short | 30 | 1850 | 1.263 | 1.620 | 0.056 | 0.090 |
| electricity/W/short | 8 | 1110 | 1.289 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 1.561 | 0.842 | 1.732 | 1.141 |
| solar/10T/medium | 480 | 685 | 1.426 | 1.615 | 0.585 | 0.756 |
| solar/10T/long | 720 | 685 | 1.089 | 1.102 | 0.391 | 0.460 |
| solar/H/short | 48 | 685 | 1.379 | 1.146 | 0.559 | 0.552 |
| solar/H/medium | 480 | 274 | 1.079 | 1.095 | 0.334 | 0.399 |
| solar/H/long | 720 | 137 | 1.094 | 1.079 | 0.348 | 0.407 |
| solar/D/short | 30 | 137 | 1.007 | 1.134 | 0.222 | 0.332 |
| solar/W/short | 8 | 137 | 0.809 | 0.821 | 0.095 | 0.118 |
| hospital/M/short | 12 | 767 | 0.816 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.632 | 50.555 | 0.040 | 0.133 |
| us_births/D/short | 30 | 5 | 0.362 | 2.013 | 0.018 | 0.124 |
| us_births/M/short | 12 | 2 | 0.814 | 0.627 | 0.020 | 0.019 |
| us_births/W/short | 8 | 5 | 1.002 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 0.905 | 1.034 | 0.235 | 0.310 |
| saugeen/M/short | 12 | 5 | 0.568 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.637 | 1.407 | 0.521 | 0.548 |
| temperature_rain/D/short | 30 | 96216 | 1.525 | 2.025 | 0.548 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.734 | 1.113 | 0.431 | 0.851 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.867 | 1.194 | 0.445 | 0.752 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.147 | 0.463 | 0.839 |
| kdd_cup_2018/D/short | 30 | 540 | 1.028 | 1.916 | 0.406 | 1.062 |
| restaurant/D/short | 30 | 800 | 0.734 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.808 | 1.130 | 0.557 | 0.909 |
| hierarchical_sales/W/short | 8 | 354 | 0.772 | 1.113 | 0.378 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.642 | 1.627 | 0.055 | 0.175 |
| loop_seattle/5T/medium | 480 | 1615 | 0.938 | 1.245 | 0.084 | 0.138 |
| loop_seattle/5T/long | 720 | 1615 | 0.870 | 1.131 | 0.078 | 0.127 |
| loop_seattle/H/short | 48 | 1615 | 0.787 | 1.427 | 0.055 | 0.122 |
| loop_seattle/H/medium | 480 | 646 | 0.763 | 1.476 | 0.054 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.755 | 1.284 | 0.053 | 0.107 |
| loop_seattle/D/short | 30 | 646 | 0.622 | 1.111 | 0.030 | 0.067 |
| sz_taxi/15T/short | 48 | 780 | 0.484 | 0.661 | 0.188 | 0.326 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.635 | 0.202 | 0.328 |
| sz_taxi/15T/long | 720 | 156 | 0.498 | 0.608 | 0.225 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.473 | 0.593 | 0.128 | 0.200 |
| m_dense/H/short | 48 | 150 | 0.732 | 1.396 | 0.123 | 0.279 |
| m_dense/H/medium | 480 | 120 | 0.896 | 1.208 | 0.199 | 0.317 |
| m_dense/H/long | 720 | 90 | 0.960 | 1.483 | 0.204 | 0.417 |
| m_dense/D/short | 30 | 90 | 0.924 | 1.721 | 0.114 | 0.277 |
| ett1/15T/short | 48 | 35 | 0.555 | 0.672 | 0.215 | 0.314 |
| ett1/15T/medium | 480 | 35 | 1.006 | 1.036 | 0.308 | 0.404 |
| ett1/15T/long | 720 | 35 | 1.031 | 1.052 | 0.290 | 0.374 |
| ett1/H/short | 48 | 35 | 1.000 | 0.804 | 0.352 | 0.358 |
| ett1/H/medium | 480 | 28 | 1.117 | 1.125 | 0.286 | 0.363 |
| ett1/H/long | 720 | 21 | 1.115 | 1.222 | 0.289 | 0.396 |
| ett1/D/short | 30 | 21 | 1.176 | 1.345 | 0.231 | 0.351 |
| ett1/W/short | 8 | 14 | 1.286 | 1.375 | 0.274 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.652 | 0.950 | 0.092 | 0.167 |
| ett2/15T/medium | 480 | 35 | 1.380 | 1.393 | 0.183 | 0.230 |
| ett2/15T/long | 720 | 35 | 1.640 | 1.914 | 0.203 | 0.311 |
| ett2/H/short | 48 | 35 | 0.991 | 0.953 | 0.127 | 0.148 |
| ett2/H/medium | 480 | 28 | 2.017 | 2.281 | 0.214 | 0.309 |
| ett2/H/long | 720 | 21 | 1.853 | 2.146 | 0.195 | 0.278 |
| ett2/D/short | 30 | 21 | 2.779 | 3.135 | 0.183 | 0.272 |
| ett2/W/short | 8 | 14 | 1.327 | 1.350 | 0.157 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.354 | 1.052 | 0.054 | 0.149 |
| jena_weather/10T/medium | 480 | 105 | 0.711 | 0.923 | 0.085 | 0.116 |
| jena_weather/10T/long | 720 | 105 | 0.801 | 0.944 | 0.095 | 0.130 |
| jena_weather/H/short | 48 | 105 | 0.678 | 0.837 | 0.062 | 0.094 |
| jena_weather/H/medium | 480 | 42 | 1.087 | 1.209 | 0.122 | 0.136 |
| jena_weather/H/long | 720 | 42 | 1.158 | 1.334 | 0.119 | 0.177 |
| jena_weather/D/short | 30 | 42 | 1.223 | 1.474 | 0.075 | 0.119 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.765 | 1.262 | 0.288 | 1.513 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.055 | 1.236 | 0.454 | 0.813 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.280 | 1.507 | 0.466 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.170 | 1.310 | 0.470 | 0.679 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.687 | 0.907 | 0.416 | 1.254 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 0.918 | 1.041 | 0.601 | 0.833 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.986 | 1.166 | 0.665 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.520 | 1.667 | 0.537 | 0.702 |
| bizitobs_application/10S/short | 60 | 10 | 0.833 | 0.782 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.985 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 0.838 | 0.749 | 0.010 | 0.013 |
| bizitobs_service/10S/short | 60 | 210 | 0.685 | 0.858 | 0.011 | 0.017 |
| bizitobs_service/10S/medium | 600 | 84 | 0.856 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.815 | 0.832 | 0.012 | 0.015 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.248 | 0.800 | 0.076 | 0.272 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.642 | 1.171 | 0.312 | 0.750 |
| bizitobs_l2c/5T/long | 720 | 28 | 0.944 | 1.470 | 0.493 | 0.992 |
| bizitobs_l2c/H/short | 48 | 35 | 0.443 | 1.240 | 0.234 | 0.834 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.402 | 1.616 | 0.238 | 1.203 |
| bizitobs_l2c/H/long | 720 | 7 | 0.467 | 1.280 | 0.233 | 0.825 |
