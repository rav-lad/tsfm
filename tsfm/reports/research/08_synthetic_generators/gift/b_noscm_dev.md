# GIFT-Eval dev split — b_noscm_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.801 (96) | 0.761 (54) | 0.836 (21) | 0.878 (21) |
| rel. WQL | 0.634 (96) | 0.596 (54) | 0.675 (21) | 0.698 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.595 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.332 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.984 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.658 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.357 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.314 | 1.228 | 0.041 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.803 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.941 | 1.140 | 0.072 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.059 | 1.206 | 0.085 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.806 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.129 | 1.479 | 0.093 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.221 | 1.333 | 0.094 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.401 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.242 | 1.264 | 0.056 | 0.076 |
| solar/10T/short | 48 | 685 | 0.640 | 0.909 | 0.665 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.099 | 1.039 | 0.411 | 0.474 |
| solar/10T/long | 720 | 685 | 1.324 | 1.575 | 0.473 | 0.691 |
| solar/H/short | 48 | 685 | 1.196 | 0.931 | 0.433 | 0.400 |
| solar/H/medium | 480 | 274 | 1.240 | 1.247 | 0.459 | 0.534 |
| solar/H/long | 720 | 274 | 1.038 | 1.008 | 0.326 | 0.365 |
| solar/D/short | 30 | 274 | 0.994 | 1.030 | 0.229 | 0.299 |
| solar/W/short | 8 | 137 | 0.893 | 0.995 | 0.106 | 0.147 |
| hospital/M/short | 12 | 767 | 0.816 | 0.933 | 0.059 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 39.216 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.378 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.011 | 0.543 | 0.023 | 0.016 |
| us_births/W/short | 8 | 5 | 1.003 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.738 | 5.270 | 0.363 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.627 | 0.771 | 0.299 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.530 | 1.662 | 0.383 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.594 | 2.025 | 0.574 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.902 | 1.116 | 0.426 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.899 | 1.128 | 0.458 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.993 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.753 | 1.000 | 0.287 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.802 | 1.237 | 0.579 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.778 | 1.113 | 0.388 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.596 | 0.954 | 0.051 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.990 | 1.217 | 0.087 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.177 | 1.271 | 0.107 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.894 | 1.759 | 0.064 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.841 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.812 | 1.174 | 0.058 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.615 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.511 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.507 | 0.647 | 0.207 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.529 | 0.608 | 0.238 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.526 | 0.651 | 0.136 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.766 | 1.277 | 0.128 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.952 | 1.290 | 0.220 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.961 | 1.189 | 0.212 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.892 | 1.242 | 0.115 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.635 | 0.685 | 0.108 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.350 | 1.435 | 0.300 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.540 | 1.730 | 0.377 | 0.548 |
| ett1/H/short | 48 | 35 | 1.225 | 1.422 | 0.264 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.509 | 1.582 | 0.374 | 0.501 |
| ett1/H/long | 720 | 21 | 1.467 | 1.553 | 0.380 | 0.513 |
| ett1/D/short | 30 | 21 | 1.557 | 1.760 | 0.308 | 0.423 |
| ett1/W/short | 8 | 14 | 1.340 | 1.375 | 0.283 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.849 | 0.953 | 0.070 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.136 | 1.213 | 0.135 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.130 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.774 | 0.789 | 0.069 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.131 | 2.249 | 0.217 | 0.283 |
| ett2/H/long | 720 | 21 | 2.213 | 2.153 | 0.220 | 0.282 |
| ett2/D/short | 30 | 21 | 2.609 | 2.846 | 0.167 | 0.227 |
| ett2/W/short | 8 | 14 | 1.506 | 1.350 | 0.166 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.451 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.700 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.886 | 0.998 | 0.065 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.631 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.176 | 1.281 | 0.096 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.253 | 1.249 | 0.121 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.315 | 1.518 | 0.081 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.563 | 0.809 | 0.361 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.046 | 1.225 | 0.663 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.325 | 1.507 | 0.489 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.391 | 1.472 | 0.510 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.538 | 0.825 | 0.536 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.147 | 1.244 | 0.709 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.059 | 1.166 | 0.738 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.389 | 1.406 | 0.584 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.155 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.182 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.490 | 1.003 | 0.015 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.928 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.955 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.139 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.152 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.922 | 1.572 | 0.590 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.453 | 1.854 | 0.775 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.526 | 1.676 | 0.305 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.554 | 1.529 | 0.274 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.463 | 1.280 | 0.234 | 0.825 |
