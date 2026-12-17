# GIFT-Eval dev split — c10_T_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.762 (96) | 0.729 (54) | 0.788 (21) | 0.826 (21) |
| rel. WQL | 0.608 (96) | 0.574 (54) | 0.640 (21) | 0.668 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.651 | 5.145 | 0.106 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.292 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.960 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.471 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.322 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 0.978 | 1.228 | 0.038 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.759 | 1.050 | 0.052 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.894 | 1.140 | 0.070 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.955 | 1.206 | 0.073 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.787 | 0.884 | 0.063 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.056 | 1.479 | 0.087 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.161 | 1.333 | 0.087 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.356 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.318 | 1.264 | 0.061 | 0.076 |
| solar/10T/short | 48 | 685 | 0.679 | 0.909 | 0.694 | 1.129 |
| solar/10T/medium | 480 | 685 | 0.985 | 1.039 | 0.370 | 0.474 |
| solar/10T/long | 720 | 685 | 1.216 | 1.575 | 0.434 | 0.691 |
| solar/H/short | 48 | 685 | 1.047 | 0.931 | 0.359 | 0.400 |
| solar/H/medium | 480 | 274 | 1.173 | 1.247 | 0.427 | 0.534 |
| solar/H/long | 720 | 274 | 1.000 | 1.008 | 0.313 | 0.365 |
| solar/D/short | 30 | 274 | 0.987 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.936 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.824 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.080 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.383 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.126 | 0.543 | 0.026 | 0.016 |
| us_births/W/short | 8 | 5 | 0.947 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.097 | 5.270 | 0.377 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.556 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.466 | 1.662 | 0.353 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.536 | 2.025 | 0.554 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.890 | 1.116 | 0.417 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.893 | 1.128 | 0.450 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.851 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.982 | 1.362 | 0.376 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.736 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.793 | 1.237 | 0.576 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.788 | 1.113 | 0.385 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.605 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.975 | 1.217 | 0.086 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.111 | 1.271 | 0.101 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.809 | 1.759 | 0.056 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.806 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.759 | 1.174 | 0.053 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.605 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.493 | 0.608 | 0.221 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.503 | 0.651 | 0.128 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.590 | 1.277 | 0.094 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.841 | 1.290 | 0.196 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.903 | 1.189 | 0.199 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.881 | 1.242 | 0.110 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.609 | 0.685 | 0.111 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.344 | 1.435 | 0.295 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.474 | 1.730 | 0.354 | 0.548 |
| ett1/H/short | 48 | 35 | 1.200 | 1.422 | 0.262 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.447 | 1.582 | 0.351 | 0.501 |
| ett1/H/long | 720 | 21 | 1.451 | 1.553 | 0.365 | 0.513 |
| ett1/D/short | 30 | 21 | 1.604 | 1.760 | 0.299 | 0.423 |
| ett1/W/short | 8 | 14 | 1.357 | 1.375 | 0.296 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.734 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.110 | 1.213 | 0.132 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.151 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.765 | 0.789 | 0.066 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.134 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.113 | 2.153 | 0.210 | 0.282 |
| ett2/D/short | 30 | 21 | 2.687 | 2.846 | 0.164 | 0.227 |
| ett2/W/short | 8 | 14 | 1.430 | 1.350 | 0.168 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.421 | 1.374 | 0.052 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.650 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.838 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.614 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.155 | 1.281 | 0.093 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.171 | 1.249 | 0.117 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.286 | 1.518 | 0.083 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.530 | 0.809 | 0.318 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.032 | 1.225 | 0.617 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.290 | 1.507 | 0.453 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.304 | 1.472 | 0.479 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.494 | 0.825 | 0.453 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.094 | 1.244 | 0.702 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.010 | 1.166 | 0.713 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.296 | 1.406 | 0.553 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.759 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.909 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.186 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.746 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.837 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.954 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.163 | 1.276 | 0.073 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.825 | 1.572 | 0.515 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.362 | 1.854 | 0.709 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.494 | 1.676 | 0.291 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.553 | 1.529 | 0.271 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.468 | 1.280 | 0.234 | 0.825 |
