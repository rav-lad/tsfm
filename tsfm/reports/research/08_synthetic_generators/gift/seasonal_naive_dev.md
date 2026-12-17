# GIFT-Eval dev split — seasonal_naive_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 1.000 (96) | 1.000 (54) | 1.000 (21) | 1.000 (21) |
| rel. WQL | 1.000 (96) | 1.000 (54) | 1.000 (21) | 1.000 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 5.145 | 5.145 | 0.162 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.593 | 1.593 | 0.121 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.238 | 1.238 | 0.140 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.898 | 2.898 | 0.066 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.221 | 3.221 | 0.026 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.228 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 1.050 | 1.050 | 0.085 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 1.140 | 1.140 | 0.102 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.206 | 1.206 | 0.104 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.884 | 0.884 | 0.088 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.479 | 1.479 | 0.145 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.333 | 1.333 | 0.115 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.673 | 1.673 | 0.087 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.264 | 1.264 | 0.076 | 0.076 |
| solar/10T/short | 48 | 685 | 0.909 | 0.909 | 1.129 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.039 | 1.039 | 0.474 | 0.474 |
| solar/10T/long | 720 | 685 | 1.575 | 1.575 | 0.691 | 0.691 |
| solar/H/short | 48 | 685 | 0.931 | 0.931 | 0.400 | 0.400 |
| solar/H/medium | 480 | 274 | 1.247 | 1.247 | 0.534 | 0.534 |
| solar/H/long | 720 | 274 | 1.008 | 1.008 | 0.365 | 0.365 |
| solar/D/short | 30 | 274 | 1.030 | 1.030 | 0.299 | 0.299 |
| solar/W/short | 8 | 137 | 0.995 | 0.995 | 0.147 | 0.147 |
| hospital/M/short | 12 | 767 | 0.933 | 0.933 | 0.073 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 50.555 | 50.555 | 0.133 | 0.133 |
| us_births/D/short | 30 | 5 | 1.856 | 1.856 | 0.122 | 0.122 |
| us_births/M/short | 12 | 2 | 0.543 | 0.543 | 0.016 | 0.016 |
| us_births/W/short | 8 | 5 | 1.510 | 1.510 | 0.023 | 0.023 |
| saugeen/D/short | 30 | 5 | 5.270 | 5.270 | 0.591 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.771 | 0.771 | 0.448 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.662 | 1.662 | 0.498 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 2.025 | 2.025 | 0.909 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 1.116 | 1.116 | 0.709 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 1.128 | 1.128 | 0.720 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 1.038 | 1.038 | 0.740 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.362 | 1.362 | 0.693 | 0.693 |
| restaurant/D/short | 30 | 800 | 1.000 | 1.000 | 0.486 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 1.237 | 1.237 | 1.082 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 1.113 | 1.113 | 0.627 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.954 | 0.954 | 0.102 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.217 | 1.217 | 0.133 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.271 | 1.271 | 0.145 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 1.759 | 1.759 | 0.153 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 1.454 | 1.454 | 0.127 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 1.174 | 1.174 | 0.100 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 1.143 | 1.143 | 0.070 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.682 | 0.682 | 0.323 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.647 | 0.647 | 0.325 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.608 | 0.608 | 0.327 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.651 | 0.651 | 0.208 | 0.208 |
| m_dense/H/short | 48 | 150 | 1.277 | 1.277 | 0.263 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.290 | 1.290 | 0.347 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.189 | 1.189 | 0.344 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.242 | 1.242 | 0.205 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.685 | 0.685 | 0.155 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.435 | 1.435 | 0.385 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.730 | 1.730 | 0.548 | 0.548 |
| ett1/H/short | 48 | 35 | 1.422 | 1.422 | 0.398 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.582 | 1.582 | 0.501 | 0.501 |
| ett1/H/long | 720 | 21 | 1.553 | 1.553 | 0.513 | 0.513 |
| ett1/D/short | 30 | 21 | 1.760 | 1.760 | 0.423 | 0.423 |
| ett1/W/short | 8 | 14 | 1.375 | 1.375 | 0.386 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.953 | 0.953 | 0.095 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.213 | 1.213 | 0.183 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.379 | 1.379 | 0.209 | 0.209 |
| ett2/H/short | 48 | 35 | 0.789 | 0.789 | 0.084 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.249 | 2.249 | 0.283 | 0.283 |
| ett2/H/long | 720 | 21 | 2.153 | 2.153 | 0.282 | 0.282 |
| ett2/D/short | 30 | 21 | 2.846 | 2.846 | 0.227 | 0.227 |
| ett2/W/short | 8 | 14 | 1.350 | 1.350 | 0.201 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 1.374 | 1.374 | 0.126 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.800 | 0.800 | 0.073 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.998 | 0.998 | 0.096 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.883 | 0.883 | 0.063 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.281 | 1.281 | 0.117 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.249 | 1.249 | 0.146 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.518 | 1.518 | 0.128 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.809 | 0.809 | 0.837 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.225 | 1.225 | 0.911 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.507 | 1.507 | 0.751 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.472 | 1.472 | 0.909 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.825 | 0.825 | 1.466 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.244 | 1.244 | 1.020 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.166 | 1.166 | 0.869 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.406 | 1.406 | 0.824 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.874 | 0.874 | 0.015 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.843 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.003 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.869 | 0.869 | 0.016 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.880 | 0.880 | 0.016 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.969 | 0.969 | 0.018 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 1.276 | 1.276 | 0.729 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 1.572 | 1.572 | 1.205 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.854 | 1.854 | 1.187 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 1.676 | 1.676 | 1.204 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 1.529 | 1.529 | 1.000 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 1.280 | 1.280 | 0.825 | 0.825 |
