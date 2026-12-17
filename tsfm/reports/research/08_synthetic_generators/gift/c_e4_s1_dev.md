# GIFT-Eval dev split — c_e4_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.799 (96) | 0.751 (54) | 0.847 (21) | 0.884 (21) |
| rel. WQL | 0.635 (96) | 0.592 (54) | 0.681 (21) | 0.707 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.368 | 5.145 | 0.100 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.306 | 1.593 | 0.084 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.977 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.581 | 2.898 | 0.046 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.279 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.171 | 1.228 | 0.036 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.789 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.946 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.051 | 1.206 | 0.079 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.808 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.111 | 1.479 | 0.101 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.181 | 1.333 | 0.091 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.410 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.315 | 1.264 | 0.063 | 0.076 |
| solar/10T/short | 48 | 685 | 0.754 | 0.909 | 0.757 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.219 | 1.039 | 0.423 | 0.474 |
| solar/10T/long | 720 | 685 | 1.378 | 1.575 | 0.463 | 0.691 |
| solar/H/short | 48 | 685 | 1.182 | 0.931 | 0.409 | 0.400 |
| solar/H/medium | 480 | 274 | 1.219 | 1.247 | 0.436 | 0.534 |
| solar/H/long | 720 | 274 | 1.025 | 1.008 | 0.314 | 0.365 |
| solar/D/short | 30 | 274 | 0.992 | 1.030 | 0.225 | 0.299 |
| solar/W/short | 8 | 137 | 0.954 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.810 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.899 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.387 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.029 | 0.543 | 0.023 | 0.016 |
| us_births/W/short | 8 | 5 | 1.224 | 1.510 | 0.015 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.252 | 5.270 | 0.410 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.624 | 0.771 | 0.289 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.303 | 1.662 | 0.314 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.529 | 2.025 | 0.552 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.930 | 1.116 | 0.435 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.911 | 1.128 | 0.458 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.864 | 1.038 | 0.467 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.990 | 1.362 | 0.380 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.740 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.794 | 1.237 | 0.570 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.777 | 1.113 | 0.386 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.621 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.956 | 1.217 | 0.086 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.222 | 1.271 | 0.111 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.873 | 1.759 | 0.061 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.839 | 1.454 | 0.059 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.780 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.603 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.505 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.196 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.498 | 0.608 | 0.230 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.506 | 0.651 | 0.128 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.655 | 1.277 | 0.107 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.934 | 1.290 | 0.219 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.936 | 1.189 | 0.213 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.853 | 1.242 | 0.108 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.698 | 0.685 | 0.129 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.350 | 1.435 | 0.299 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.493 | 1.730 | 0.354 | 0.548 |
| ett1/H/short | 48 | 35 | 1.143 | 1.422 | 0.254 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.496 | 1.582 | 0.361 | 0.501 |
| ett1/H/long | 720 | 21 | 1.484 | 1.553 | 0.379 | 0.513 |
| ett1/D/short | 30 | 21 | 1.600 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.311 | 1.375 | 0.272 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.810 | 0.953 | 0.064 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.104 | 1.213 | 0.132 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.105 | 1.379 | 0.128 | 0.209 |
| ett2/H/short | 48 | 35 | 0.755 | 0.789 | 0.066 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.127 | 2.249 | 0.208 | 0.283 |
| ett2/H/long | 720 | 21 | 2.138 | 2.153 | 0.214 | 0.282 |
| ett2/D/short | 30 | 21 | 2.756 | 2.846 | 0.174 | 0.227 |
| ett2/W/short | 8 | 14 | 1.296 | 1.350 | 0.142 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.447 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.767 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.915 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.618 | 0.883 | 0.042 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.148 | 1.281 | 0.090 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.232 | 1.249 | 0.114 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.361 | 1.518 | 0.090 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.545 | 0.809 | 0.319 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.068 | 1.225 | 0.646 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.323 | 1.507 | 0.484 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.363 | 1.472 | 0.512 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.507 | 0.825 | 0.504 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.131 | 1.244 | 0.747 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.052 | 1.166 | 0.760 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.354 | 1.406 | 0.568 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.954 | 0.874 | 0.013 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.287 | 0.843 | 0.015 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.746 | 1.003 | 0.021 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.812 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.008 | 0.880 | 0.015 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.253 | 0.969 | 0.020 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.158 | 1.276 | 0.068 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.960 | 1.572 | 0.605 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.566 | 1.854 | 0.851 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.530 | 1.676 | 0.302 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.591 | 1.529 | 0.299 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.458 | 1.280 | 0.235 | 0.825 |
