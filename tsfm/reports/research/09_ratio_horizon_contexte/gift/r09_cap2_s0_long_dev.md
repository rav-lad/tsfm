# GIFT-Eval dev split — r09_cap2_s0_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.777 (96) | 0.740 (54) | 0.807 (21) | 0.845 (21) |
| rel. WQL | 0.620 (96) | 0.587 (54) | 0.649 (21) | 0.680 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.406 | 5.145 | 0.100 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.281 | 1.593 | 0.082 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.952 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.472 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.261 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.083 | 1.228 | 0.049 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.738 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.894 | 1.140 | 0.068 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.985 | 1.206 | 0.076 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.774 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.058 | 1.479 | 0.091 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.171 | 1.333 | 0.091 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.404 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.248 | 1.264 | 0.053 | 0.076 |
| solar/10T/short | 48 | 685 | 0.822 | 0.909 | 0.873 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.139 | 1.039 | 0.399 | 0.474 |
| solar/10T/long | 720 | 685 | 1.389 | 1.575 | 0.463 | 0.691 |
| solar/H/short | 48 | 685 | 1.124 | 0.931 | 0.393 | 0.400 |
| solar/H/medium | 480 | 274 | 1.223 | 1.247 | 0.445 | 0.534 |
| solar/H/long | 720 | 274 | 1.008 | 1.008 | 0.312 | 0.365 |
| solar/D/short | 30 | 274 | 0.997 | 1.030 | 0.227 | 0.299 |
| solar/W/short | 8 | 137 | 0.926 | 0.995 | 0.106 | 0.147 |
| hospital/M/short | 12 | 767 | 0.813 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.362 | 50.555 | 0.054 | 0.133 |
| us_births/D/short | 30 | 5 | 0.396 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.954 | 0.543 | 0.021 | 0.016 |
| us_births/W/short | 8 | 5 | 0.873 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.888 | 5.270 | 0.378 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.574 | 0.771 | 0.257 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.334 | 1.662 | 0.335 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.530 | 2.025 | 0.551 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.899 | 1.116 | 0.421 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.898 | 1.128 | 0.454 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.865 | 1.038 | 0.469 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.996 | 1.362 | 0.375 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.792 | 1.237 | 0.571 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.765 | 1.113 | 0.373 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.601 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.950 | 1.217 | 0.085 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.154 | 1.271 | 0.105 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.856 | 1.759 | 0.060 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.799 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.773 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.608 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.504 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.485 | 0.647 | 0.197 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.490 | 0.608 | 0.228 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.506 | 0.651 | 0.128 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.642 | 1.277 | 0.104 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.903 | 1.290 | 0.217 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.883 | 1.189 | 0.202 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.894 | 1.242 | 0.112 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.645 | 0.685 | 0.115 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.334 | 1.435 | 0.295 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.512 | 1.730 | 0.363 | 0.548 |
| ett1/H/short | 48 | 35 | 1.166 | 1.422 | 0.251 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.510 | 1.582 | 0.364 | 0.501 |
| ett1/H/long | 720 | 21 | 1.495 | 1.553 | 0.377 | 0.513 |
| ett1/D/short | 30 | 21 | 1.638 | 1.760 | 0.304 | 0.423 |
| ett1/W/short | 8 | 14 | 1.353 | 1.375 | 0.286 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.816 | 0.953 | 0.065 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.126 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.133 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.722 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.111 | 2.249 | 0.213 | 0.283 |
| ett2/H/long | 720 | 21 | 2.167 | 2.153 | 0.217 | 0.282 |
| ett2/D/short | 30 | 21 | 2.635 | 2.846 | 0.160 | 0.227 |
| ett2/W/short | 8 | 14 | 1.329 | 1.350 | 0.151 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.442 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.656 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.884 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.619 | 0.883 | 0.041 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.078 | 1.281 | 0.083 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.186 | 1.249 | 0.108 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.258 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.529 | 0.809 | 0.326 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.040 | 1.225 | 0.653 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.293 | 1.507 | 0.492 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.290 | 1.472 | 0.477 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.492 | 0.825 | 0.526 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.101 | 1.244 | 0.691 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.002 | 1.166 | 0.766 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.311 | 1.406 | 0.582 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.305 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.021 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.332 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.023 | 0.869 | 0.014 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.880 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.022 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.158 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.903 | 1.572 | 0.570 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.370 | 1.854 | 0.760 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.475 | 1.676 | 0.279 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.561 | 1.529 | 0.277 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.443 | 1.280 | 0.225 | 0.825 |
