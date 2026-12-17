# GIFT-Eval dev split — e4_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.802 (96) | 0.754 (54) | 0.845 (21) | 0.890 (21) |
| rel. WQL | 0.632 (96) | 0.592 (54) | 0.672 (21) | 0.703 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.212 | 5.145 | 0.114 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.310 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.988 | 1.238 | 0.092 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.504 | 2.898 | 0.048 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.299 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.252 | 1.228 | 0.043 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.800 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.938 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.017 | 1.206 | 0.077 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.835 | 0.884 | 0.069 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.107 | 1.479 | 0.090 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.196 | 1.333 | 0.092 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.401 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.265 | 1.264 | 0.053 | 0.076 |
| solar/10T/short | 48 | 685 | 0.621 | 0.909 | 0.624 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.171 | 1.039 | 0.428 | 0.474 |
| solar/10T/long | 720 | 685 | 1.426 | 1.575 | 0.492 | 0.691 |
| solar/H/short | 48 | 685 | 1.096 | 0.931 | 0.386 | 0.400 |
| solar/H/medium | 480 | 274 | 1.236 | 1.247 | 0.447 | 0.534 |
| solar/H/long | 720 | 274 | 1.067 | 1.008 | 0.329 | 0.365 |
| solar/D/short | 30 | 274 | 0.981 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.994 | 0.995 | 0.114 | 0.147 |
| hospital/M/short | 12 | 767 | 0.815 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.403 | 50.555 | 0.039 | 0.133 |
| us_births/D/short | 30 | 5 | 0.397 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.991 | 0.543 | 0.023 | 0.016 |
| us_births/W/short | 8 | 5 | 0.921 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.736 | 5.270 | 0.367 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.625 | 0.771 | 0.279 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.336 | 1.662 | 0.324 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.537 | 2.025 | 0.547 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.900 | 1.116 | 0.423 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.901 | 1.128 | 0.457 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.860 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.984 | 1.362 | 0.380 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.748 | 1.000 | 0.285 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.797 | 1.237 | 0.579 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.772 | 1.113 | 0.379 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.635 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.011 | 1.217 | 0.090 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.201 | 1.271 | 0.109 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.902 | 1.759 | 0.063 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.854 | 1.454 | 0.059 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.822 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.607 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.507 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.490 | 0.647 | 0.200 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.491 | 0.608 | 0.221 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.510 | 0.651 | 0.129 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.701 | 1.277 | 0.115 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.971 | 1.290 | 0.229 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.022 | 1.189 | 0.229 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.964 | 1.242 | 0.119 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.670 | 0.685 | 0.121 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.326 | 1.435 | 0.292 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.496 | 1.730 | 0.359 | 0.548 |
| ett1/H/short | 48 | 35 | 1.143 | 1.422 | 0.242 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.543 | 1.582 | 0.370 | 0.501 |
| ett1/H/long | 720 | 21 | 1.533 | 1.553 | 0.385 | 0.513 |
| ett1/D/short | 30 | 21 | 1.598 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.257 | 1.375 | 0.274 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.895 | 0.953 | 0.074 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.117 | 1.213 | 0.132 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.119 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.774 | 0.789 | 0.068 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.136 | 2.249 | 0.217 | 0.283 |
| ett2/H/long | 720 | 21 | 2.148 | 2.153 | 0.216 | 0.282 |
| ett2/D/short | 30 | 21 | 2.654 | 2.846 | 0.168 | 0.227 |
| ett2/W/short | 8 | 14 | 1.534 | 1.350 | 0.160 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.438 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.730 | 0.800 | 0.052 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.886 | 0.998 | 0.064 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.640 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.147 | 1.281 | 0.087 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.242 | 1.249 | 0.115 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.311 | 1.518 | 0.084 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.557 | 0.809 | 0.332 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.052 | 1.225 | 0.668 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.317 | 1.507 | 0.485 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.355 | 1.472 | 0.490 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.532 | 0.825 | 0.581 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.156 | 1.244 | 0.701 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.053 | 1.166 | 0.757 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.365 | 1.406 | 0.546 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.050 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.284 | 0.843 | 0.014 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.928 | 1.003 | 0.019 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.846 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.017 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.320 | 0.969 | 0.019 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.151 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.892 | 1.572 | 0.563 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.300 | 1.854 | 0.713 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.536 | 1.676 | 0.302 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.562 | 1.529 | 0.285 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.450 | 1.280 | 0.221 | 0.825 |
