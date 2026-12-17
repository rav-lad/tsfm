# GIFT-Eval dev split — r09_cap2_s1_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.764 (96) | 0.724 (54) | 0.806 (21) | 0.833 (21) |
| rel. WQL | 0.610 (96) | 0.571 (54) | 0.654 (21) | 0.675 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.279 | 5.145 | 0.097 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.288 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.958 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.397 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.285 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.037 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.779 | 1.050 | 0.054 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.936 | 1.140 | 0.074 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.018 | 1.206 | 0.078 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.788 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.061 | 1.479 | 0.090 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.170 | 1.333 | 0.090 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.392 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.252 | 1.264 | 0.053 | 0.076 |
| solar/10T/short | 48 | 685 | 0.820 | 0.909 | 0.839 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.307 | 1.039 | 0.469 | 0.474 |
| solar/10T/long | 720 | 685 | 1.451 | 1.575 | 0.505 | 0.691 |
| solar/H/short | 48 | 685 | 1.162 | 0.931 | 0.396 | 0.400 |
| solar/H/medium | 480 | 274 | 1.174 | 1.247 | 0.430 | 0.534 |
| solar/H/long | 720 | 274 | 0.996 | 1.008 | 0.311 | 0.365 |
| solar/D/short | 30 | 274 | 0.989 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.899 | 0.995 | 0.106 | 0.147 |
| hospital/M/short | 12 | 767 | 0.814 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.702 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.400 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.812 | 0.543 | 0.018 | 0.016 |
| us_births/W/short | 8 | 5 | 0.857 | 1.510 | 0.010 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.633 | 5.270 | 0.354 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.596 | 0.771 | 0.260 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.316 | 1.662 | 0.325 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.515 | 2.025 | 0.549 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.917 | 1.116 | 0.429 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.900 | 1.128 | 0.454 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.858 | 1.038 | 0.462 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.989 | 1.362 | 0.379 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.282 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.792 | 1.237 | 0.574 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.769 | 1.113 | 0.374 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.579 | 0.954 | 0.050 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.912 | 1.217 | 0.082 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.057 | 1.271 | 0.096 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.853 | 1.759 | 0.059 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.830 | 1.454 | 0.057 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.783 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.605 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.502 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.496 | 0.608 | 0.223 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.506 | 0.651 | 0.128 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.636 | 1.277 | 0.105 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.912 | 1.290 | 0.216 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.926 | 1.189 | 0.212 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.911 | 1.242 | 0.112 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.595 | 0.685 | 0.108 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.321 | 1.435 | 0.294 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.538 | 1.730 | 0.372 | 0.548 |
| ett1/H/short | 48 | 35 | 1.150 | 1.422 | 0.241 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.497 | 1.582 | 0.360 | 0.501 |
| ett1/H/long | 720 | 21 | 1.483 | 1.553 | 0.368 | 0.513 |
| ett1/D/short | 30 | 21 | 1.691 | 1.760 | 0.305 | 0.423 |
| ett1/W/short | 8 | 14 | 1.334 | 1.375 | 0.267 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.755 | 0.953 | 0.060 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.096 | 1.213 | 0.130 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.139 | 1.379 | 0.131 | 0.209 |
| ett2/H/short | 48 | 35 | 0.712 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.114 | 2.249 | 0.211 | 0.283 |
| ett2/H/long | 720 | 21 | 2.139 | 2.153 | 0.213 | 0.282 |
| ett2/D/short | 30 | 21 | 2.671 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.323 | 1.350 | 0.151 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.449 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.672 | 0.800 | 0.055 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.878 | 0.998 | 0.066 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.607 | 0.883 | 0.043 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.100 | 1.281 | 0.087 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.210 | 1.249 | 0.114 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.315 | 1.518 | 0.083 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.529 | 0.809 | 0.313 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.029 | 1.225 | 0.628 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.293 | 1.507 | 0.476 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.317 | 1.472 | 0.490 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.490 | 0.825 | 0.471 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.097 | 1.244 | 0.724 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.006 | 1.166 | 0.743 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.316 | 1.406 | 0.561 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.794 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.891 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 0.972 | 1.003 | 0.013 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.740 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.851 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.926 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.154 | 1.276 | 0.069 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.898 | 1.572 | 0.566 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.409 | 1.854 | 0.749 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.458 | 1.676 | 0.270 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.573 | 1.529 | 0.282 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.460 | 1.280 | 0.239 | 0.825 |
