# GIFT-Eval dev split — b_gp_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.846 (96) | 0.801 (54) | 0.893 (21) | 0.921 (21) |
| rel. WQL | 0.671 (96) | 0.630 (54) | 0.721 (21) | 0.735 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.504 | 5.145 | 0.102 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.399 | 1.593 | 0.089 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.026 | 1.238 | 0.094 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.687 | 2.898 | 0.053 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.485 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.394 | 1.228 | 0.047 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.905 | 1.050 | 0.061 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 1.022 | 1.140 | 0.083 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.074 | 1.206 | 0.081 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.925 | 0.884 | 0.072 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.206 | 1.479 | 0.097 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.302 | 1.333 | 0.101 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.507 | 1.673 | 0.067 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.332 | 1.264 | 0.067 | 0.076 |
| solar/10T/short | 48 | 685 | 0.758 | 0.909 | 0.818 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.057 | 1.039 | 0.407 | 0.474 |
| solar/10T/long | 720 | 685 | 1.249 | 1.575 | 0.456 | 0.691 |
| solar/H/short | 48 | 685 | 1.199 | 0.931 | 0.434 | 0.400 |
| solar/H/medium | 480 | 274 | 1.268 | 1.247 | 0.471 | 0.534 |
| solar/H/long | 720 | 274 | 1.082 | 1.008 | 0.336 | 0.365 |
| solar/D/short | 30 | 274 | 1.001 | 1.030 | 0.231 | 0.299 |
| solar/W/short | 8 | 137 | 0.983 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.818 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.363 | 50.555 | 0.039 | 0.133 |
| us_births/D/short | 30 | 5 | 0.458 | 1.856 | 0.025 | 0.122 |
| us_births/M/short | 12 | 2 | 1.232 | 0.543 | 0.029 | 0.016 |
| us_births/W/short | 8 | 5 | 1.243 | 1.510 | 0.014 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.487 | 5.270 | 0.340 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.681 | 0.771 | 0.321 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.685 | 1.662 | 0.428 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.595 | 2.025 | 0.581 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.930 | 1.116 | 0.444 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.917 | 1.128 | 0.468 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.874 | 1.038 | 0.468 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.009 | 1.362 | 0.388 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.756 | 1.000 | 0.289 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.812 | 1.237 | 0.595 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.761 | 1.113 | 0.387 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.595 | 0.954 | 0.051 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.045 | 1.217 | 0.092 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.241 | 1.271 | 0.114 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 1.015 | 1.759 | 0.072 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.970 | 1.454 | 0.069 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.912 | 1.174 | 0.065 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.629 | 1.143 | 0.030 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.510 | 0.682 | 0.192 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.494 | 0.647 | 0.210 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.516 | 0.608 | 0.249 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.518 | 0.651 | 0.133 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.879 | 1.277 | 0.151 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.080 | 1.290 | 0.247 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.129 | 1.189 | 0.251 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.060 | 1.242 | 0.130 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.711 | 0.685 | 0.128 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.348 | 1.435 | 0.302 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.537 | 1.730 | 0.372 | 0.548 |
| ett1/H/short | 48 | 35 | 1.220 | 1.422 | 0.252 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.514 | 1.582 | 0.365 | 0.501 |
| ett1/H/long | 720 | 21 | 1.469 | 1.553 | 0.375 | 0.513 |
| ett1/D/short | 30 | 21 | 1.558 | 1.760 | 0.304 | 0.423 |
| ett1/W/short | 8 | 14 | 1.298 | 1.375 | 0.290 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.935 | 0.953 | 0.075 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.153 | 1.213 | 0.138 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.138 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.878 | 0.789 | 0.077 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.207 | 2.249 | 0.219 | 0.283 |
| ett2/H/long | 720 | 21 | 2.223 | 2.153 | 0.221 | 0.282 |
| ett2/D/short | 30 | 21 | 2.722 | 2.846 | 0.173 | 0.227 |
| ett2/W/short | 8 | 14 | 1.437 | 1.350 | 0.168 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.453 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.715 | 0.800 | 0.056 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.867 | 0.998 | 0.070 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.646 | 0.883 | 0.051 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.182 | 1.281 | 0.098 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.294 | 1.249 | 0.126 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.285 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.608 | 0.809 | 0.349 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.107 | 1.225 | 0.763 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.383 | 1.507 | 0.574 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.419 | 1.472 | 0.492 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.597 | 0.825 | 0.549 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.197 | 1.244 | 0.717 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.147 | 1.166 | 0.747 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.466 | 1.406 | 0.595 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.215 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.787 | 0.843 | 0.018 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.936 | 1.003 | 0.019 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.109 | 0.869 | 0.014 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.284 | 0.880 | 0.018 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.386 | 0.969 | 0.019 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.162 | 1.276 | 0.072 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.940 | 1.572 | 0.581 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.270 | 1.854 | 0.662 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.515 | 1.676 | 0.301 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.568 | 1.529 | 0.277 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.536 | 1.280 | 0.259 | 0.825 |
