# GIFT-Eval dev split — c_e4_s1_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.776 (96) | 0.735 (54) | 0.812 (21) | 0.853 (21) |
| rel. WQL | 0.617 (96) | 0.582 (54) | 0.651 (21) | 0.681 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.362 | 5.145 | 0.100 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.300 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.962 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.526 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.259 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.032 | 1.228 | 0.046 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.745 | 1.050 | 0.052 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.908 | 1.140 | 0.070 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.986 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.777 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.072 | 1.479 | 0.089 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.169 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.393 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.285 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.714 | 0.909 | 0.713 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.160 | 1.039 | 0.412 | 0.474 |
| solar/10T/long | 720 | 685 | 1.471 | 1.575 | 0.498 | 0.691 |
| solar/H/short | 48 | 685 | 1.158 | 0.931 | 0.385 | 0.400 |
| solar/H/medium | 480 | 274 | 1.226 | 1.247 | 0.433 | 0.534 |
| solar/H/long | 720 | 274 | 1.020 | 1.008 | 0.311 | 0.365 |
| solar/D/short | 30 | 274 | 0.993 | 1.030 | 0.224 | 0.299 |
| solar/W/short | 8 | 137 | 0.939 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.809 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.115 | 50.555 | 0.045 | 0.133 |
| us_births/D/short | 30 | 5 | 0.389 | 1.856 | 0.022 | 0.122 |
| us_births/M/short | 12 | 2 | 0.958 | 0.543 | 0.021 | 0.016 |
| us_births/W/short | 8 | 5 | 1.037 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.047 | 5.270 | 0.376 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.585 | 0.771 | 0.267 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.287 | 1.662 | 0.307 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.517 | 2.025 | 0.553 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.929 | 1.116 | 0.434 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.905 | 1.128 | 0.456 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.866 | 1.038 | 0.468 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.991 | 1.362 | 0.378 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.736 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.792 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.768 | 1.113 | 0.382 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.601 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.929 | 1.217 | 0.083 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.120 | 1.271 | 0.101 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.848 | 1.759 | 0.059 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.821 | 1.454 | 0.057 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.772 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.606 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.480 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.498 | 0.608 | 0.226 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.501 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.617 | 1.277 | 0.102 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.891 | 1.290 | 0.210 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.891 | 1.189 | 0.207 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.841 | 1.242 | 0.107 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.629 | 0.685 | 0.115 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.307 | 1.435 | 0.287 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.490 | 1.730 | 0.349 | 0.548 |
| ett1/H/short | 48 | 35 | 1.129 | 1.422 | 0.245 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.504 | 1.582 | 0.360 | 0.501 |
| ett1/H/long | 720 | 21 | 1.522 | 1.553 | 0.384 | 0.513 |
| ett1/D/short | 30 | 21 | 1.574 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.339 | 1.375 | 0.286 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.747 | 0.953 | 0.058 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.104 | 1.213 | 0.131 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.127 | 1.379 | 0.129 | 0.209 |
| ett2/H/short | 48 | 35 | 0.728 | 0.789 | 0.064 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.090 | 2.249 | 0.208 | 0.283 |
| ett2/H/long | 720 | 21 | 2.127 | 2.153 | 0.211 | 0.282 |
| ett2/D/short | 30 | 21 | 2.664 | 2.846 | 0.167 | 0.227 |
| ett2/W/short | 8 | 14 | 1.330 | 1.350 | 0.155 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.444 | 1.374 | 0.058 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.677 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.879 | 0.998 | 0.062 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.611 | 0.883 | 0.041 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.096 | 1.281 | 0.083 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.198 | 1.249 | 0.110 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.324 | 1.518 | 0.087 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.532 | 0.809 | 0.318 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.060 | 1.225 | 0.634 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.297 | 1.507 | 0.483 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.315 | 1.472 | 0.485 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.497 | 0.825 | 0.521 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.101 | 1.244 | 0.711 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.004 | 1.166 | 0.750 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.324 | 1.406 | 0.556 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.060 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.026 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.376 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.877 | 0.869 | 0.013 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.919 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.080 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.153 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.921 | 1.572 | 0.578 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.409 | 1.854 | 0.771 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.505 | 1.676 | 0.290 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.575 | 1.529 | 0.285 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.457 | 1.280 | 0.237 | 0.825 |
