# GIFT-Eval dev split — r09_ctx2_s1_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.765 (96) | 0.728 (54) | 0.794 (21) | 0.836 (21) |
| rel. WQL | 0.611 (96) | 0.573 (54) | 0.646 (21) | 0.678 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.583 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.289 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.961 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.475 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.279 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.003 | 1.228 | 0.037 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.777 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.908 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.984 | 1.206 | 0.076 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.756 | 0.884 | 0.061 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.051 | 1.479 | 0.085 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.156 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.362 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.315 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.673 | 0.909 | 0.683 | 1.129 |
| solar/10T/medium | 480 | 685 | 0.955 | 1.039 | 0.359 | 0.474 |
| solar/10T/long | 720 | 685 | 1.209 | 1.575 | 0.430 | 0.691 |
| solar/H/short | 48 | 685 | 1.037 | 0.931 | 0.362 | 0.400 |
| solar/H/medium | 480 | 274 | 1.151 | 1.247 | 0.426 | 0.534 |
| solar/H/long | 720 | 274 | 1.000 | 1.008 | 0.314 | 0.365 |
| solar/D/short | 30 | 274 | 0.984 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.930 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.822 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.995 | 50.555 | 0.045 | 0.133 |
| us_births/D/short | 30 | 5 | 0.384 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.062 | 0.543 | 0.024 | 0.016 |
| us_births/W/short | 8 | 5 | 0.949 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.006 | 5.270 | 0.377 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.564 | 0.771 | 0.251 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.451 | 1.662 | 0.349 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.534 | 2.025 | 0.554 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.902 | 1.116 | 0.422 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.890 | 1.128 | 0.448 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.855 | 1.038 | 0.461 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.984 | 1.362 | 0.377 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.736 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.793 | 1.237 | 0.575 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.781 | 1.113 | 0.381 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.607 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.003 | 1.217 | 0.089 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.155 | 1.271 | 0.105 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.812 | 1.759 | 0.056 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.812 | 1.454 | 0.057 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.771 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.606 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.495 | 0.608 | 0.223 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.502 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.598 | 1.277 | 0.095 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.883 | 1.290 | 0.206 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.900 | 1.189 | 0.201 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.887 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.591 | 0.685 | 0.103 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.319 | 1.435 | 0.297 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.484 | 1.730 | 0.362 | 0.548 |
| ett1/H/short | 48 | 35 | 1.146 | 1.422 | 0.250 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.458 | 1.582 | 0.355 | 0.501 |
| ett1/H/long | 720 | 21 | 1.470 | 1.553 | 0.374 | 0.513 |
| ett1/D/short | 30 | 21 | 1.597 | 1.760 | 0.296 | 0.423 |
| ett1/W/short | 8 | 14 | 1.356 | 1.375 | 0.294 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.739 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.110 | 1.213 | 0.132 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.126 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.751 | 0.789 | 0.067 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.121 | 2.249 | 0.209 | 0.283 |
| ett2/H/long | 720 | 21 | 2.137 | 2.153 | 0.214 | 0.282 |
| ett2/D/short | 30 | 21 | 2.690 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.426 | 1.350 | 0.170 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.423 | 1.374 | 0.052 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.659 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.869 | 0.998 | 0.062 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.601 | 0.883 | 0.042 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.112 | 1.281 | 0.086 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.205 | 1.249 | 0.113 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.293 | 1.518 | 0.084 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.532 | 0.809 | 0.321 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.037 | 1.225 | 0.635 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.297 | 1.507 | 0.473 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.303 | 1.472 | 0.478 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.493 | 0.825 | 0.461 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.104 | 1.244 | 0.738 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.020 | 1.166 | 0.738 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.304 | 1.406 | 0.556 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.812 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.938 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.225 | 1.003 | 0.017 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.792 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.855 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.978 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.161 | 1.276 | 0.072 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.909 | 1.572 | 0.568 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.417 | 1.854 | 0.755 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.498 | 1.676 | 0.295 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.551 | 1.529 | 0.269 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.470 | 1.280 | 0.233 | 0.825 |
