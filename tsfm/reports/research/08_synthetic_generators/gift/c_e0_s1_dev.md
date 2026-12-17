# GIFT-Eval dev split — c_e0_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.798 (96) | 0.762 (54) | 0.836 (21) | 0.857 (21) |
| rel. WQL | 0.632 (96) | 0.601 (54) | 0.669 (21) | 0.678 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 4.270 | 5.145 | 0.115 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.363 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.972 | 1.238 | 0.089 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.677 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.255 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.242 | 1.228 | 0.040 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.798 | 1.050 | 0.055 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.938 | 1.140 | 0.073 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.009 | 1.206 | 0.076 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.851 | 0.884 | 0.067 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.152 | 1.479 | 0.094 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.228 | 1.333 | 0.093 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.440 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.208 | 1.264 | 0.051 | 0.076 |
| solar/10T/short | 48 | 685 | 0.770 | 0.909 | 0.767 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.106 | 1.039 | 0.415 | 0.474 |
| solar/10T/long | 720 | 685 | 1.235 | 1.575 | 0.441 | 0.691 |
| solar/H/short | 48 | 685 | 1.182 | 0.931 | 0.434 | 0.400 |
| solar/H/medium | 480 | 274 | 1.253 | 1.247 | 0.461 | 0.534 |
| solar/H/long | 720 | 274 | 1.065 | 1.008 | 0.327 | 0.365 |
| solar/D/short | 30 | 274 | 0.985 | 1.030 | 0.226 | 0.299 |
| solar/W/short | 8 | 137 | 0.961 | 0.995 | 0.111 | 0.147 |
| hospital/M/short | 12 | 767 | 0.797 | 0.933 | 0.057 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 45.376 | 50.555 | 0.074 | 0.133 |
| us_births/D/short | 30 | 5 | 0.413 | 1.856 | 0.023 | 0.122 |
| us_births/M/short | 12 | 2 | 1.171 | 0.543 | 0.025 | 0.016 |
| us_births/W/short | 8 | 5 | 1.094 | 1.510 | 0.013 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.594 | 5.270 | 0.341 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.665 | 0.771 | 0.304 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.482 | 1.662 | 0.376 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.575 | 2.025 | 0.560 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.909 | 1.116 | 0.432 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.903 | 1.128 | 0.457 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.859 | 1.038 | 0.465 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.994 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.737 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.804 | 1.237 | 0.581 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.775 | 1.113 | 0.386 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.613 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.035 | 1.217 | 0.092 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.155 | 1.271 | 0.105 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.923 | 1.759 | 0.065 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.868 | 1.454 | 0.061 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.815 | 1.174 | 0.057 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.597 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.509 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.493 | 0.647 | 0.203 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.505 | 0.608 | 0.238 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.507 | 0.651 | 0.131 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.737 | 1.277 | 0.126 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.976 | 1.290 | 0.220 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.005 | 1.189 | 0.217 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.020 | 1.242 | 0.120 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.741 | 0.685 | 0.149 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.389 | 1.435 | 0.324 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.515 | 1.730 | 0.378 | 0.548 |
| ett1/H/short | 48 | 35 | 1.134 | 1.422 | 0.237 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.530 | 1.582 | 0.374 | 0.501 |
| ett1/H/long | 720 | 21 | 1.522 | 1.553 | 0.388 | 0.513 |
| ett1/D/short | 30 | 21 | 1.605 | 1.760 | 0.303 | 0.423 |
| ett1/W/short | 8 | 14 | 1.278 | 1.375 | 0.287 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.820 | 0.953 | 0.064 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.139 | 1.213 | 0.137 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.136 | 1.379 | 0.134 | 0.209 |
| ett2/H/short | 48 | 35 | 0.755 | 0.789 | 0.066 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.118 | 2.249 | 0.212 | 0.283 |
| ett2/H/long | 720 | 21 | 2.129 | 2.153 | 0.213 | 0.282 |
| ett2/D/short | 30 | 21 | 2.630 | 2.846 | 0.172 | 0.227 |
| ett2/W/short | 8 | 14 | 1.274 | 1.350 | 0.151 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.434 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.727 | 0.800 | 0.053 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.926 | 0.998 | 0.063 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.641 | 0.883 | 0.046 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.197 | 1.281 | 0.093 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.202 | 1.249 | 0.116 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.212 | 1.518 | 0.080 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.574 | 0.809 | 0.337 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.086 | 1.225 | 0.639 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.353 | 1.507 | 0.482 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.435 | 1.472 | 0.497 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.565 | 0.825 | 0.589 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.167 | 1.244 | 0.731 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.105 | 1.166 | 0.747 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.416 | 1.406 | 0.550 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.855 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.975 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.136 | 1.003 | 0.013 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.730 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.876 | 0.880 | 0.012 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.964 | 0.969 | 0.013 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.150 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.926 | 1.572 | 0.587 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.427 | 1.854 | 0.774 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.498 | 1.676 | 0.287 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.564 | 1.529 | 0.277 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.458 | 1.280 | 0.227 | 0.825 |
