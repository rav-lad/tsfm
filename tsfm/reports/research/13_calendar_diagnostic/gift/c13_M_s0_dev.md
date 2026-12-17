# GIFT-Eval dev split — c13_M_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.759 (96) | 0.724 (54) | 0.797 (21) | 0.818 (21) |
| rel. WQL | 0.603 (96) | 0.569 (54) | 0.643 (21) | 0.655 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.546 | 5.145 | 0.105 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.292 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.953 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.495 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.327 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.017 | 1.228 | 0.044 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.736 | 1.050 | 0.050 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.888 | 1.140 | 0.068 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.955 | 1.206 | 0.076 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.786 | 0.884 | 0.064 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.061 | 1.479 | 0.093 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.175 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.374 | 1.673 | 0.057 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.284 | 1.264 | 0.058 | 0.076 |
| solar/10T/short | 48 | 685 | 0.624 | 0.909 | 0.626 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.135 | 1.039 | 0.420 | 0.474 |
| solar/10T/long | 720 | 685 | 1.396 | 1.575 | 0.491 | 0.691 |
| solar/H/short | 48 | 685 | 1.057 | 0.931 | 0.359 | 0.400 |
| solar/H/medium | 480 | 274 | 1.198 | 1.247 | 0.438 | 0.534 |
| solar/H/long | 720 | 274 | 1.022 | 1.008 | 0.315 | 0.365 |
| solar/D/short | 30 | 274 | 0.990 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.934 | 0.995 | 0.109 | 0.147 |
| hospital/M/short | 12 | 767 | 0.814 | 0.933 | 0.058 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.624 | 50.555 | 0.038 | 0.133 |
| us_births/D/short | 30 | 5 | 0.382 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.870 | 0.543 | 0.020 | 0.016 |
| us_births/W/short | 8 | 5 | 0.963 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.876 | 5.270 | 0.441 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.572 | 0.771 | 0.247 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.511 | 1.662 | 0.363 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.517 | 2.025 | 0.546 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.904 | 1.116 | 0.426 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.895 | 1.128 | 0.453 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.850 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 1.000 | 1.362 | 0.382 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.735 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.788 | 1.237 | 0.569 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.777 | 1.113 | 0.381 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.575 | 0.954 | 0.049 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.890 | 1.217 | 0.079 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.024 | 1.271 | 0.092 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.826 | 1.759 | 0.057 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.797 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.744 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.600 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.647 | 0.196 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.497 | 0.608 | 0.226 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.500 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.628 | 1.277 | 0.101 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.870 | 1.290 | 0.201 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.911 | 1.189 | 0.194 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.902 | 1.242 | 0.111 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.578 | 0.685 | 0.107 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.384 | 1.435 | 0.302 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.516 | 1.730 | 0.357 | 0.548 |
| ett1/H/short | 48 | 35 | 1.156 | 1.422 | 0.249 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.428 | 1.582 | 0.347 | 0.501 |
| ett1/H/long | 720 | 21 | 1.399 | 1.553 | 0.349 | 0.513 |
| ett1/D/short | 30 | 21 | 1.543 | 1.760 | 0.291 | 0.423 |
| ett1/W/short | 8 | 14 | 1.280 | 1.375 | 0.273 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.778 | 0.953 | 0.062 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.142 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.157 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.720 | 0.789 | 0.062 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.111 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.096 | 2.153 | 0.208 | 0.282 |
| ett2/D/short | 30 | 21 | 2.707 | 2.846 | 0.162 | 0.227 |
| ett2/W/short | 8 | 14 | 1.314 | 1.350 | 0.155 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.438 | 1.374 | 0.060 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.655 | 0.800 | 0.050 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.834 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.630 | 0.883 | 0.045 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.185 | 1.281 | 0.095 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.166 | 1.249 | 0.124 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.275 | 1.518 | 0.087 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.528 | 0.809 | 0.308 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.032 | 1.225 | 0.642 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.275 | 1.507 | 0.467 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.304 | 1.472 | 0.471 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.495 | 0.825 | 0.460 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.088 | 1.244 | 0.677 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 0.987 | 1.166 | 0.661 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.274 | 1.406 | 0.559 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.784 | 0.874 | 0.010 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.996 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.116 | 1.003 | 0.014 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.747 | 0.869 | 0.010 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.860 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.909 | 0.969 | 0.014 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.156 | 1.276 | 0.067 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.833 | 1.572 | 0.516 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.245 | 1.854 | 0.666 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.451 | 1.676 | 0.268 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.532 | 1.529 | 0.260 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.457 | 1.280 | 0.230 | 0.825 |
