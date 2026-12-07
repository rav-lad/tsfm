# GIFT-Eval dev split — e1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 1.006 (96) | 0.916 (54) | 1.089 (21) | 1.183 (21) |
| rel. WQL | 0.788 (96) | 0.717 (54) | 0.859 (21) | 0.923 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 6.845 | 5.145 | 0.168 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.469 | 1.593 | 0.092 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.113 | 1.238 | 0.103 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.859 | 2.898 | 0.052 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.492 | 3.221 | 0.023 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 4.008 | 1.228 | 0.061 | 0.044 |
| electricity/15T/short | 48 | 1850 | 1.044 | 1.050 | 0.070 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 1.377 | 1.140 | 0.105 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.776 | 1.206 | 0.142 | 0.104 |
| electricity/H/short | 48 | 1850 | 1.453 | 0.884 | 0.122 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.906 | 1.479 | 0.157 | 0.145 |
| electricity/H/long | 720 | 1850 | 2.109 | 1.333 | 0.172 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.539 | 1.673 | 0.066 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.323 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.671 | 0.909 | 0.667 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.581 | 1.039 | 0.548 | 0.474 |
| solar/10T/long | 720 | 685 | 1.861 | 1.575 | 0.618 | 0.691 |
| solar/H/short | 48 | 685 | 1.400 | 0.931 | 0.455 | 0.400 |
| solar/H/medium | 480 | 274 | 1.866 | 1.247 | 0.616 | 0.534 |
| solar/H/long | 720 | 274 | 1.774 | 1.008 | 0.505 | 0.365 |
| solar/D/short | 30 | 274 | 0.977 | 1.030 | 0.222 | 0.299 |
| solar/W/short | 8 | 137 | 0.986 | 0.995 | 0.110 | 0.147 |
| hospital/M/short | 12 | 767 | 0.838 | 0.933 | 0.067 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 51.162 | 50.555 | 0.111 | 0.133 |
| us_births/D/short | 30 | 5 | 1.340 | 1.856 | 0.066 | 0.122 |
| us_births/M/short | 12 | 2 | 1.533 | 0.543 | 0.036 | 0.016 |
| us_births/W/short | 8 | 5 | 1.467 | 1.510 | 0.017 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.799 | 5.270 | 0.404 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.788 | 0.771 | 0.360 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.479 | 1.662 | 0.363 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.523 | 2.025 | 0.558 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.941 | 1.116 | 0.453 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.933 | 1.128 | 0.469 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.882 | 1.038 | 0.472 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.986 | 1.362 | 0.384 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.834 | 1.000 | 0.320 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.811 | 1.237 | 0.588 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.762 | 1.113 | 0.374 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.626 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.007 | 1.217 | 0.092 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.254 | 1.271 | 0.117 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 1.336 | 1.759 | 0.094 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 1.410 | 1.454 | 0.099 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 1.360 | 1.174 | 0.093 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 1.036 | 1.143 | 0.048 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.528 | 0.682 | 0.197 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.506 | 0.647 | 0.209 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.529 | 0.608 | 0.247 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.546 | 0.651 | 0.142 | 0.208 |
| m_dense/H/short | 48 | 150 | 1.350 | 1.277 | 0.221 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.702 | 1.290 | 0.345 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.709 | 1.189 | 0.340 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.252 | 1.242 | 0.153 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.852 | 0.685 | 0.152 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.581 | 1.435 | 0.357 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.836 | 1.730 | 0.455 | 0.548 |
| ett1/H/short | 48 | 35 | 1.355 | 1.422 | 0.287 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.724 | 1.582 | 0.430 | 0.501 |
| ett1/H/long | 720 | 21 | 1.793 | 1.553 | 0.457 | 0.513 |
| ett1/D/short | 30 | 21 | 1.645 | 1.760 | 0.322 | 0.423 |
| ett1/W/short | 8 | 14 | 1.451 | 1.375 | 0.331 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.890 | 0.953 | 0.071 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.213 | 1.213 | 0.146 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.201 | 1.379 | 0.142 | 0.209 |
| ett2/H/short | 48 | 35 | 0.867 | 0.789 | 0.077 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.188 | 2.249 | 0.219 | 0.283 |
| ett2/H/long | 720 | 21 | 2.235 | 2.153 | 0.230 | 0.282 |
| ett2/D/short | 30 | 21 | 2.703 | 2.846 | 0.167 | 0.227 |
| ett2/W/short | 8 | 14 | 1.690 | 1.350 | 0.183 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.460 | 1.374 | 0.055 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.796 | 0.800 | 0.062 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 1.002 | 0.998 | 0.076 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.703 | 0.883 | 0.058 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.240 | 1.281 | 0.119 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.395 | 1.249 | 0.148 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.310 | 1.518 | 0.086 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.579 | 0.809 | 0.327 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.066 | 1.225 | 0.595 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.330 | 1.507 | 0.451 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.352 | 1.472 | 0.548 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.571 | 0.825 | 0.489 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.238 | 1.244 | 0.787 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.159 | 1.166 | 0.672 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.516 | 1.406 | 0.650 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 2.109 | 0.874 | 0.021 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 3.736 | 0.843 | 0.034 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 5.176 | 1.003 | 0.047 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.406 | 0.869 | 0.022 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 2.377 | 0.880 | 0.032 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 3.095 | 0.969 | 0.043 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.143 | 1.276 | 0.065 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.862 | 1.572 | 0.546 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.478 | 1.854 | 0.819 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.516 | 1.676 | 0.304 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.590 | 1.529 | 0.282 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.521 | 1.280 | 0.252 | 0.825 |
