# GIFT-Eval dev split — r09_cap2_s0_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.784 (96) | 0.743 (54) | 0.820 (21) | 0.861 (21) |
| rel. WQL | 0.626 (96) | 0.590 (54) | 0.663 (21) | 0.689 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.265 | 5.145 | 0.099 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.289 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.964 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.537 | 2.898 | 0.044 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.305 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.117 | 1.228 | 0.048 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.751 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.917 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.998 | 1.206 | 0.075 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.799 | 0.884 | 0.065 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.086 | 1.479 | 0.095 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.172 | 1.333 | 0.090 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.426 | 1.673 | 0.061 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.342 | 1.264 | 0.063 | 0.076 |
| solar/10T/short | 48 | 685 | 0.757 | 0.909 | 0.807 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.199 | 1.039 | 0.429 | 0.474 |
| solar/10T/long | 720 | 685 | 1.375 | 1.575 | 0.474 | 0.691 |
| solar/H/short | 48 | 685 | 1.152 | 0.931 | 0.422 | 0.400 |
| solar/H/medium | 480 | 274 | 1.249 | 1.247 | 0.462 | 0.534 |
| solar/H/long | 720 | 274 | 1.023 | 1.008 | 0.321 | 0.365 |
| solar/D/short | 30 | 274 | 1.004 | 1.030 | 0.229 | 0.299 |
| solar/W/short | 8 | 137 | 0.930 | 0.995 | 0.107 | 0.147 |
| hospital/M/short | 12 | 767 | 0.821 | 0.933 | 0.061 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.053 | 50.555 | 0.044 | 0.133 |
| us_births/D/short | 30 | 5 | 0.386 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.847 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 0.967 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.833 | 5.270 | 0.360 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.575 | 0.771 | 0.258 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.399 | 1.662 | 0.353 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.550 | 2.025 | 0.551 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.901 | 1.116 | 0.425 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.896 | 1.128 | 0.455 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.863 | 1.038 | 0.467 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.996 | 1.362 | 0.377 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.735 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.799 | 1.237 | 0.582 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.778 | 1.113 | 0.379 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.617 | 0.954 | 0.053 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.960 | 1.217 | 0.086 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.185 | 1.271 | 0.108 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.862 | 1.759 | 0.061 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.800 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.777 | 1.174 | 0.055 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.611 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.507 | 0.682 | 0.189 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.484 | 0.647 | 0.198 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.496 | 0.608 | 0.233 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.508 | 0.651 | 0.129 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.670 | 1.277 | 0.109 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.908 | 1.290 | 0.216 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.917 | 1.189 | 0.205 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.874 | 1.242 | 0.109 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.672 | 0.685 | 0.118 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.344 | 1.435 | 0.299 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.534 | 1.730 | 0.369 | 0.548 |
| ett1/H/short | 48 | 35 | 1.167 | 1.422 | 0.256 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.504 | 1.582 | 0.362 | 0.501 |
| ett1/H/long | 720 | 21 | 1.498 | 1.553 | 0.378 | 0.513 |
| ett1/D/short | 30 | 21 | 1.643 | 1.760 | 0.307 | 0.423 |
| ett1/W/short | 8 | 14 | 1.307 | 1.375 | 0.271 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.838 | 0.953 | 0.068 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.147 | 1.213 | 0.136 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.128 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.744 | 0.789 | 0.065 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.129 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.156 | 2.153 | 0.216 | 0.282 |
| ett2/D/short | 30 | 21 | 2.704 | 2.846 | 0.164 | 0.227 |
| ett2/W/short | 8 | 14 | 1.310 | 1.350 | 0.148 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.446 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.691 | 0.800 | 0.051 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.929 | 0.998 | 0.064 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.637 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.094 | 1.281 | 0.084 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.197 | 1.249 | 0.108 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.264 | 1.518 | 0.085 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.538 | 0.809 | 0.324 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.058 | 1.225 | 0.664 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.305 | 1.507 | 0.509 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.395 | 1.472 | 0.502 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.508 | 0.825 | 0.556 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.126 | 1.244 | 0.705 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.043 | 1.166 | 0.743 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.350 | 1.406 | 0.595 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.026 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.033 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.285 | 1.003 | 0.016 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.883 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.924 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.073 | 0.969 | 0.016 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.165 | 1.276 | 0.072 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.915 | 1.572 | 0.581 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.605 | 1.854 | 0.866 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.504 | 1.676 | 0.297 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.560 | 1.529 | 0.282 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.442 | 1.280 | 0.222 | 0.825 |
