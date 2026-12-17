# GIFT-Eval dev split — e2_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.844 (96) | 0.775 (54) | 0.913 (21) | 0.968 (21) |
| rel. WQL | 0.670 (96) | 0.604 (54) | 0.748 (21) | 0.785 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.950 | 5.145 | 0.114 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.331 | 1.593 | 0.085 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.006 | 1.238 | 0.095 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.686 | 2.898 | 0.046 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.531 | 3.221 | 0.023 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.196 | 1.228 | 0.039 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.809 | 1.050 | 0.057 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.998 | 1.140 | 0.081 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.150 | 1.206 | 0.092 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.810 | 0.884 | 0.068 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.160 | 1.479 | 0.103 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.240 | 1.333 | 0.098 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.442 | 1.673 | 0.063 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.375 | 1.264 | 0.059 | 0.076 |
| solar/10T/short | 48 | 685 | 0.918 | 0.909 | 0.917 | 1.129 |
| solar/10T/medium | 480 | 685 | 2.336 | 1.039 | 0.850 | 0.474 |
| solar/10T/long | 720 | 685 | 2.324 | 1.575 | 0.853 | 0.691 |
| solar/H/short | 48 | 685 | 1.018 | 0.931 | 0.344 | 0.400 |
| solar/H/medium | 480 | 274 | 1.284 | 1.247 | 0.449 | 0.534 |
| solar/H/long | 720 | 274 | 1.119 | 1.008 | 0.345 | 0.365 |
| solar/D/short | 30 | 274 | 1.013 | 1.030 | 0.229 | 0.299 |
| solar/W/short | 8 | 137 | 0.915 | 0.995 | 0.106 | 0.147 |
| hospital/M/short | 12 | 767 | 0.837 | 0.933 | 0.064 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.698 | 50.555 | 0.031 | 0.133 |
| us_births/D/short | 30 | 5 | 0.451 | 1.856 | 0.025 | 0.122 |
| us_births/M/short | 12 | 2 | 0.824 | 0.543 | 0.020 | 0.016 |
| us_births/W/short | 8 | 5 | 0.982 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.027 | 5.270 | 0.392 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.647 | 0.771 | 0.288 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.556 | 1.662 | 0.377 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.528 | 2.025 | 0.560 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.907 | 1.116 | 0.417 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.910 | 1.128 | 0.460 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.889 | 1.038 | 0.483 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.994 | 1.362 | 0.382 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.756 | 1.000 | 0.288 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.802 | 1.237 | 0.584 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.775 | 1.113 | 0.375 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.649 | 0.954 | 0.056 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.176 | 1.217 | 0.107 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.429 | 1.271 | 0.135 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.905 | 1.759 | 0.063 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.862 | 1.454 | 0.060 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.827 | 1.174 | 0.058 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.643 | 1.143 | 0.031 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.486 | 0.647 | 0.196 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.500 | 0.608 | 0.218 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.519 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.751 | 1.277 | 0.122 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.941 | 1.290 | 0.231 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.920 | 1.189 | 0.213 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.931 | 1.242 | 0.118 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.599 | 0.685 | 0.112 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.326 | 1.435 | 0.311 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.567 | 1.730 | 0.394 | 0.548 |
| ett1/H/short | 48 | 35 | 1.208 | 1.422 | 0.260 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.485 | 1.582 | 0.359 | 0.501 |
| ett1/H/long | 720 | 21 | 1.524 | 1.553 | 0.386 | 0.513 |
| ett1/D/short | 30 | 21 | 1.630 | 1.760 | 0.306 | 0.423 |
| ett1/W/short | 8 | 14 | 1.470 | 1.375 | 0.288 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.783 | 0.953 | 0.061 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.105 | 1.213 | 0.129 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.171 | 1.379 | 0.135 | 0.209 |
| ett2/H/short | 48 | 35 | 0.749 | 0.789 | 0.065 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.031 | 2.249 | 0.203 | 0.283 |
| ett2/H/long | 720 | 21 | 2.080 | 2.153 | 0.209 | 0.282 |
| ett2/D/short | 30 | 21 | 2.928 | 2.846 | 0.184 | 0.227 |
| ett2/W/short | 8 | 14 | 1.547 | 1.350 | 0.172 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.521 | 1.374 | 0.078 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.813 | 0.800 | 0.090 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.943 | 0.998 | 0.099 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.627 | 0.883 | 0.044 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.099 | 1.281 | 0.090 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.202 | 1.249 | 0.114 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.462 | 1.518 | 0.086 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.590 | 0.809 | 0.350 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.101 | 1.225 | 0.642 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.346 | 1.507 | 0.502 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.314 | 1.472 | 0.489 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.548 | 0.825 | 0.494 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.298 | 1.244 | 0.798 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.177 | 1.166 | 0.769 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.337 | 1.406 | 0.591 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.036 | 0.874 | 0.011 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.565 | 0.843 | 0.017 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 2.702 | 1.003 | 0.028 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.876 | 0.869 | 0.012 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 1.200 | 0.880 | 0.017 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.823 | 0.969 | 0.026 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.203 | 1.276 | 0.092 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.991 | 1.572 | 0.598 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.325 | 1.854 | 0.681 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.507 | 1.676 | 0.297 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.608 | 1.529 | 0.300 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.480 | 1.280 | 0.244 | 0.825 |
