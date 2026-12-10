# GIFT-Eval dev split — c11_B_s1_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.757 (96) | 0.725 (54) | 0.783 (21) | 0.816 (21) |
| rel. WQL | 0.604 (96) | 0.573 (54) | 0.636 (21) | 0.658 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.725 | 5.145 | 0.107 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.293 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.957 | 1.238 | 0.090 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.480 | 2.898 | 0.043 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.308 | 3.221 | 0.022 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.003 | 1.228 | 0.040 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.745 | 1.050 | 0.051 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.888 | 1.140 | 0.069 | 0.102 |
| electricity/15T/long | 720 | 1850 | 0.935 | 1.206 | 0.072 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.789 | 0.884 | 0.062 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.063 | 1.479 | 0.087 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.175 | 1.333 | 0.089 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.351 | 1.673 | 0.058 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.308 | 1.264 | 0.061 | 0.076 |
| solar/10T/short | 48 | 685 | 0.682 | 0.909 | 0.705 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.007 | 1.039 | 0.386 | 0.474 |
| solar/10T/long | 720 | 685 | 1.190 | 1.575 | 0.431 | 0.691 |
| solar/H/short | 48 | 685 | 1.027 | 0.931 | 0.355 | 0.400 |
| solar/H/medium | 480 | 274 | 1.171 | 1.247 | 0.428 | 0.534 |
| solar/H/long | 720 | 274 | 1.001 | 1.008 | 0.312 | 0.365 |
| solar/D/short | 30 | 274 | 0.982 | 1.030 | 0.222 | 0.299 |
| solar/W/short | 8 | 137 | 0.933 | 0.995 | 0.106 | 0.147 |
| hospital/M/short | 12 | 767 | 0.818 | 0.933 | 0.060 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 38.725 | 50.555 | 0.052 | 0.133 |
| us_births/D/short | 30 | 5 | 0.376 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 1.071 | 0.543 | 0.024 | 0.016 |
| us_births/W/short | 8 | 5 | 0.908 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.179 | 5.270 | 0.387 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.564 | 0.771 | 0.252 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.413 | 1.662 | 0.343 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.541 | 2.025 | 0.554 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.892 | 1.116 | 0.418 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.894 | 1.128 | 0.451 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.851 | 1.038 | 0.460 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.981 | 1.362 | 0.376 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.733 | 1.000 | 0.280 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.792 | 1.237 | 0.575 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.785 | 1.113 | 0.385 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.601 | 0.954 | 0.052 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.941 | 1.217 | 0.084 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.063 | 1.271 | 0.096 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.803 | 1.759 | 0.056 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.796 | 1.454 | 0.056 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.750 | 1.174 | 0.052 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.597 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.503 | 0.682 | 0.188 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.479 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.486 | 0.608 | 0.221 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.494 | 0.651 | 0.126 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.585 | 1.277 | 0.094 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.835 | 1.290 | 0.193 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.909 | 1.189 | 0.196 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.868 | 1.242 | 0.110 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.604 | 0.685 | 0.110 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.335 | 1.435 | 0.291 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.457 | 1.730 | 0.347 | 0.548 |
| ett1/H/short | 48 | 35 | 1.175 | 1.422 | 0.254 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.445 | 1.582 | 0.351 | 0.501 |
| ett1/H/long | 720 | 21 | 1.455 | 1.553 | 0.366 | 0.513 |
| ett1/D/short | 30 | 21 | 1.620 | 1.760 | 0.300 | 0.423 |
| ett1/W/short | 8 | 14 | 1.348 | 1.375 | 0.289 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.737 | 0.953 | 0.057 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.106 | 1.213 | 0.132 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.144 | 1.379 | 0.133 | 0.209 |
| ett2/H/short | 48 | 35 | 0.746 | 0.789 | 0.064 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.130 | 2.249 | 0.210 | 0.283 |
| ett2/H/long | 720 | 21 | 2.094 | 2.153 | 0.208 | 0.282 |
| ett2/D/short | 30 | 21 | 2.668 | 2.846 | 0.166 | 0.227 |
| ett2/W/short | 8 | 14 | 1.455 | 1.350 | 0.173 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.422 | 1.374 | 0.052 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.633 | 0.800 | 0.049 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.829 | 0.998 | 0.060 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.628 | 0.883 | 0.046 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.168 | 1.281 | 0.097 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.188 | 1.249 | 0.121 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.303 | 1.518 | 0.081 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.531 | 0.809 | 0.320 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.023 | 1.225 | 0.605 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.288 | 1.507 | 0.449 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.309 | 1.472 | 0.475 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.494 | 0.825 | 0.447 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.089 | 1.244 | 0.690 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.011 | 1.166 | 0.698 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.298 | 1.406 | 0.559 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.727 | 0.874 | 0.009 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.880 | 0.843 | 0.011 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.141 | 1.003 | 0.015 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.723 | 0.869 | 0.011 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.809 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 0.903 | 0.969 | 0.015 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.162 | 1.276 | 0.071 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.834 | 1.572 | 0.514 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.333 | 1.854 | 0.688 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.477 | 1.676 | 0.283 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.557 | 1.529 | 0.274 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.460 | 1.280 | 0.229 | 0.825 |
