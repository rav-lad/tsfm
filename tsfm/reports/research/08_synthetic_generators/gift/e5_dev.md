# GIFT-Eval dev split — e5_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.830 (96) | 0.783 (54) | 0.846 (21) | 0.942 (21) |
| rel. WQL | 0.652 (96) | 0.610 (54) | 0.683 (21) | 0.739 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.299 | 5.145 | 0.100 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.339 | 1.593 | 0.086 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 1.009 | 1.238 | 0.096 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.570 | 2.898 | 0.050 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.545 | 3.221 | 0.023 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.252 | 1.228 | 0.037 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.811 | 1.050 | 0.056 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.938 | 1.140 | 0.075 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.046 | 1.206 | 0.081 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.845 | 0.884 | 0.074 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.139 | 1.479 | 0.100 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.244 | 1.333 | 0.094 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.449 | 1.673 | 0.062 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.338 | 1.264 | 0.060 | 0.076 |
| solar/10T/short | 48 | 685 | 0.621 | 0.909 | 0.627 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.199 | 1.039 | 0.425 | 0.474 |
| solar/10T/long | 720 | 685 | 1.397 | 1.575 | 0.474 | 0.691 |
| solar/H/short | 48 | 685 | 1.217 | 0.931 | 0.424 | 0.400 |
| solar/H/medium | 480 | 274 | 1.282 | 1.247 | 0.460 | 0.534 |
| solar/H/long | 720 | 274 | 1.058 | 1.008 | 0.329 | 0.365 |
| solar/D/short | 30 | 274 | 0.978 | 1.030 | 0.222 | 0.299 |
| solar/W/short | 8 | 137 | 0.955 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.831 | 0.933 | 0.064 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.214 | 50.555 | 0.035 | 0.133 |
| us_births/D/short | 30 | 5 | 0.444 | 1.856 | 0.025 | 0.122 |
| us_births/M/short | 12 | 2 | 0.866 | 0.543 | 0.019 | 0.016 |
| us_births/W/short | 8 | 5 | 1.035 | 1.510 | 0.012 | 0.023 |
| saugeen/D/short | 30 | 5 | 4.311 | 5.270 | 0.418 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.660 | 0.771 | 0.284 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.740 | 1.662 | 0.433 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.512 | 2.025 | 0.554 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.966 | 1.116 | 0.467 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.919 | 1.128 | 0.473 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.882 | 1.038 | 0.477 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.988 | 1.362 | 0.378 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.769 | 1.000 | 0.293 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.812 | 1.237 | 0.595 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.775 | 1.113 | 0.383 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.638 | 0.954 | 0.054 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 1.001 | 1.217 | 0.090 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.270 | 1.271 | 0.118 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.946 | 1.759 | 0.066 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.880 | 1.454 | 0.061 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.849 | 1.174 | 0.059 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.644 | 1.143 | 0.031 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.507 | 0.682 | 0.190 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.491 | 0.647 | 0.201 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.500 | 0.608 | 0.228 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.513 | 0.651 | 0.130 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.670 | 1.277 | 0.112 | 0.263 |
| m_dense/H/medium | 480 | 120 | 1.036 | 1.290 | 0.243 | 0.347 |
| m_dense/H/long | 720 | 90 | 1.044 | 1.189 | 0.231 | 0.344 |
| m_dense/D/short | 30 | 90 | 1.008 | 1.242 | 0.126 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.692 | 0.685 | 0.127 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.380 | 1.435 | 0.308 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.566 | 1.730 | 0.371 | 0.548 |
| ett1/H/short | 48 | 35 | 1.291 | 1.422 | 0.279 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.546 | 1.582 | 0.371 | 0.501 |
| ett1/H/long | 720 | 21 | 1.555 | 1.553 | 0.390 | 0.513 |
| ett1/D/short | 30 | 21 | 1.743 | 1.760 | 0.304 | 0.423 |
| ett1/W/short | 8 | 14 | 1.482 | 1.375 | 0.310 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.847 | 0.953 | 0.067 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.179 | 1.213 | 0.140 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.191 | 1.379 | 0.139 | 0.209 |
| ett2/H/short | 48 | 35 | 0.739 | 0.789 | 0.064 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.101 | 2.249 | 0.211 | 0.283 |
| ett2/H/long | 720 | 21 | 2.138 | 2.153 | 0.219 | 0.282 |
| ett2/D/short | 30 | 21 | 2.731 | 2.846 | 0.170 | 0.227 |
| ett2/W/short | 8 | 14 | 1.506 | 1.350 | 0.168 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.465 | 1.374 | 0.056 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.749 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.896 | 0.998 | 0.066 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.694 | 0.883 | 0.047 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.073 | 1.281 | 0.086 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.176 | 1.249 | 0.109 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.322 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.552 | 0.809 | 0.320 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.052 | 1.225 | 0.694 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.295 | 1.507 | 0.487 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.340 | 1.472 | 0.491 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.524 | 0.825 | 0.514 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.140 | 1.244 | 0.737 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.025 | 1.166 | 0.721 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.402 | 1.406 | 0.610 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 1.655 | 0.874 | 0.016 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 1.153 | 0.843 | 0.013 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 3.143 | 1.003 | 0.028 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 1.109 | 0.869 | 0.015 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.978 | 0.880 | 0.014 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.993 | 0.969 | 0.027 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.168 | 1.276 | 0.074 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.870 | 1.572 | 0.549 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.397 | 1.854 | 0.753 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.497 | 1.676 | 0.290 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.551 | 1.529 | 0.281 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.457 | 1.280 | 0.228 | 0.825 |
