# GIFT-Eval dev split — c_e4_s0_long_dev

Windows just before each config's test region (no test label is used). Geometric mean of
metric / Seasonal-Naive metric on the same windows (number of configs in brackets).

| metric | all | short | medium | long |
|---|---:|---:|---:|---:|
| rel. MASE | 0.774 (96) | 0.730 (54) | 0.806 (21) | 0.862 (21) |
| rel. WQL | 0.622 (96) | 0.583 (54) | 0.654 (21) | 0.698 (21) |

| config | pl | n | MASE | snaive MASE | WQL | snaive WQL |
|---|---:|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 7285 | 3.615 | 5.145 | 0.104 | 0.162 |
| m4_quarterly/Q/short | 8 | 20851 | 1.292 | 1.593 | 0.083 | 0.121 |
| m4_monthly/M/short | 18 | 47987 | 0.959 | 1.238 | 0.091 | 0.140 |
| m4_weekly/W/short | 13 | 359 | 2.504 | 2.898 | 0.047 | 0.066 |
| m4_daily/D/short | 14 | 4227 | 3.293 | 3.221 | 0.021 | 0.026 |
| m4_hourly/H/short | 48 | 414 | 1.054 | 1.228 | 0.046 | 0.044 |
| electricity/15T/short | 48 | 1850 | 0.758 | 1.050 | 0.053 | 0.085 |
| electricity/15T/medium | 480 | 1850 | 0.915 | 1.140 | 0.071 | 0.102 |
| electricity/15T/long | 720 | 1850 | 1.009 | 1.206 | 0.078 | 0.104 |
| electricity/H/short | 48 | 1850 | 0.748 | 0.884 | 0.062 | 0.088 |
| electricity/H/medium | 480 | 1850 | 1.064 | 1.479 | 0.090 | 0.145 |
| electricity/H/long | 720 | 1850 | 1.174 | 1.333 | 0.091 | 0.115 |
| electricity/D/short | 30 | 1850 | 1.403 | 1.673 | 0.059 | 0.087 |
| electricity/W/short | 8 | 1110 | 1.254 | 1.264 | 0.055 | 0.076 |
| solar/10T/short | 48 | 685 | 0.793 | 0.909 | 0.812 | 1.129 |
| solar/10T/medium | 480 | 685 | 1.262 | 1.039 | 0.462 | 0.474 |
| solar/10T/long | 720 | 685 | 1.453 | 1.575 | 0.500 | 0.691 |
| solar/H/short | 48 | 685 | 1.105 | 0.931 | 0.376 | 0.400 |
| solar/H/medium | 480 | 274 | 1.190 | 1.247 | 0.431 | 0.534 |
| solar/H/long | 720 | 274 | 1.012 | 1.008 | 0.318 | 0.365 |
| solar/D/short | 30 | 274 | 0.988 | 1.030 | 0.223 | 0.299 |
| solar/W/short | 8 | 137 | 0.947 | 0.995 | 0.108 | 0.147 |
| hospital/M/short | 12 | 767 | 0.816 | 0.933 | 0.062 | 0.073 |
| covid_deaths/D/short | 30 | 266 | 37.986 | 50.555 | 0.054 | 0.133 |
| us_births/D/short | 30 | 5 | 0.385 | 1.856 | 0.021 | 0.122 |
| us_births/M/short | 12 | 2 | 0.920 | 0.543 | 0.021 | 0.016 |
| us_births/W/short | 8 | 5 | 0.924 | 1.510 | 0.011 | 0.023 |
| saugeen/D/short | 30 | 5 | 3.607 | 5.270 | 0.331 | 0.591 |
| saugeen/M/short | 12 | 5 | 0.583 | 0.771 | 0.259 | 0.448 |
| saugeen/W/short | 8 | 5 | 1.469 | 1.662 | 0.367 | 0.498 |
| temperature_rain/D/short | 30 | 96216 | 1.528 | 2.025 | 0.550 | 0.909 |
| kdd_cup_2018/H/short | 48 | 1350 | 0.896 | 1.116 | 0.420 | 0.709 |
| kdd_cup_2018/H/medium | 480 | 540 | 0.897 | 1.128 | 0.453 | 0.720 |
| kdd_cup_2018/H/long | 720 | 540 | 0.866 | 1.038 | 0.471 | 0.740 |
| kdd_cup_2018/D/short | 30 | 540 | 0.995 | 1.362 | 0.383 | 0.693 |
| restaurant/D/short | 30 | 800 | 0.738 | 1.000 | 0.281 | 0.486 |
| hierarchical_sales/D/short | 30 | 590 | 0.796 | 1.237 | 0.578 | 1.082 |
| hierarchical_sales/W/short | 8 | 354 | 0.782 | 1.113 | 0.387 | 0.627 |
| loop_seattle/5T/short | 48 | 1615 | 0.587 | 0.954 | 0.050 | 0.102 |
| loop_seattle/5T/medium | 480 | 1615 | 0.924 | 1.217 | 0.083 | 0.133 |
| loop_seattle/5T/long | 720 | 1615 | 1.091 | 1.271 | 0.099 | 0.145 |
| loop_seattle/H/short | 48 | 1615 | 0.842 | 1.759 | 0.058 | 0.153 |
| loop_seattle/H/medium | 480 | 646 | 0.814 | 1.454 | 0.057 | 0.127 |
| loop_seattle/H/long | 720 | 646 | 0.772 | 1.174 | 0.054 | 0.100 |
| loop_seattle/D/short | 30 | 646 | 0.600 | 1.143 | 0.029 | 0.070 |
| sz_taxi/15T/short | 48 | 780 | 0.501 | 0.682 | 0.187 | 0.323 |
| sz_taxi/15T/medium | 480 | 156 | 0.481 | 0.647 | 0.195 | 0.325 |
| sz_taxi/15T/long | 720 | 156 | 0.505 | 0.608 | 0.224 | 0.327 |
| sz_taxi/H/short | 48 | 312 | 0.500 | 0.651 | 0.127 | 0.208 |
| m_dense/H/short | 48 | 150 | 0.620 | 1.277 | 0.101 | 0.263 |
| m_dense/H/medium | 480 | 120 | 0.901 | 1.290 | 0.215 | 0.347 |
| m_dense/H/long | 720 | 90 | 0.908 | 1.189 | 0.210 | 0.344 |
| m_dense/D/short | 30 | 90 | 0.834 | 1.242 | 0.104 | 0.205 |
| ett1/15T/short | 48 | 35 | 0.619 | 0.685 | 0.120 | 0.155 |
| ett1/15T/medium | 480 | 35 | 1.274 | 1.435 | 0.280 | 0.385 |
| ett1/15T/long | 720 | 35 | 1.494 | 1.730 | 0.351 | 0.548 |
| ett1/H/short | 48 | 35 | 1.150 | 1.422 | 0.241 | 0.398 |
| ett1/H/medium | 480 | 28 | 1.483 | 1.582 | 0.359 | 0.501 |
| ett1/H/long | 720 | 21 | 1.513 | 1.553 | 0.380 | 0.513 |
| ett1/D/short | 30 | 21 | 1.559 | 1.760 | 0.302 | 0.423 |
| ett1/W/short | 8 | 14 | 1.304 | 1.375 | 0.280 | 0.386 |
| ett2/15T/short | 48 | 35 | 0.804 | 0.953 | 0.065 | 0.095 |
| ett2/15T/medium | 480 | 35 | 1.124 | 1.213 | 0.133 | 0.183 |
| ett2/15T/long | 720 | 35 | 1.130 | 1.379 | 0.130 | 0.209 |
| ett2/H/short | 48 | 35 | 0.714 | 0.789 | 0.063 | 0.084 |
| ett2/H/medium | 480 | 28 | 2.141 | 2.249 | 0.216 | 0.283 |
| ett2/H/long | 720 | 21 | 2.174 | 2.153 | 0.219 | 0.282 |
| ett2/D/short | 30 | 21 | 2.710 | 2.846 | 0.167 | 0.227 |
| ett2/W/short | 8 | 14 | 1.448 | 1.350 | 0.161 | 0.201 |
| jena_weather/10T/short | 48 | 105 | 0.440 | 1.374 | 0.059 | 0.126 |
| jena_weather/10T/medium | 480 | 105 | 0.674 | 0.800 | 0.054 | 0.073 |
| jena_weather/10T/long | 720 | 105 | 0.889 | 0.998 | 0.067 | 0.096 |
| jena_weather/H/short | 48 | 105 | 0.603 | 0.883 | 0.042 | 0.063 |
| jena_weather/H/medium | 480 | 42 | 1.128 | 1.281 | 0.084 | 0.117 |
| jena_weather/H/long | 720 | 42 | 1.211 | 1.249 | 0.112 | 0.146 |
| jena_weather/D/short | 30 | 42 | 1.262 | 1.518 | 0.082 | 0.128 |
| bitbrains_fast_storage/5T/short | 48 | 12500 | 0.525 | 0.809 | 0.311 | 0.837 |
| bitbrains_fast_storage/5T/medium | 480 | 5000 | 1.060 | 1.225 | 0.631 | 0.911 |
| bitbrains_fast_storage/5T/long | 720 | 2500 | 1.307 | 1.507 | 0.475 | 0.751 |
| bitbrains_fast_storage/H/short | 48 | 5000 | 1.319 | 1.472 | 0.487 | 0.909 |
| bitbrains_rnd/5T/short | 48 | 5000 | 0.497 | 0.825 | 0.498 | 1.466 |
| bitbrains_rnd/5T/medium | 480 | 2000 | 1.101 | 1.244 | 0.727 | 1.020 |
| bitbrains_rnd/5T/long | 720 | 1000 | 1.014 | 1.166 | 0.750 | 0.869 |
| bitbrains_rnd/H/short | 48 | 2000 | 1.282 | 1.406 | 0.552 | 0.824 |
| bizitobs_application/10S/short | 60 | 10 | 0.978 | 0.874 | 0.012 | 0.015 |
| bizitobs_application/10S/medium | 600 | 4 | 0.919 | 0.843 | 0.012 | 0.015 |
| bizitobs_application/10S/long | 900 | 2 | 1.489 | 1.003 | 0.019 | 0.017 |
| bizitobs_service/10S/short | 60 | 210 | 0.857 | 0.869 | 0.013 | 0.016 |
| bizitobs_service/10S/medium | 600 | 84 | 0.850 | 0.880 | 0.013 | 0.016 |
| bizitobs_service/10S/long | 900 | 42 | 1.132 | 0.969 | 0.019 | 0.018 |
| bizitobs_l2c/5T/short | 48 | 35 | 0.151 | 1.276 | 0.066 | 0.729 |
| bizitobs_l2c/5T/medium | 480 | 35 | 0.910 | 1.572 | 0.573 | 1.205 |
| bizitobs_l2c/5T/long | 720 | 28 | 1.397 | 1.854 | 0.752 | 1.187 |
| bizitobs_l2c/H/short | 48 | 35 | 0.456 | 1.676 | 0.264 | 1.204 |
| bizitobs_l2c/H/medium | 480 | 7 | 0.559 | 1.529 | 0.272 | 1.000 |
| bizitobs_l2c/H/long | 720 | 7 | 0.466 | 1.280 | 0.241 | 0.825 |
