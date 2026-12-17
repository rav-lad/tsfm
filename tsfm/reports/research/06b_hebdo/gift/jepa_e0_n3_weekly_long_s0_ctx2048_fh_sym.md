# GIFT-Eval — jepa_e0_n3_weekly_long_s0_ctx2048_fh_sym

Geometric mean over configs of MASE / Seasonal-Naive MASE (lower is better; < 1 beats seasonal naive).

| model | all | short | medium | long |
|---|---:|---:|---:|---:|
| **jepa_e0_n3_weekly_long_s0_ctx2048_fh_sym** | 0.792 | 0.762 | 0.809 | 0.857 |
| Seasonal_Naive (official) | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive (official) | 1.270 | 1.143 | 1.463 | 1.453 |
| chronos_bolt_small (official) | 0.822 | 0.742 | 0.920 | 0.962 |
| Timestral-5M (official) | 0.705 | 0.673 | 0.737 | 0.759 |
| Timestral-28M (official) | 0.678 | 0.652 | 0.701 | 0.725 |

| config | pl | MASE ours | Seasonal Naive | Timestral-5M | chronos_bolt_small |
|---|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 3.686 | 3.966 | 3.455 | 3.687 |
| m4_quarterly/Q/short | 8 | 1.290 | 1.602 | 1.142 | 1.248 |
| m4_monthly/M/short | 18 | 0.991 | 1.260 | 0.906 | 0.954 |
| m4_weekly/W/short | 13 | 2.266 | 2.777 | 1.980 | 2.112 |
| m4_daily/D/short | 14 | 3.263 | 3.278 | 3.205 | 3.193 |
| m4_hourly/H/short | 48 | 1.183 | 1.193 | 0.780 | 0.866 |
| electricity/15T/short | 48 | 1.210 | 1.717 | 1.009 | 0.936 |
| electricity/15T/medium | 480 | 0.897 | 1.151 | 0.823 | 0.896 |
| electricity/15T/long | 720 | 0.952 | 1.164 | 0.870 | 0.953 |
| electricity/H/short | 48 | 1.131 | 1.358 | 0.912 | 0.914 |
| electricity/H/medium | 480 | 1.231 | 1.392 | 1.065 | 1.098 |
| electricity/H/long | 720 | 1.340 | 1.524 | 1.163 | 1.256 |
| electricity/D/short | 30 | 1.507 | 1.987 | 1.377 | 1.481 |
| electricity/W/short | 8 | 1.601 | 2.090 | 1.575 | 1.503 |
| solar/10T/short | 48 | 1.322 | 1.106 | 0.868 | 0.947 |
| solar/10T/medium | 480 | 0.961 | 0.927 | 0.790 | 1.065 |
| solar/10T/long | 720 | 0.961 | 0.871 | 0.861 | 1.188 |
| solar/H/short | 48 | 1.002 | 0.952 | 0.841 | 0.852 |
| solar/H/medium | 480 | 1.040 | 0.935 | 0.865 | 0.926 |
| solar/H/long | 720 | 1.123 | 1.071 | 0.910 | 0.957 |
| solar/D/short | 30 | 0.984 | 1.156 | 0.973 | 0.995 |
| solar/W/short | 8 | 1.486 | 1.470 | 1.346 | 0.991 |
| hospital/M/short | 12 | 0.775 | 0.921 | 0.743 | 0.801 |
| covid_deaths/D/short | 30 | 35.855 | 46.912 | 30.056 | 36.494 |
| us_births/D/short | 30 | 0.466 | 1.865 | 0.366 | 0.528 |
| us_births/M/short | 12 | 1.100 | 0.761 | 0.669 | 0.756 |
| us_births/W/short | 8 | 1.206 | 1.563 | 1.025 | 1.115 |
| saugeen/D/short | 30 | 3.127 | 3.413 | 2.797 | 2.956 |
| saugeen/M/short | 12 | 0.726 | 0.976 | 0.747 | 0.727 |
| saugeen/W/short | 8 | 1.285 | 1.991 | 1.224 | 1.243 |
| temperature_rain/D/short | 30 | 1.429 | 2.012 | 1.341 | 1.324 |
| kdd_cup_2018/H/short | 48 | 0.974 | 1.340 | 0.916 | 0.667 |
| kdd_cup_2018/H/medium | 480 | 1.065 | 1.429 | 1.042 | 0.857 |
| kdd_cup_2018/H/long | 720 | 1.032 | 1.336 | 1.002 | 0.925 |
| kdd_cup_2018/D/short | 30 | 1.172 | 1.497 | 1.202 | 1.192 |
| car_parts/M/short | 12 | 0.914 | 1.201 | 0.851 | 0.858 |
| restaurant/D/short | 30 | 0.737 | 1.006 | 0.694 | 0.700 |
| hierarchical_sales/D/short | 30 | 0.812 | 1.135 | 0.747 | 0.749 |
| hierarchical_sales/W/short | 8 | 0.732 | 1.025 | 0.729 | 0.733 |
| loop_seattle/5T/short | 48 | 0.643 | 0.762 | 0.557 | 0.631 |
| loop_seattle/5T/medium | 480 | 0.980 | 1.153 | 0.756 | 1.145 |
| loop_seattle/5T/long | 720 | 1.015 | 1.251 | 0.793 | 1.187 |
| loop_seattle/H/short | 48 | 0.910 | 1.293 | 0.841 | 0.915 |
| loop_seattle/H/medium | 480 | 0.949 | 1.481 | 0.917 | 1.101 |
| loop_seattle/H/long | 720 | 0.945 | 1.546 | 0.894 | 1.076 |
| loop_seattle/D/short | 30 | 0.917 | 1.732 | 0.887 | 0.919 |
| sz_taxi/15T/short | 48 | 0.554 | 0.764 | 0.544 | 0.550 |
| sz_taxi/15T/medium | 480 | 0.553 | 0.713 | 0.536 | 0.562 |
| sz_taxi/15T/long | 720 | 0.531 | 0.691 | 0.507 | 0.538 |
| sz_taxi/H/short | 48 | 0.591 | 0.738 | 0.565 | 0.567 |
| m_dense/H/short | 48 | 0.985 | 1.488 | 0.774 | 0.805 |
| m_dense/H/medium | 480 | 0.885 | 1.570 | 0.716 | 0.820 |
| m_dense/H/long | 720 | 0.889 | 1.478 | 0.734 | 0.913 |
| m_dense/D/short | 30 | 0.792 | 1.669 | 0.683 | 0.742 |
| ett1/15T/short | 48 | 0.725 | 0.934 | 0.656 | 0.704 |
| ett1/15T/medium | 480 | 1.060 | 1.188 | 0.989 | 1.107 |
| ett1/15T/long | 720 | 1.081 | 1.191 | 1.006 | 1.193 |
| ett1/H/short | 48 | 0.899 | 0.977 | 0.807 | 0.834 |
| ett1/H/medium | 480 | 1.354 | 1.568 | 1.299 | 1.370 |
| ett1/H/long | 720 | 1.441 | 1.479 | 1.427 | 1.442 |
| ett1/D/short | 30 | 1.704 | 1.778 | 1.728 | 1.704 |
| ett1/W/short | 8 | 1.728 | 1.769 | 1.448 | 1.705 |
| ett2/15T/short | 48 | 0.790 | 1.067 | 0.704 | 0.788 |
| ett2/15T/medium | 480 | 0.897 | 1.051 | 0.856 | 0.987 |
| ett2/15T/long | 720 | 0.941 | 1.013 | 0.890 | 0.991 |
| ett2/H/short | 48 | 0.775 | 0.923 | 0.726 | 0.744 |
| ett2/H/medium | 480 | 1.108 | 1.238 | 1.022 | 1.055 |
| ett2/H/long | 720 | 1.174 | 1.128 | 1.006 | 1.071 |
| ett2/D/short | 30 | 1.370 | 1.390 | 1.310 | 1.222 |
| ett2/W/short | 8 | 0.799 | 0.779 | 0.765 | 0.791 |
| jena_weather/10T/short | 48 | 0.302 | 0.743 | 0.258 | 0.320 |
| jena_weather/10T/medium | 480 | 0.621 | 0.716 | 0.554 | 0.646 |
| jena_weather/10T/long | 720 | 0.666 | 0.761 | 0.613 | 0.703 |
| jena_weather/H/short | 48 | 0.548 | 0.723 | 0.504 | 0.540 |
| jena_weather/H/medium | 480 | 0.893 | 0.889 | 0.782 | 0.721 |
| jena_weather/H/long | 720 | 1.167 | 1.268 | 0.830 | 1.060 |
| jena_weather/D/short | 30 | 1.351 | 1.573 | 1.044 | 1.028 |
| bitbrains_fast_storage/5T/short | 48 | 0.790 | 1.136 | 0.676 | 0.778 |
| bitbrains_fast_storage/5T/medium | 480 | 1.158 | 1.220 | 0.964 | 1.063 |
| bitbrains_fast_storage/5T/long | 720 | 1.053 | 1.137 | 0.895 | 0.962 |
| bitbrains_fast_storage/H/short | 48 | 1.240 | 1.299 | 0.945 | 1.080 |
| bitbrains_rnd/5T/short | 48 | 1.793 | 1.971 | 1.628 | 1.720 |
| bitbrains_rnd/5T/medium | 480 | 4.557 | 4.542 | 4.373 | 4.474 |
| bitbrains_rnd/5T/long | 720 | 3.526 | 3.501 | 3.306 | 3.413 |
| bitbrains_rnd/H/short | 48 | 6.066 | 6.037 | 5.831 | 5.880 |
| bizitobs_application/10S/short | 60 | 1.315 | 2.242 | 1.151 | 5.407 |
| bizitobs_application/10S/medium | 600 | 2.265 | 2.691 | 2.882 | 9.147 |
| bizitobs_application/10S/long | 900 | 3.469 | 3.206 | 3.716 | 9.648 |
| bizitobs_service/10S/short | 60 | 0.889 | 1.225 | 0.749 | 2.896 |
| bizitobs_service/10S/medium | 600 | 1.172 | 1.321 | 1.317 | 4.641 |
| bizitobs_service/10S/long | 900 | 1.539 | 1.367 | 1.632 | 4.847 |
| bizitobs_l2c/5T/short | 48 | 0.280 | 0.986 | 0.233 | 0.272 |
| bizitobs_l2c/5T/medium | 480 | 0.779 | 1.244 | 0.537 | 0.920 |
| bizitobs_l2c/5T/long | 720 | 1.152 | 1.454 | 0.603 | 1.357 |
| bizitobs_l2c/H/short | 48 | 0.517 | 1.214 | 0.402 | 0.485 |
| bizitobs_l2c/H/medium | 480 | 0.554 | 1.510 | 0.522 | 0.570 |
| bizitobs_l2c/H/long | 720 | 0.609 | 1.426 | 0.638 | 0.612 |
