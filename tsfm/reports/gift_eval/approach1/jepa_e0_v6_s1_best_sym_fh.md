# GIFT-Eval — jepa_e0_v6_s1_best_sym_fh

Geometric mean over configs of MASE / Seasonal-Naive MASE (lower is better; < 1 beats seasonal naive).

| model | all | short | medium | long |
|---|---:|---:|---:|---:|
| **jepa_e0_v6_s1_best_sym_fh** | 1.019 | 0.971 | 1.079 | 1.090 |
| Seasonal_Naive (official) | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive (official) | 1.270 | 1.143 | 1.463 | 1.453 |
| chronos_bolt_small (official) | 0.822 | 0.742 | 0.920 | 0.962 |
| Timestral-5M (official) | 0.705 | 0.673 | 0.737 | 0.759 |
| Timestral-28M (official) | 0.678 | 0.652 | 0.701 | 0.725 |

| config | pl | MASE ours | Seasonal Naive | Timestral-5M | chronos_bolt_small |
|---|---:|---:|---:|---:|---:|
| m4_yearly/A/short | 6 | 5.168 | 3.966 | 3.455 | 3.687 |
| m4_quarterly/Q/short | 8 | 1.532 | 1.602 | 1.142 | 1.248 |
| m4_monthly/M/short | 18 | 1.168 | 1.260 | 0.906 | 0.954 |
| m4_weekly/W/short | 13 | 2.703 | 2.777 | 1.980 | 2.112 |
| m4_daily/D/short | 14 | 3.386 | 3.278 | 3.205 | 3.193 |
| m4_hourly/H/short | 48 | 3.447 | 1.193 | 0.780 | 0.866 |
| electricity/15T/short | 48 | 1.485 | 1.717 | 1.009 | 0.936 |
| electricity/15T/medium | 480 | 1.248 | 1.151 | 0.823 | 0.896 |
| electricity/15T/long | 720 | 1.310 | 1.164 | 0.870 | 0.953 |
| electricity/H/short | 48 | 1.658 | 1.358 | 0.912 | 0.914 |
| electricity/H/medium | 480 | 1.691 | 1.392 | 1.065 | 1.098 |
| electricity/H/long | 720 | 1.775 | 1.524 | 1.163 | 1.256 |
| electricity/D/short | 30 | 1.881 | 1.987 | 1.377 | 1.481 |
| electricity/W/short | 8 | 1.931 | 2.090 | 1.575 | 1.503 |
| solar/10T/short | 48 | 1.385 | 1.106 | 0.868 | 0.947 |
| solar/10T/medium | 480 | 1.657 | 0.927 | 0.790 | 1.065 |
| solar/10T/long | 720 | 1.736 | 0.871 | 0.861 | 1.188 |
| solar/H/short | 48 | 1.625 | 0.952 | 0.841 | 0.852 |
| solar/H/medium | 480 | 1.653 | 0.935 | 0.865 | 0.926 |
| solar/H/long | 720 | 1.666 | 1.071 | 0.910 | 0.957 |
| solar/D/short | 30 | 1.226 | 1.156 | 0.973 | 0.995 |
| solar/W/short | 8 | 1.485 | 1.470 | 1.346 | 0.991 |
| hospital/M/short | 12 | 0.841 | 0.921 | 0.743 | 0.801 |
| covid_deaths/D/short | 30 | 48.940 | 46.912 | 30.056 | 36.494 |
| us_births/D/short | 30 | 1.589 | 1.865 | 0.366 | 0.528 |
| us_births/M/short | 12 | 1.492 | 0.761 | 0.669 | 0.756 |
| us_births/W/short | 8 | 1.547 | 1.563 | 1.025 | 1.115 |
| saugeen/D/short | 30 | 3.268 | 3.413 | 2.797 | 2.956 |
| saugeen/M/short | 12 | 1.033 | 0.976 | 0.747 | 0.727 |
| saugeen/W/short | 8 | 1.526 | 1.991 | 1.224 | 1.243 |
| temperature_rain/D/short | 30 | 1.631 | 2.012 | 1.341 | 1.324 |
| kdd_cup_2018/H/short | 48 | 1.022 | 1.340 | 0.916 | 0.667 |
| kdd_cup_2018/H/medium | 480 | 1.118 | 1.429 | 1.042 | 0.857 |
| kdd_cup_2018/H/long | 720 | 1.051 | 1.336 | 1.002 | 0.925 |
| kdd_cup_2018/D/short | 30 | 1.222 | 1.497 | 1.202 | 1.192 |
| car_parts/M/short | 12 | 1.005 | 1.201 | 0.851 | 0.858 |
| restaurant/D/short | 30 | 0.832 | 1.006 | 0.694 | 0.700 |
| hierarchical_sales/D/short | 30 | 0.863 | 1.135 | 0.747 | 0.749 |
| hierarchical_sales/W/short | 8 | 0.835 | 1.025 | 0.729 | 0.733 |
| loop_seattle/5T/short | 48 | 0.743 | 0.762 | 0.557 | 0.631 |
| loop_seattle/5T/medium | 480 | 1.132 | 1.153 | 0.756 | 1.145 |
| loop_seattle/5T/long | 720 | 1.137 | 1.251 | 0.793 | 1.187 |
| loop_seattle/H/short | 48 | 1.205 | 1.293 | 0.841 | 0.915 |
| loop_seattle/H/medium | 480 | 1.207 | 1.481 | 0.917 | 1.101 |
| loop_seattle/H/long | 720 | 1.254 | 1.546 | 0.894 | 1.076 |
| loop_seattle/D/short | 30 | 1.241 | 1.732 | 0.887 | 0.919 |
| sz_taxi/15T/short | 48 | 0.581 | 0.764 | 0.544 | 0.550 |
| sz_taxi/15T/medium | 480 | 0.559 | 0.713 | 0.536 | 0.562 |
| sz_taxi/15T/long | 720 | 0.535 | 0.691 | 0.507 | 0.538 |
| sz_taxi/H/short | 48 | 0.693 | 0.738 | 0.565 | 0.567 |
| m_dense/H/short | 48 | 1.387 | 1.488 | 0.774 | 0.805 |
| m_dense/H/medium | 480 | 1.316 | 1.570 | 0.716 | 0.820 |
| m_dense/H/long | 720 | 1.377 | 1.478 | 0.734 | 0.913 |
| m_dense/D/short | 30 | 1.318 | 1.669 | 0.683 | 0.742 |
| ett1/15T/short | 48 | 1.043 | 0.934 | 0.656 | 0.704 |
| ett1/15T/medium | 480 | 1.170 | 1.188 | 0.989 | 1.107 |
| ett1/15T/long | 720 | 1.174 | 1.191 | 1.006 | 1.193 |
| ett1/H/short | 48 | 1.220 | 0.977 | 0.807 | 0.834 |
| ett1/H/medium | 480 | 1.564 | 1.568 | 1.299 | 1.370 |
| ett1/H/long | 720 | 1.619 | 1.479 | 1.427 | 1.442 |
| ett1/D/short | 30 | 1.753 | 1.778 | 1.728 | 1.704 |
| ett1/W/short | 8 | 1.538 | 1.769 | 1.448 | 1.705 |
| ett2/15T/short | 48 | 0.978 | 1.067 | 0.704 | 0.788 |
| ett2/15T/medium | 480 | 0.968 | 1.051 | 0.856 | 0.987 |
| ett2/15T/long | 720 | 0.996 | 1.013 | 0.890 | 0.991 |
| ett2/H/short | 48 | 0.889 | 0.923 | 0.726 | 0.744 |
| ett2/H/medium | 480 | 1.141 | 1.238 | 1.022 | 1.055 |
| ett2/H/long | 720 | 1.183 | 1.128 | 1.006 | 1.071 |
| ett2/D/short | 30 | 1.490 | 1.390 | 1.310 | 1.222 |
| ett2/W/short | 8 | 0.692 | 0.779 | 0.765 | 0.791 |
| jena_weather/10T/short | 48 | 0.369 | 0.743 | 0.258 | 0.320 |
| jena_weather/10T/medium | 480 | 0.677 | 0.716 | 0.554 | 0.646 |
| jena_weather/10T/long | 720 | 0.683 | 0.761 | 0.613 | 0.703 |
| jena_weather/H/short | 48 | 0.624 | 0.723 | 0.504 | 0.540 |
| jena_weather/H/medium | 480 | 0.948 | 0.889 | 0.782 | 0.721 |
| jena_weather/H/long | 720 | 1.158 | 1.268 | 0.830 | 1.060 |
| jena_weather/D/short | 30 | 1.534 | 1.573 | 1.044 | 1.028 |
| bitbrains_fast_storage/5T/short | 48 | 1.038 | 1.136 | 0.676 | 0.778 |
| bitbrains_fast_storage/5T/medium | 480 | 1.228 | 1.220 | 0.964 | 1.063 |
| bitbrains_fast_storage/5T/long | 720 | 1.149 | 1.137 | 0.895 | 0.962 |
| bitbrains_fast_storage/H/short | 48 | 1.436 | 1.299 | 0.945 | 1.080 |
| bitbrains_rnd/5T/short | 48 | 2.024 | 1.971 | 1.628 | 1.720 |
| bitbrains_rnd/5T/medium | 480 | 4.797 | 4.542 | 4.373 | 4.474 |
| bitbrains_rnd/5T/long | 720 | 3.737 | 3.501 | 3.306 | 3.413 |
| bitbrains_rnd/H/short | 48 | 6.170 | 6.037 | 5.831 | 5.880 |
| bizitobs_application/10S/short | 60 | 4.039 | 2.242 | 1.151 | 5.407 |
| bizitobs_application/10S/medium | 600 | 7.124 | 2.691 | 2.882 | 9.147 |
| bizitobs_application/10S/long | 900 | 7.556 | 3.206 | 3.716 | 9.648 |
| bizitobs_service/10S/short | 60 | 2.215 | 1.225 | 0.749 | 2.896 |
| bizitobs_service/10S/medium | 600 | 3.685 | 1.321 | 1.317 | 4.641 |
| bizitobs_service/10S/long | 900 | 3.727 | 1.367 | 1.632 | 4.847 |
| bizitobs_l2c/5T/short | 48 | 0.298 | 0.986 | 0.233 | 0.272 |
| bizitobs_l2c/5T/medium | 480 | 0.861 | 1.244 | 0.537 | 0.920 |
| bizitobs_l2c/5T/long | 720 | 1.211 | 1.454 | 0.603 | 1.357 |
| bizitobs_l2c/H/short | 48 | 0.864 | 1.214 | 0.402 | 0.485 |
| bizitobs_l2c/H/medium | 480 | 0.951 | 1.510 | 0.522 | 0.570 |
| bizitobs_l2c/H/long | 720 | 0.972 | 1.426 | 0.638 | 0.612 |
