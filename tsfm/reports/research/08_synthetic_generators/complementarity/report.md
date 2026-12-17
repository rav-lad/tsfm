# Complementarity analysis (post hoc; GIFT dev contexts; nothing is tuned on it)

13499 synthetic series (1500 per set, context 256), 2150 GIFT dev contexts from 86 configs with ≥ 256 history points (short M / Q / A configs excluded).

## 1. Distance from GIFT dev contexts to the nearest synthetic series (normal-score feature space)

| set | median NN distance | share of GIFT contexts nearest to this set (baseline vs CauKer only) |
|---|---:|---:|
| baseline | 1.45 | 62% |
| cauker | 1.56 | 38% |
| cauker_noscm | 1.87 |  |
| cauker_ks | 2.07 |  |
| cauker_nomean | 1.54 |  |
| cauker_nocomp | 1.67 |  |
| cauker_linear | 1.89 |  |
| g3_gp | 1.89 |  |
| tafsut | 1.20 |  |
| mix_e4 | 1.33 |  |

## 2. Does the coverage added by CauKer predict where E4 gains?

Per config (n = 86): Spearman(coverage gain, log MASE E0/E4) = **0.08** (p = 0.481); Spearman(share of contexts nearer to CauKer than to baseline, gain) = **-0.05** (p = 0.653).

- configs mostly nearer to CauKer (n = 40): E4 / E0 = 0.969
- configs mostly nearer to baseline (n = 46): E4 / E0 = 0.944

## 3. rel. MASE ratio vs E0 by GIFT context characteristic (terciles over configs, dev)

| characteristic | tercile | n | e1 | e2 | e3 | e4 | e5 | e6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| seasonal_strength | low (≤ 0.00) | 39 | 1.194 | 1.062 | 0.981 | 0.961 | 1.014 | 1.003 |
| seasonal_strength | mid (≤ 0.25) | 18 | 1.028 | 1.024 | 0.993 | 0.980 | 0.992 | 0.975 |
| seasonal_strength | high (≤ inf) | 29 | 1.358 | 0.942 | 1.027 | 0.934 | 0.973 | 0.954 |
| trend_strength | low (≤ 0.42) | 29 | 1.196 | 0.975 | 0.999 | 0.956 | 0.975 | 0.961 |
| trend_strength | mid (≤ 0.86) | 28 | 1.175 | 0.963 | 1.027 | 0.959 | 0.992 | 0.977 |
| trend_strength | high (≤ inf) | 29 | 1.254 | 1.103 | 0.973 | 0.951 | 1.018 | 1.003 |
| acf1 | low (≤ 0.80) | 29 | 1.136 | 0.997 | 1.020 | 0.967 | 0.988 | 0.975 |
| acf1 | mid (≤ 0.93) | 28 | 1.229 | 0.977 | 1.013 | 0.953 | 1.006 | 0.973 |
| acf1 | high (≤ inf) | 29 | 1.265 | 1.063 | 0.965 | 0.946 | 0.992 | 0.994 |
| spectral_entropy | low (≤ 0.46) | 29 | 1.305 | 1.050 | 0.962 | 0.931 | 0.972 | 0.977 |
| spectral_entropy | mid (≤ 0.62) | 28 | 1.227 | 0.993 | 1.031 | 0.975 | 1.017 | 0.986 |
| spectral_entropy | high (≤ inf) | 29 | 1.103 | 0.994 | 1.006 | 0.962 | 0.997 | 0.979 |
| nonlinearity | low (≤ 0.06) | 29 | 1.104 | 1.024 | 0.987 | 0.975 | 1.016 | 1.000 |
| nonlinearity | mid (≤ 0.09) | 28 | 1.135 | 1.016 | 0.980 | 0.962 | 0.981 | 0.982 |
| nonlinearity | high (≤ inf) | 29 | 1.405 | 0.998 | 1.030 | 0.930 | 0.988 | 0.960 |

## 4. What do the GIFT contexts that CauKer covers better look like? (medians)

| feature | nearer to CauKer | nearer to baseline | baseline synthetic | CauKer synthetic |
|---|---:|---:|---:|---:|
| acf1 | 0.843 | 0.917 | 0.870 | 0.615 |
| acf10 | 2.028 | 4.115 | 3.237 | 1.690 |
| pacf2_5 | 0.129 | 0.098 | 0.106 | 0.199 |
| spectral_entropy | 0.600 | 0.505 | 0.472 | 0.557 |
| trend_strength | 0.405 | 0.806 | 0.619 | 0.447 |
| seasonal_strength | 0.266 | 0.000 | 0.008 | 0.220 |
| zero_frac | 0.000 | 0.000 | 0.000 | 0.000 |
| repeat_frac | 0.073 | 0.031 | 0.000 | 0.000 |
| diff_kurtosis | 2.045 | 2.051 | 0.310 | -0.042 |
| arch_acf1 | 0.266 | 0.157 | 0.140 | 0.228 |
| jump_ratio | 2.685 | 2.131 | 1.508 | 1.439 |
| var_break | 0.198 | 0.193 | 0.096 | 0.099 |
| nonlinearity | 0.108 | 0.068 | 0.038 | 0.092 |
