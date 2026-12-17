# Cycle 15 — decisions

1. **Coverage counted only from the records themselves** (2026-12-11). Channels of one arrow record
   (multivariate target) and its past_feat_dynamic_real count. Rows of panels are separate systems
   and are not grouped. kdd_cup_2018 and temperature_rain cannot be grouped because the station key is
   absent. Result: 47 / 97 configs (48.5 %), 9 datasets.
2. **Feasibility: favourable for a CPU prototype, with a small expected gain.** On the dev probe,
   aligned auxiliaries beat the shifted control (0.871), but usable gain with a simple learner is about
   1 % (select / own 0.988; 11 configs better, 5 worse).
3. **Single variant: fusion on frozen B.** One cross-attention block, zero-initialized output; 442,944
   trainable parameters, 4,690,848 in total. B is reproduced exactly without auxiliary input, there is
   no future access, and the limit is at most 8 channels × 1024 points.
4. **Synthetic verdict: receives, does not learn to use.**
   - `info` 0.985, `shuffled` 0.997, `indep` 1.004, `none` = B.
   - The gain is not concentrated on the informed steps (0.986 vs 0.984), while the information
     ceiling is 29 % (ridge) on those steps.
   - The lr 3e-3 diagnostic is worse.
5. **No campaign plan, no GIFT evaluation.** Step 4 required a convincing prototype. Recommendation:
   abandon this variant. Reopening the track would need a different design (raw auxiliary values, a
   trainable predictor) and a new authorization.
