# Cycle 14 — decisions

1. **2026-12-11 — plan committed before any evaluation (e02bc0f).**
   - Rules c1024, c8192, a1024_4096 and a1024_4096_8192, against B at 4096; level-wise quantile
     averages in the original scale.
   - Gates use the exact B values. Selection: lowest MASE, then WQL, then passes, then time.
   - The cost probe on 12 dev configs (local CPU) served only the estimate.
   - 24 VM min authorized.
2. **Pilot (13:15 UTC, B0 dev): no rule passes → B kept, experiment ended.**
   - Rule scores: c1024 0.778975 / 0.621141; c8192 0.756882 / 0.603224; a1024_4096 0.760885 / 0.605978;
     a1024_4096_8192 0.757013 / 0.603018. Thresholds: ≤ 0.753375 / ≤ 0.601883.
   - B0 at 4096, rerun, is identical to the record.
   - Cost 0.213 L40S-h; cumulative 4.792 of 4.979.
