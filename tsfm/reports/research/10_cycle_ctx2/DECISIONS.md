# Cycle 10 — decision log (in order, each written before the results it governs)

1. **2026-12-09 18:35 UTC — inference context rule (step 2, dev).** Seed means of dev rel. MASE:
   2048 0.7665, 4096 0.7632, 8192 0.7643. 4096 beats 2048 by 0.0033 on the mean, 0.0038 (s0) and
   0.0028 (s1) per seed (≥ 0.002) → **c\* = 4096** for every step 3 evaluation. Per PLAN.md, c\* > 2048
   selects arm **A** (long-context share 30 % → 60 %) as the second variant, with C.
   Test scores of all three caps are reported but were not used.
2. Pilot gate and seed-1 confirmation run on the VM by `scripts/cycle10_step3.sh` /
   `scripts/gate_cycle10.py` (rule of PLAN.md, applied mechanically; output in `runs/c10/gate.log`).
3. **2026-12-09 ~19:40 UTC — pilot gate (seed 0, dev, c\* = 4096)** (`runs/c10/gate.log`, mechanical):
   T0 0.7639 / WQL 0.6082. C 0.7667 / 0.6113 → not promising (paired ratio vs T0 1.0037
   [1.0013, 1.0064]). A 0.7560 / 0.6045 → promising (−0.0079; paired 0.9896 [0.9827, 0.9955],
   61/96 configs). → A goes to seed-1 confirmation.
4. **2026-12-10 — confirmation (seed 1) → no variant retained.** A1 dev 0.7617 vs T1 0.7620
   (−0.0003, rule requires ≤ T1 − 0.003; paired 0.9995 [0.9938, 1.0056]). The first condition fails,
   so A is **not retained**, whatever the test result. Test, reported only: T 0.7702 / 0.7731
   (mean 0.7717), A 0.7664 / 0.7730 (mean 0.7697); A's test gain is seed 0 only (s1 paired 0.9998
   [0.9955, 1.0046]); long term A 0.820 / 0.824 vs T 0.832 / 0.831. Calibration on test is unchanged
   between arms (10-90 coverage 0.818-0.823 vs nominal 0.80, slightly too wide). Cycle 10 reports a
   negative result for C and A; the continuation itself (T vs ctx2 at c\* = 4096) is neutral too
   (dev 0.7639 / 0.7620 vs 0.7643 / 0.7621).
