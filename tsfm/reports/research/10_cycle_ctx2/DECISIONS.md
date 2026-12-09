# Cycle 10 — decision log (in order, each written before the results it governs)

1. **2026-12-09 18:35 UTC — inference context rule (step 2, dev).** Seed means of dev rel. MASE:
   2048 0.7665, 4096 0.7632, 8192 0.7643. 4096 beats 2048 by 0.0033 on the mean, 0.0038 (s0) and
   0.0028 (s1) per seed (≥ 0.002) → **c\* = 4096** for every step 3 evaluation. Per PLAN.md, c\* > 2048
   selects arm **A** (long-context share 30 % → 60 %) as the second variant, with C.
   Test scores of all three caps are reported but were not used.
2. Pilot gate and seed-1 confirmation run on the VM by `scripts/cycle10_step3.sh` /
   `scripts/gate_cycle10.py` (rule of PLAN.md, applied mechanically; output in `runs/c10/gate.log`).
