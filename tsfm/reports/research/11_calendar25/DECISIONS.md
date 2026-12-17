# Cycle 11 — decision log (in order, each written before the results it governs)

1. **2026-12-09 23:44 UTC — protocol fixed and launched.** PLAN.md committed in 7857d33 before
   any cycle-11 training. Priority hypothesis (pinball before asinh) not repeated: it is cycle-10
   arm C, audited as correct (`check_loss_space.log`) and stopped at its pilot. Single experiment:
   arm B (`configs/train_c10_cal25.yaml`, calendar_seasonal 0.10 → 0.25, CauKer 0.50 → 0.35),
   controls T0 / T1 of cycle 10 reused (same init, budget, schedule, evaluation, code). Gates
   (`scripts/gate_cycle11.py`, cycle-10 rules unchanged): pilot B0 dev MASE ≤ 0.7609 and WQL ≤
   0.6082; confirmation B1 dev MASE ≤ 0.7590; retention B test seed mean < 0.7717. VM
   `tsfm-c11-a` (L40S preemptible) created ~23:35 UTC; init checkpoints sha256-identical to local;
   pytest 253 passed; queue `scripts/cycle11.sh`.
2. **Pilot gate (seed 0, dev, c\* = 4096), applied by the queue (`runs/c11/gate.log`).** B0 0.7564 /
   WQL 0.6019 vs T0 0.7639 / 0.6082 → **pass** (−0.0075; paired 0.9901 [0.9808, 0.9975], 62/96).
3. **Confirmation (seed 1, dev).** B1 0.7567 vs T1 0.7620 → **pass** (−0.0053 ≥ 0.003; paired
   0.9930 [0.9896, 0.9963], 63/96; WQL 0.6042 vs 0.6077).
4. **Retention (test, both seeds, first use of the test split for B).** B 0.7660 / 0.7683 (mean
   0.7671) vs T 0.7702 / 0.7731 (mean 0.7717) → **retained** (−0.0046). WQL 0.5352 / 0.5381 vs
   0.5383 / 0.5407. No other decision was taken on test; no calibration factor was fitted.
5. **2026-12-10 — consequence.** Arm B (`configs/train_c10_cal25.yaml`, continuation from ctx2 long)
   replaces T / ctx2 as the reference for the next cycle: `runs/c11/c11_B_s{0,1}/last.pt`, evaluated
   at max context 4096. Mechanism check (descriptive): the gain is larger on intraday configs (dev
   paired 0.987 / 0.992 vs 0.998 / 0.996 on the others) but comes mostly from 10S (bizitobs), not
   from 5T / 10T where the gap to the target is largest (5T dev 0.996 / 0.990, 10T 0.993 / 0.995).
   The motivating hypothesis is therefore only partly supported (see verdict.md).
