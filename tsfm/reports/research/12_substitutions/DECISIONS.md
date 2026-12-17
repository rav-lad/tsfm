# Cycle 12 — decision log (in order, each written before the results it governs)

1. **2026-12-10 — CPU checks before GPU.** Mixes D / E written (`configs/train_c12_{D,E}.yaml`,
   others scaled by 25/40 and 55/40); sampler probabilities and realized family shares checked
   on 1,000,000 training ids (`mix_check.log`, all arms as specified). T / B reusable without
   retraining (`compat.log`: same init, budget, optimizer / schedule procedure, code, evaluation).
   GluonTS re-scoring of the saved B / T test forecasts started (`validate_gluonts.py preds-multi`).
2. **Budget, exact (Nebius audit, `budget_ledger.md`).** Cycles 10 + 11 = 3.175 L40S-h → 49.5 min
   left; full path ≈ 52 min does not fit → test of a confirmed variant guarded by the deadline
   (PLAN.md §6). User then accepted a slight overrun ("c'est pas grave si ça tient pas"): VM
   deadline creation + 60 min; rules unchanged.
3. **Launch without the full GluonTS pass (user decision).** The pass was stopped twice by the
   host's memory guard after 8 / 97 configs (no divergence: MASE ≤ 5.5e-9, WQL ≤ 4.1e-8, same
   Seasonal-Naive denominator). User: "vas-y lance la VM sans attendre". PLAN.md committed in
   671961b before the VM was created (14:16:58 UTC).
4. **Pilot gate (seed 0, dev, applied by the queue, `runs/c12/gate.log`).** D0 0.7564 / WQL 0.6020,
   E0 0.7621 / 0.6066 vs rule ≤ 0.7534 and ≤ 0.6019 → **no promising variant → B kept, cycle
   ended** (no seed-1 run, no test). VM deleted 14:45:22 UTC after sha256-verified pull; cost
   0.473 L40S-h, cumulative 3.648 L40S-h (the overrun was not used).
5. **Consequence.** Reference unchanged: B (`configs/train_c10_cal25.yaml`,
   `runs/c11/c11_B_s{0,1}/last.pt`, context 4096, test 0.7660 / 0.7683, mean 0.7671).
   Exploratory (seed 0 only): the gain of B over T comes from raising calendar 10 → 25 %
   (D/T 0.990, B/E 0.9925), not from lowering CauKer (E/T 0.998, B/D 1.000); see verdict.md.
