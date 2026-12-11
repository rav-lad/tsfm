# Cycle 14 — summary (2026-12-11): no inference-context rule passes the pilot, B kept

Plan, gates and selection rule: PLAN.md (committed in e02bc0f before any evaluation). Tables:
`results.md` / `results.json`. Gate log: `runs/c14/gate.log` (copied to `vm_logs/gate_c14.log`).

## 1. B at max context 4096 (reference: one model, one context)

| | rel. MASE dev | rel. WQL dev | forward passes | predictor time (L40S, 96 dev configs) | peak GPU memory |
|---|---:|---:|---:|---:|---:|
| B0 at 4096, recorded (c11) | 0.756375 | 0.601883 | 2 | 86 s | 1504 MiB |
| B0 at 4096, rerun on the VM | 0.756375 | 0.601883 | 2 | 86 s | 1504 MiB |

The rerun is identical to the record on every config (largest relative difference 0). Alignment holds, and
the combination path reproduces the scoring exactly.

## 2. Rules: several inference passes of the same model (pilot, B0, dev)

| rule | passes | rel. MASE | rel. WQL | gate (MASE ≤ 0.753375 and WQL ≤ 0.601883) | MASE vs B (paired) | configs better | predictor time | peak GPU memory |
|---|---:|---:|---:|---|---|---:|---:|---:|
| c1024 | 2 | 0.778975 | 0.621141 | fail | 1.0299 [1.0110, 1.0478] | 26 % | 59 s | 604 MiB |
| c8192 | 2 | 0.756882 | 0.603224 | fail | 1.0007 [0.9972, 1.0045] | 24 % | 120 s | 2704 MiB |
| a1024_4096 | 4 | 0.760885 | 0.605978 | fail | 1.0060 [0.9963, 1.0146] | 34 % | 145 s | 1504 MiB |
| a1024_4096_8192 | 6 | 0.757013 | 0.603018 | fail | 1.0008 [0.9948, 1.0062] | 39 % | 265 s | 2704 MiB |

- **No rule passes, so none is selected. B is kept and the experiment ends** (pre-registered).
- B1, the confirmation and the test were not run. Every number in this file is B0 dev.
- Every rule is worse than B at 4096 on both metrics; none is within the 0.003 margin.
- Unique parameters: 4,247,904 for every rule (one checkpoint; no B0 / B1 mixing).

### Gains and regressions vs B at 4096 (MASE, paired)

**By horizon:**

| horizon | c1024 | c8192 | a1024_4096 | a1024_4096_8192 |
|---|---:|---:|---:|---:|
| short (54) | 1.013 | 1.001 | 1.001 | 0.999 |
| medium (21) | 1.028 | 1.002 | 1.002 | 0.997 |
| long (21) | 1.077 | 0.998 | 1.024 | 1.010 |

**By frequency:**
- 10S, 5T, Web/CloudOps and Transport: a shorter context hurts. c1024 gives 10S 1.20, 5T 1.11,
  Web/CloudOps 1.11. Every average containing 1024 carries part of that loss: 10S 1.074 / 1.038, 5T
  1.043 / 1.024.
- H, D, W and Nature: small gains. H a1024_4096_8192 0.993 [0.986, 0.999]; D c1024 0.983 and
  a1024_4096 0.986, interval up to 1.00; Nature about 0.984. They are too small and too narrow to offset
  the intraday losses.
- c8192 is neutral nearly everywhere, in [0.99, 1.02] by group (10T 0.993; Healthcare 1.018).
- WQL follows MASE. All tables, including WQL and domains, are in `results.md`.

### Calibration (mean over configs of the empirical P(y ≤ q_τ))

The averages of quantiles are not mixture quantiles. Measured directly, they widen the intervals
slightly:

| rule | 10-90 % coverage (nominal 0.80) |
|---|---:|
| B at 4096 | 0.810 |
| c1024 | 0.811 |
| c8192 | 0.818 |
| a1024_4096 | 0.816 |
| a1024_4096_8192 | 0.819 |

The median levels stay within ±0.008 of 0.5. Per-level values are in `results.md`.

## 3. Resources

VM:
- One preemptible L40S, no preemption.
- 13:04:13 (create request) → 13:16:59 (delete finished) = **12.8 min = 0.213 L40S-h**, of the 24 min
  allowed. The estimate was 12.7.
- Queue on the VM: 3 dev passes, wall 109 / 133 / 167 s, then the CPU combination of 5 rules over the
  96 dev configs in 57 s at 2.26 GB peak RSS.
- Pulled: csv, json and logs only. Their sha256 matches the VM's, and the 15 hashed copies are
  identical. The forecasts stayed on the VM disk.
- VM and disk deleted: 0 instances, 0 disks.

Budget:
- **Cumulative 4.792 L40S-h** (ceiling 4.979; 0.187 h unused, not a standing authorization).
- Local CPU probe before the rental (12 configs): no GPU.

## 4. Decision

**B at max context 4096 stays the reference. No inference-context rule is adopted.**
- The pilot ended the experiment, as pre-registered. Nothing is provisional and no step is pending.
- No other length or weight was tried, and nothing was chosen per dataset.
- Reading (descriptive): B uses its 4096-point context well. Halving the context costs most on
  high-frequency intraday data. Doubling it, or averaging across contexts, buys nothing measurable on
  dev.
