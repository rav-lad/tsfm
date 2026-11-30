# 02 — Depth (8+4 layers, 5.58M) after a 1024-step transfer: verdict

**Decision: reject depth alone** (rule fixed in manifest.json before the results: keep only if R <= 0.99 and the validate_phase median ratio < 1).

## Result (last.pt at step 1024, both arms)

| measure (deep / control) | geomean ratio | 95 % CI |
|---|---|---|
| holdout_v2 R, median MASE (11,000 series) | **0.9990** | [0.9975, 1.0015] |
| holdout_v2 mean MASE | 1.0004 | [1.0000, 1.0008] |
| holdout_v2 median SQL | 0.9996 | [0.9987, 1.0022] |
| validate_phase median MASE (2,304 windows) | 0.99994 | — |
| validate_phase mean MASE | 1.00057 | — |

- No suite moves by more than 0.7 % on holdout_v2: best long_context 0.993 and short_horizon 0.994; worst short_context 1.007.
- The identity-grown model stays almost on top of its initialization. 1024 small-lr steps do not use the extra 1.33M parameters.
- Per the protocol, a short negative transfer does not settle a from-scratch architecture. With 0.47 L40S-h per 4M-episode N3 run, depth from scratch remains an option, but no signal here motivates it.

## Deviation

The manifest planned a resume from step 384. Both copied last.pt files held step 256, so both arms replayed steps 256 to 1024 on the L40S. The pairing (same stream, same steps) is intact.

## Cost

About 45 s of L40S for both resumes (control 598 ep/s, deep 475 ep/s at batch 12: depth costs +26 %).

## Levels

- Synthetic gain: no.
- GIFT and Timestral: not evaluated.

## Checkpoints (local `tsfm/runs/`)

| arm | file | SHA-256 |
|---|---|---|
| control | deep_control/last.pt | 66fb337e69abe80b217c73b520a822a47aeead80e7a5d3f6ce200f17df421f9f |
| deep | deep_transfer/last.pt | a1105636c646d8f494ff2783ba0d3c894eea6088dcc692d6cce1c4c864d2c103 |

## Next experiment

The two-resolution encoder (protocol experiment 2).
