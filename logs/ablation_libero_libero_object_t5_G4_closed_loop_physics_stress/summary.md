# Evaluation Summary: `ablation_libero_libero_object_t5_G4_closed_loop_physics_stress`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `closed_loop`
- **Camera**: `both` (`384px`) | **Wrist Servo**: `False` | **Shuffle Objects**: `True`
- **Friction**: `0.35` | **Mass Scale**: `2.0` | **First-Grasp Offset**: `[0.055, 0.0]` | **Grasp Noise Std**: `0.0`
- **Generated At**: `2026-12-18T20:06:42`

## Aggregate Metrics

| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/15 | 93.3% | 93.33 | 4.47 / 482 | 5.47 | 50.2s (22.6s / 27.6s) | 6459 | 96882 (6656) | 68.4% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | Y | Y | 100 | 2/354 | 3 | 0/0 | - |
| 02 | 1 | Y | Y | 100 | 4/384 | 5 | 1/1 | - |
| 03 | 2 | N | N | 0 | 7/801 | 8 | 0/3 | MISSED_GRASP |
| 04 | 3 | Y | Y | 100 | 4/405 | 5 | 1/1 | - |
| 05 | 4 | Y | Y | 100 | 4/404 | 5 | 1/1 | - |
| 06 | 5 | Y | Y | 100 | 4/410 | 5 | 1/1 | - |
| 07 | 6 | Y | Y | 100 | 4/459 | 5 | 1/1 | - |
| 08 | 7 | Y | Y | 100 | 4/399 | 5 | 1/1 | - |
| 09 | 8 | Y | Y | 100 | 6/532 | 7 | 1/2 | - |
| 10 | 9 | Y | Y | 100 | 6/569 | 7 | 1/2 | - |
| 11 | 10 | Y | Y | 100 | 6/674 | 7 | 1/2 | - |
| 12 | 11 | Y | Y | 100 | 4/419 | 5 | 1/1 | - |
| 13 | 12 | Y | Y | 100 | 4/514 | 5 | 1/1 | - |
| 14 | 13 | Y | Y | 100 | 4/532 | 5 | 1/1 | - |
| 15 | 14 | Y | Y | 100 | 4/377 | 5 | 1/1 | - |
