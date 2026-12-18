# Evaluation Summary: `ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `closed_loop`
- **Camera**: `both` (`384px`) | **Wrist Servo**: `True` | **Shuffle Objects**: `True`
- **Friction**: `1.0` | **Mass Scale**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]` | **Grasp Noise Std**: `0.0`
- **Generated At**: `2026-12-18T20:12:22`

## Aggregate Metrics

| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/15 | 93.3% | 93.33 | 4.33 / 487 | 6.53 | 47.9s (22.6s / 25.2s) | 7875 | 118131 (9984) | 72.2% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | Y | Y | 100 | 2/352 | 3 | 0/0 | - |
| 02 | 1 | Y | Y | 100 | 4/383 | 6 | 1/1 | - |
| 03 | 2 | Y | Y | 100 | 4/542 | 6 | 1/1 | - |
| 04 | 3 | Y | Y | 100 | 6/578 | 9 | 1/2 | - |
| 05 | 4 | Y | Y | 100 | 4/447 | 6 | 1/1 | - |
| 06 | 5 | Y | Y | 100 | 4/438 | 6 | 1/1 | - |
| 07 | 6 | Y | Y | 100 | 4/407 | 6 | 1/1 | - |
| 08 | 7 | Y | Y | 100 | 4/426 | 6 | 1/1 | - |
| 09 | 8 | Y | Y | 100 | 6/623 | 9 | 1/2 | - |
| 10 | 9 | Y | Y | 100 | 4/420 | 6 | 1/1 | - |
| 11 | 10 | Y | Y | 100 | 4/532 | 6 | 1/1 | - |
| 12 | 11 | Y | Y | 100 | 4/429 | 6 | 1/1 | - |
| 13 | 12 | N | N | 0 | 7/794 | 11 | 0/3 | MISSED_GRASP |
| 14 | 13 | Y | Y | 100 | 4/525 | 6 | 1/1 | - |
| 15 | 14 | Y | Y | 100 | 4/407 | 6 | 1/1 | - |
