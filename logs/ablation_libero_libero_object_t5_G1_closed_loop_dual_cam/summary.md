# Evaluation Summary: `ablation_libero_libero_object_t5_G1_closed_loop_dual_cam`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `closed_loop`
- **Camera**: `both` (`384px`) | **Wrist Servo**: `False` | **Shuffle Objects**: `True`
- **Friction**: `1.0` | **Mass Scale**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]` | **Grasp Noise Std**: `0.0`
- **Generated At**: `2026-12-18T20:02:17`

## Aggregate Metrics

| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/15 | 100.0% | 100.00 | 4.33 / 464 | 5.40 | 53.1s (26.4s / 26.7s) | 7986 | 119787 (9084) | 83.3% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | Y | Y | 100 | 3/356 | 5 | 1/1 | - |
| 02 | 1 | Y | Y | 100 | 4/378 | 5 | 1/1 | - |
| 03 | 2 | Y | Y | 100 | 6/666 | 7 | 1/2 | - |
| 04 | 3 | Y | Y | 100 | 4/415 | 5 | 1/1 | - |
| 05 | 4 | Y | Y | 100 | 4/466 | 5 | 1/1 | - |
| 06 | 5 | Y | Y | 100 | 4/408 | 5 | 1/1 | - |
| 07 | 6 | Y | Y | 100 | 4/436 | 5 | 1/1 | - |
| 08 | 7 | Y | Y | 100 | 6/614 | 7 | 1/2 | - |
| 09 | 8 | Y | Y | 100 | 4/397 | 5 | 1/1 | - |
| 10 | 9 | Y | Y | 100 | 4/398 | 5 | 1/1 | - |
| 11 | 10 | Y | Y | 100 | 4/521 | 5 | 1/1 | - |
| 12 | 11 | Y | Y | 100 | 6/590 | 7 | 1/2 | - |
| 13 | 12 | Y | Y | 100 | 4/506 | 5 | 1/1 | - |
| 14 | 13 | Y | Y | 100 | 4/455 | 5 | 1/1 | - |
| 15 | 14 | Y | Y | 100 | 4/355 | 5 | 1/1 | - |
