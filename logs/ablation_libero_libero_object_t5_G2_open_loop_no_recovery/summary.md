# Evaluation Summary: `ablation_libero_libero_object_t5_G2_open_loop_no_recovery`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `open_loop`
- **Camera**: `both` (`384px`) | **Wrist Servo**: `False` | **Shuffle Objects**: `True`
- **Friction**: `1.0` | **Mass Scale**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]` | **Grasp Noise Std**: `0.0`
- **Generated At**: `2026-12-18T19:53:53`

## Aggregate Metrics

| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/15 | 0.0% | 3.33 | 2.00 / 353 | 1.00 | 19.5s (4.2s / 15.3s) | 1378 | 20675 (3840) | 0.0% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | N | Y | 50 | 2/388 | 1 | 0/0 | TASK_INCOMPLETE |
| 02 | 1 | N | N | 0 | 2/261 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 03 | 2 | N | N | 0 | 2/414 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 04 | 3 | N | N | 0 | 2/301 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 05 | 4 | N | N | 0 | 2/297 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 06 | 5 | N | N | 0 | 2/317 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 07 | 6 | N | N | 0 | 2/383 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 08 | 7 | N | N | 0 | 2/389 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 09 | 8 | N | N | 0 | 2/257 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 10 | 9 | N | N | 0 | 2/297 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 11 | 10 | N | N | 0 | 2/424 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 12 | 11 | N | N | 0 | 2/294 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 13 | 12 | N | N | 0 | 2/519 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 14 | 13 | N | N | 0 | 2/384 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
| 15 | 14 | N | N | 0 | 2/373 | 1 | 0/0 | MISSED_GRASP_OPEN_LOOP |
