# Evaluation Summary: `a40_libero_t5_closed_15ep`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `closed_loop`
- **Camera**: `both` | **Friction**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]`
- **Generated At**: `2026-12-15T21:49:57`

## Aggregate Metrics

| Episodes | Success Rate | Avg Stage Score | Avg Steps | Avg VLM Calls | Recovery Triggers | Recovery Success Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 93.3% | 96.67 | 4.93 | 6.40 | 23 | 65.2% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 02 | 1 | Y | Y | 100 | 4 | 6 | 1/1 | - |
| 03 | 2 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 04 | 3 | N | Y | 50 | 12 | 14 | 1/6 | MISSED_GRASP |
| 05 | 4 | Y | Y | 100 | 4 | 6 | 1/1 | - |
| 06 | 5 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 07 | 6 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 08 | 7 | Y | Y | 100 | 4 | 7 | 1/1 | - |
| 09 | 8 | Y | Y | 100 | 8 | 10 | 1/3 | - |
| 10 | 9 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 11 | 10 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 12 | 11 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 13 | 12 | Y | Y | 100 | 6 | 8 | 1/2 | - |
| 14 | 13 | Y | Y | 100 | 4 | 5 | 1/1 | - |
| 15 | 14 | Y | Y | 100 | 4 | 5 | 1/1 | - |
