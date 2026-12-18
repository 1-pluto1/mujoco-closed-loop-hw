# Evaluation Summary: `ablation_libero_libero_object_t5_G3_closed_loop_global_only`

- **Backend**: `libero` | **Suite/Task**: `libero_object/5` | **Mode**: `closed_loop`
- **Camera**: `global_only` (`384px`) | **Wrist Servo**: `False` | **Shuffle Objects**: `True`
- **Friction**: `1.0` | **Mass Scale**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]` | **Grasp Noise Std**: `0.0`
- **Generated At**: `2026-12-18T20:00:08`

## Aggregate Metrics

| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/15 | 86.7% | 90.00 | 5.13 / 558 | 6.13 | 44.5s (18.6s / 26.0s) | 6984 | 104753 (7936) | 58.3% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | N | Y | 50 | 12/1325 | 13 | 1/5 | MISSED_GRASP |
| 02 | 1 | Y | Y | 100 | 4/384 | 5 | 1/1 | - |
| 03 | 2 | Y | Y | 100 | 4/492 | 5 | 1/1 | - |
| 04 | 3 | Y | Y | 100 | 4/414 | 5 | 1/1 | - |
| 05 | 4 | Y | Y | 100 | 8/739 | 9 | 1/3 | - |
| 06 | 5 | Y | Y | 100 | 4/415 | 5 | 1/1 | - |
| 07 | 6 | Y | Y | 100 | 4/437 | 5 | 1/1 | - |
| 08 | 7 | Y | Y | 100 | 6/659 | 7 | 1/2 | - |
| 09 | 8 | Y | Y | 100 | 4/385 | 5 | 1/1 | - |
| 10 | 9 | Y | Y | 100 | 4/415 | 5 | 1/1 | - |
| 11 | 10 | Y | Y | 100 | 4/520 | 5 | 1/1 | - |
| 12 | 11 | Y | Y | 100 | 4/415 | 5 | 1/1 | - |
| 13 | 12 | N | N | 0 | 7/895 | 8 | 0/3 | WRONG_OBJECT |
| 14 | 13 | Y | Y | 100 | 4/516 | 5 | 1/1 | - |
| 15 | 14 | Y | Y | 100 | 4/358 | 5 | 1/1 | - |
