# Evaluation Summary: `demo_pure_rgbd_recovery`

- **Backend**: `libero` | **Suite/Task**: `libero_object/0` | **Mode**: `closed_loop`
- **Camera**: `both` | **Friction**: `1.0` | **First-Grasp Offset**: `[0.055, 0.0]`
- **Generated At**: `2026-12-15T11:52:39`

## Aggregate Metrics

| Episodes | Success Rate | Avg Stage Score | Avg Steps | Avg VLM Calls | Recovery Triggers | Recovery Success Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0% | 50.00 | 4.00 | 5.00 | 1 | 0.0% |

## Per-Episode Results

| Ep | Seed | Success | Grasped | Score | Steps | VLM Calls | Recovery (ok/trig) | Failure Reason |
|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|
| 01 | 0 | N | Y | 50 | 4 | 5 | 0/1 | TASK_INCOMPLETE |
