# Ablation Results (`libero` / `libero_object` task 5)

- **Episodes/Group**: `15` | **Camera Size**: `384px` | **Shuffle**: `True` | **First-Grasp Offset**: `(0.055, 0.0)` | **Grasp Noise Std**: `0.0`

| Group | Mode | Camera | Friction | Mass | Shuffle | Episodes | Success Rate | Avg Stage Score | Avg Steps (HL/Sim) | Recovery Rate | Avg Time | Avg Tokens |
|---|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| G1_closed_loop_dual_cam | `closed_loop` | `both` | 1.00 | 1.00 | Y | 15 | 100.0% | 100.00 | 4.33 / 464 | 83.3% | 53.1s | 7986 |
| G2_open_loop_no_recovery | `open_loop` | `both` | 1.00 | 1.00 | Y | 15 | 0.0% | 3.33 | 2.00 / 353 | 0.0% | 19.5s | 1378 |
| G3_closed_loop_global_only | `closed_loop` | `global_only` | 1.00 | 1.00 | Y | 15 | 86.7% | 90.00 | 5.13 / 558 | 58.3% | 44.5s | 6984 |
| G4_closed_loop_physics_stress | `closed_loop` | `both` | 0.35 | 2.00 | Y | 15 | 93.3% | 93.33 | 4.47 / 482 | 68.4% | 50.2s | 6459 |
| G5_closed_loop_wrist_servo | `closed_loop+servo` | `both` | 1.00 | 1.00 | Y | 15 | 93.3% | 93.33 | 4.33 / 487 | 72.2% | 47.9s | 7875 |
