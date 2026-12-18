# Case Analysis: `ablation_libero_libero_object_t5_G4_closed_loop_physics_stress`

## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）

- **Ep 02 (seed=1)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_02_seed1.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can with red and green label` xy=[54, 48], goal=`woven basket with silver liner` xy=[82, 54]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper fingers are fully closed (0.0010 m opening) on empty air, and the target tomato sauce can is still sittin...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[54.0, 47.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can is visibly lifted off the table and held between the gripper fingers, matching the partia...
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is inside the woven basket and the gripper is open, indicating a successful placement.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep02_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep02_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep02_c1_grasp_a2.png`
- **Ep 04 (seed=3)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_04_seed3.jsonl`
  - step 0 `visual_grounding`: target=`red and green tomato sauce can` xy=[24, 50], goal=`woven basket with white liner` xy=[82, 55]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed completely on empty air (finger opening 0.001 m) and lifted nothing, while the red and green tomat...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[26.0, 48.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The correct red-and-green tomato sauce can is securely held in the gripper and lifted off the table.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the goal basket and released from the gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep04_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep04_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep04_c1_grasp_a2.png`
- **Ep 05 (seed=4)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_05_seed4.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can` xy=[38, 60], goal=`woven basket with white liner` xy=[80, 55]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — Gripper opening is 0.0010 m (fully closed on empty air) and the tomato sauce can is still on the table, indicating th...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[38.0, 59.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The tomato sauce can is visibly lifted in the air and securely held between the gripper fingers in both the global an...
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is clearly resting inside the woven basket liner and has been released by the gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep05_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep05_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep05_c1_grasp_a2.png`
- **Ep 06 (seed=5)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_06_seed5.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can with red and green label` xy=[25, 62], goal=`woven basket with white liner` xy=[80, 54]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper finger opening of 0.001 m corresponds to fingers fully closed on empty air. Both camera views confirm the...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[26.0, 61.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The correct tomato sauce can is clearly lifted off the table and held between the gripper fingers.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the goal basket and released by the open gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep06_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep06_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep06_c1_grasp_a2.png`
- **Ep 07 (seed=6)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_07_seed6.jsonl`
  - step 0 `visual_grounding`: target=`red and green cylindrical tomato sauce can` xy=[24, 62], goal=`woven basket on the right` xy=[80, 55]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper fingers closed completely on empty air (0.0010 m opening) and lifted without the target; the tomato sauce...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[23.0, 63.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The correct red and green cylindrical tomato sauce can is visibly held and lifted in the air by the gripper.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is clearly inside the woven basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep07_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep07_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep07_c1_grasp_a2.png`

## 2. 典型失败案例（报告至少分析 2 个）

- **Ep 03 (seed=2)**: score=0, steps=7, reason=`MISSED_GRASP`, log=`logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_03_seed2.jsonl`
  - step 0 `visual_grounding`: target=`red-labeled tomato sauce can` xy=[55, 65], goal=`woven basket with white liner` xy=[80, 55]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — Gripper finger opening (0.0010 m) indicates the fingers are fully closed on empty air; neither view shows the target ...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[55.0, 66.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — Gripper opening is 0.0010 m and wrist camera confirms fingers are fully closed around empty air; the target object re...
  - step 4 `recovery_action` (attempt 2): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[54.5, 66.5]
  - step 5 `verify_grasp` (attempt 3, offset=[0.0, 0.0], sim_lifted=False): **WRONG_OBJECT** — The gripper picked up a brown bottle instead of the red-labeled tomato sauce can, which is still resting on the table.
  - step 6 `recovery_action` (attempt 3): `REGRASP_AND_REPLACE` refined_xy=[54.0, 66.5]
  - step 7 `verify_grasp` (attempt 4, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper finger opening is 0.0010 m (fully closed on empty air), and both camera views confirm the tomato sauce ca...
  - Keyframes: `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a2.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a3.png`, `logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a4.png`
