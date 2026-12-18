# Case Analysis: `ablation_libero_libero_object_t5_G1_closed_loop_dual_cam`

## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）

- **Ep 01 (seed=0)**: score=100, steps=3, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_01_seed0.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can with red and green label` xy=[52, 68], goal=`woven basket with white liner` xy=[81, 54]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can with red and green label is clearly lifted in the air between the partially open gripper ...
  - step 2 `verify_place` (cycle 1): **STILL_HOLDING** — The tomato sauce can is inside the basket, but the gripper fingers remain closed around it rather than having release...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=None
  - step 3 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the goal basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep01_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep01_c1_grasp_a1.png`
- **Ep 02 (seed=1)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_02_seed1.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can` xy=[53, 47], goal=`woven basket` xy=[82, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper opening is nearly zero (0.001 m) and closed on empty air; the tomato sauce can was not grasped and is sti...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[54.0, 48.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The tomato sauce can is clearly lifted off the table and securely held between the gripper fingers, matching the part...
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is clearly inside the woven basket and the gripper has released it, so the placement succeeded.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a2.png`
- **Ep 03 (seed=2)**: score=100, steps=6, rec=1/2, log=`logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_03_seed2.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can (red/white cylindrical can)` xy=[54, 65], goal=`woven basket with white liner` xy=[81, 54]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed completely (0.0010 m) on empty air and lifted nothing; the target tomato sauce can is still restin...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[54.0, 65.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — Gripper finger opening of 0.0017 m indicates fully closed jaws, and both views confirm the gripper is empty and misal...
  - step 4 `recovery_action` (attempt 2): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[50.0, 65.0]
  - step 5 `verify_grasp` (attempt 3, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can is clearly held between the gripper fingers and lifted off the table.
  - step 6 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is clearly inside the goal woven basket and no longer held by the open gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep03_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep03_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep03_c1_grasp_a2.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep03_c1_grasp_a3.png`
- **Ep 04 (seed=3)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_04_seed3.jsonl`
  - step 0 `visual_grounding`: target=`red and green cylindrical tomato sauce can` xy=[24, 49], goal=`woven basket with white liner` xy=[83, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed on empty air (opening 0.0010 m) and lifted without the tomato sauce can, which is clearly still on...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[25.5, 49.5]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The correct target object (red and green tomato sauce can) is clearly lifted in the air and securely held between the...
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is clearly inside the goal basket and no longer held by the open gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep04_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep04_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep04_c1_grasp_a2.png`
- **Ep 05 (seed=4)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_05_seed4.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can with green and red label` xy=[38, 59], goal=`woven basket with white liner` xy=[80, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper is fully closed on empty air (0.0010 m opening) and the target tomato sauce can is clearly still resting ...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[38.5, 60.0]
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can is clearly grasped and lifted in the air between the gripper fingers.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The target can is visibly seated inside the goal basket and released from the gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep05_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep05_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep05_c1_grasp_a2.png`

## 2. 典型失败案例（报告至少分析 2 个）

- 当前实验组无失败对局。
