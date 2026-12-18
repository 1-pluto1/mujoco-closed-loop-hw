# Case Analysis: `ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo`

## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）

- **Ep 02 (seed=1)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_02_seed1.jsonl`
  - step 0 `visual_grounding`: target=`red and green tin can of tomato sauce` xy=[54, 49], goal=`woven wicker basket with white liner` xy=[82, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed completely on empty air (0.0010 m opening) and the tomato sauce can is still sitting on the table,...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[54.0, 49.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target red and green tomato sauce can is clearly lifted in the air within the gripper fingers, matching the parti...
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is inside the goal basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep02_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep02_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep02_c1_grasp_a2.png`
- **Ep 03 (seed=2)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_03_seed2.jsonl`
  - step 0 `visual_grounding`: target=`canned tomato sauce on the lower center of the table` xy=[54, 65], goal=`woven basket on the right side of the table` xy=[81, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **WRONG_OBJECT** — The gripper grasped the adjacent brown bottle instead of the canned tomato sauce, which is still on the table.
  - step 2 `recovery_action` (attempt 1): `REGRASP_AND_REPLACE` refined_xy=[55.0, 70.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target canned tomato sauce is securely grasped between the gripper fingers and clearly lifted off the tabletop.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the woven basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a2.png`
- **Ep 04 (seed=3)**: score=100, steps=6, rec=1/2, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_04_seed3.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can with red and green label` xy=[24, 49], goal=`woven basket with white liner` xy=[83, 55]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed on empty air and lifted without the tomato sauce can, which is still visible on the table.
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[25.0, 49.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed on empty air and lifted without the tomato sauce can; the target is still on the table, so the gra...
  - step 4 `recovery_action` (attempt 2): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[25.0, 49.0]
  - step 4 `wrist_visual_servo`
  - step 5 `verify_grasp` (attempt 3, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can is securely held between the gripper fingers and lifted off the table.
  - step 6 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the goal basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep04_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep04_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep04_c1_grasp_a2.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep04_c1_grasp_a3.png`
- **Ep 05 (seed=4)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_05_seed4.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can` xy=[38, 59], goal=`woven basket` xy=[79, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed on empty air and lifted without the tomato sauce can, which is still resting on the table.
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[38.0, 59.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The tomato sauce can is clearly lifted off the table and held securely between the gripper fingers.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the woven basket and the gripper has released it.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep05_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep05_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep05_c1_grasp_a2.png`
- **Ep 06 (seed=5)**: score=100, steps=4, rec=1/1, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_06_seed5.jsonl`
  - step 0 `visual_grounding`: target=`red and green tomato sauce can` xy=[25, 61], goal=`woven basket with white liner` xy=[80, 52]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper is nearly fully closed on empty air and the target tomato sauce can is still resting on the table, confir...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[25.5, 61.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=True): **GRASPED** — The target tomato sauce can is visibly lifted off the table and secured between the gripper fingers.
  - step 4 `verify_place` (cycle 1): **PLACED_SUCCESS** — The tomato sauce can is visibly inside the goal basket and no longer held by the gripper.
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep06_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep06_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep06_c1_grasp_a2.png`

## 2. 典型失败案例（报告至少分析 2 个）

- **Ep 13 (seed=12)**: score=0, steps=7, reason=`MISSED_GRASP`, log=`logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_13_seed12.jsonl`
  - step 0 `visual_grounding`: target=`red and green can of tomato sauce` xy=[52, 68], goal=`wicker basket with white liner` xy=[83, 53]
  - step 1 `verify_grasp` (attempt 1, offset=[0.055, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed completely (0.001 m opening) on empty air above the tomato sauce can without securing it, leaving ...
  - step 2 `recovery_action` (attempt 1): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[52.0, 67.0]
  - step 2 `wrist_visual_servo`
  - step 3 `verify_grasp` (attempt 2, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper is nearly fully closed on empty air and the target tomato sauce can is still sitting on the table, so the...
  - step 4 `recovery_action` (attempt 2): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[52.0, 66.0]
  - step 4 `wrist_visual_servo`
  - step 5 `verify_grasp` (attempt 3, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper closed completely (0.0010 m) on empty air and the wrist camera confirms nothing is held between the finge...
  - step 6 `recovery_action` (attempt 3): `OPEN_LIFT_REALIGN_RETRY` refined_xy=[52.0, 67.0]
  - step 6 `wrist_visual_servo`
  - step 7 `verify_grasp` (attempt 4, offset=[0.0, 0.0], sim_lifted=False): **MISSED_GRASP** — The gripper finger opening is nearly zero and both views confirm the fingers closed on empty air; the tomato sauce ca...
  - Keyframes: `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a1.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a2.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a3.png`, `logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a4.png`
