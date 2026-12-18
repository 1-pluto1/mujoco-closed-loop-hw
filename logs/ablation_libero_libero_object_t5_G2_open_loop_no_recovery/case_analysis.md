# Case Analysis: `ablation_libero_libero_object_t5_G2_open_loop_no_recovery`

## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）

- 暂无触发恢复后成功的对局。

## 2. 典型失败案例（报告至少分析 2 个）

- **Ep 01 (seed=0)**: score=50, steps=2, reason=`TASK_INCOMPLETE`, log=`logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_01_seed0.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can` xy=[52, 67], goal=`woven basket` xy=[80, 53]
  - step 1 `after_grasp_open_loop` (attempt 1, offset=[0.055, 0.0], sim_lifted=True)
  - Keyframes: `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep01_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep01_c1_grasp_a1.png`
- **Ep 02 (seed=1)**: score=0, steps=2, reason=`MISSED_GRASP_OPEN_LOOP`, log=`logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_02_seed1.jsonl`
  - step 0 `visual_grounding`: target=`red and green cylindrical tomato sauce can` xy=[54, 47], goal=`woven basket with white liner` xy=[82, 55]
  - step 1 `after_grasp_open_loop` (attempt 1, offset=[0.055, 0.0], sim_lifted=False)
  - Keyframes: `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_grasp_a1.png`
- **Ep 03 (seed=2)**: score=0, steps=2, reason=`MISSED_GRASP_OPEN_LOOP`, log=`logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_03_seed2.jsonl`
  - step 0 `visual_grounding`: target=`tomato sauce can` xy=[54, 64], goal=`woven basket` xy=[82, 52]
  - step 1 `after_grasp_open_loop` (attempt 1, offset=[0.055, 0.0], sim_lifted=False)
  - Keyframes: `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep03_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep03_c1_grasp_a1.png`
- **Ep 04 (seed=3)**: score=0, steps=2, reason=`MISSED_GRASP_OPEN_LOOP`, log=`logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_04_seed3.jsonl`
  - step 0 `visual_grounding`: target=`red-and-green cylindrical tomato sauce can` xy=[26, 51], goal=`woven basket with white liner` xy=[83, 56]
  - step 1 `after_grasp_open_loop` (attempt 1, offset=[0.055, 0.0], sim_lifted=False)
  - Keyframes: `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep04_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep04_c1_grasp_a1.png`
- **Ep 05 (seed=4)**: score=0, steps=2, reason=`MISSED_GRASP_OPEN_LOOP`, log=`logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_05_seed4.jsonl`
  - step 0 `visual_grounding`: target=`cylindrical tomato sauce can with red and green label` xy=[38, 60], goal=`woven basket with light cloth liner` xy=[80, 55]
  - step 1 `after_grasp_open_loop` (attempt 1, offset=[0.055, 0.0], sim_lifted=False)
  - Keyframes: `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep05_c1_after_place.png`, `logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep05_c1_grasp_a1.png`
