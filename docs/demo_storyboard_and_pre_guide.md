# 演示视频分镜剖析、失败案例素材与 PPT / Pre 制作指南

> **文档用途**：本文档系统梳理最终成品演示视频 [`videos/demo.mp4`](../videos/demo.mp4)（`150.05 s`，`1280×720 H.264`，对应可复现分镜清单 [`eval/demo_manifest.json`](../eval/demo_manifest.json)）中**全部 5 个章节的每一次失败与自主恢复过程**、对应原始日志与关键帧路径（`G1/G2/G4/G5` 为 `1024×540` 双视角，`G3` 为 `512×540` 单全局视角）、全量实验中的 **4 例真实闭环失败案例**，以及可直接复用的 **10 页 PPT 结构建议、Pre 口头讲稿框架与高频答辩 Q&A**。所有数据均严格来自实验室 NVIDIA A40 集群 5 组 75 局全量评测日志（[`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md)），零虚构。

---

## 1. 演示视频总览与精确时间轴

- **视频文件**：[`videos/demo.mp4`](../videos/demo.mp4)（`02:30` / `150.05 s`，`3001 帧 @ 20 fps`，`1.14×` 播放倍速，`35.3 MB`，单层帧精确外置字幕 + 去剧透动态里程碑胶囊 + 动态阶段分 `0→50→100`）；分镜清单已入库 [`eval/demo_manifest.json`](../eval/demo_manifest.json)（本地具备 5 段原始录屏时可通过 `python3 eval/build_demo_video.py --manifest eval/demo_manifest.json --strict-duration --output videos/demo_reproduced.mp4` 完整复现）。
- **测试场景**：LIBERO `libero_object` Task 5（*“pick up the tomato sauce and place it in the basket”*），桌面包含 **1 个目标物体（番茄酱罐）+ 5 个干扰物（牛奶、黄油、橙汁、巧克力布丁、烧烤酱）+ 1 个目标编织篮**；每局执行确定性碰撞安全桌面洗牌，并统一在第 1 次抓取注入 `+55 mm X` 可控偏移扰动。

| 章节 | 时间区间 | 对应实验组 / 局次 | 核心展示主题 | 包含的失败次数与类型 | 最终得分 |
|---|---|---|---|---|---:|
| **片头卡** | `00:00.0–00:04.5` | 系统总览 | 零特权纯 RGB-D 闭环四步架构 + 扰动与评测矩阵 | — | — |
| **CH 01** | `00:04.5–00:21.5` | `G2` Ep 02 (`seed=1`) | **开环基线失败对照**（1 次初始定位，无验收与恢复） | 1 次抓空（无恢复，盲搬空气） | `0 / 100` |
| **CH 02** | `00:21.5–00:45.2` | `G1` Ep 02 (`seed=1`) | **同种子抓空自主恢复**（与 CH 01 完全同桌面布局） | 1 次受扰抓空（`MISSED_GRASP`）→ 第 2 抓救回 | `100 / 100` |
| **CH 03** | `00:45.2–01:20.8` | `G1` Ep 08 (`seed=7`) | **连续两次失败恢复：抓空 + 真实误抓牛奶盒** | 第 1 抓 `MISSED_GRASP` → 第 2 抓无偏移真实误抓牛奶盒 `WRONG_OBJECT` → 第 3 抓救回 | `100 / 100` |
| **CH 04** | `01:20.8–01:51.8` | `G5` Ep 03 (`seed=2`) | **异常恢复 + 腕部相机精细视觉伺服** | 第 1 抓未抬起目标（VLM 标 `WRONG_OBJECT`）→ 腕部伺服 `dx=-20.8 mm` → 第 2 抓救回 | `100 / 100` |
| **CH 05** | `01:51.8–02:23.6` | `G4` Ep 09 (`seed=8`) | **物理压力测试（`0.35x` 摩擦 + `2.0x` 重物）滑脱恢复** | 第 1 抓受扰 `MISSED_GRASP` → 第 2 抓无偏移夹住光滑重物罐边缘后**抬升滑脱** → 第 3 抓对中救回 | `100 / 100` |
| **片尾卡** | `02:23.6–02:30.1` | 5 组 75 局总表 | `G1`–`G5` 成功率、阶段分、双粒度步数与恢复率总对照 | — | — |

---

## 2. Demo 视频各章节失败与恢复逐一剖析（论文 / PPT 直接取材）

### CH 01：开环基线失败（`G2_open_loop_no_recovery` / Ep 02 / `seed=1`）
- **视频区间**：章节卡 `00:04.5–00:07.5`，正片 `00:07.5–00:21.5`
- **原始日志与关键帧**：[`ep_02_seed1.jsonl`](../logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/ep_02_seed1.jsonl)、[`ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_grasp_a1.png)、[`ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_after_place.png)
- **发生了什么失败？**
  - **唯一一次抓取即彻底失败（`MISSED_GRASP_OPEN_LOOP`）**：开局调用 1 次 VLM 定位番茄酱罐 `[-0.1552, 0.0390, 0.0319]`；底层下发首抓 `+55 mm X` 偏移后，机械臂在罐体旁闭合空爪抬起（`sim_lifted=False`）。
  - 因为开环控制**没有抓后视觉验收与恢复环路**，机械臂在 `00:13` 处无视空爪状态，继续“把空气搬到篮筐上方并松手”，整局以 `0 / 100` 结束。
- **PPT / Pre 使用要点**：用作 **“为什么要做闭环（Motivation）”** 的直观反面案例；重点强调开环并非零视觉，而是**高层执行层开环**——单步偏差一旦发生就无法挽回，整个 `G2` 组 15 局成功率为 **0.0%（平均分 3.33）**。

---

### CH 02：同种子抓空自主恢复（`G1_closed_loop_dual_cam` / Ep 02 / `seed=1`）
- **视频区间**：章节卡 `00:21.5–00:24.5`，正片 `00:24.5–00:45.2`
- **原始日志与关键帧**：[`ep_02_seed1.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_02_seed1.jsonl)、[`ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a1.png) → [`ep02_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a2.png) → [`ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_after_place.png)
- **发生了什么失败与恢复？**
  - **失败 #1（Attempt 1 — 受扰抓空 `MISSED_GRASP`）**：与 CH 01 **完全相同的洗牌桌面布局**，第 1 抓受 `+55 mm X` 偏移抓空（`gripper_width = 0.001 m`，`sim_lifted=False`）。
  - **检测与恢复**：抓后抬升瞬间，双视角静态图 + `0.001 m` 夹爪宽度信号送入 `verify_state()`，VLM 精准判定 **`MISSED_GRASP`**；状态机执行 `release_and_reset_pose()` 安全复位，并携带失败记忆调用独立全局图 `ground_scene()` 重定位至网格 `[54, 48]`（`[-0.1552, 0.0392, 0.0202]`）。
  - **恢复成功（Attempt 2）**：第 2 抓稳稳夹起目标罐（`gripper_width = 0.0627 m`，阶段分跳升至 `50`），高空避障搬运入篮并由放后双视角验收确认 **`PLACED_SUCCESS`**（得分 `100`）。
- **PPT / Pre 使用要点**：建议与 CH 01 做**左右同屏对比**（同一 `seed=1`：`0/100` vs `100/100`），最直接证明闭环恢复的核心价值。

---

### CH 03：连续两次失败恢复——受扰抓空 + 无偏移真实误抓牛奶盒（`G1_closed_loop_dual_cam` / Ep 08 / `seed=7`）
- **视频区间**：章节卡 `00:45.2–00:48.2`，正片 `00:48.2–01:20.8`
- **原始日志与关键帧**：[`ep_08_seed7.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_08_seed7.jsonl)、[`ep08_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a1.png) → [`ep08_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a2.png) → [`ep08_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a3.png) → [`ep08_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_after_place.png)
- **发生了哪两次不同性质的失败？**
  1. **失败 #1（Attempt 1 — 受扰抓空 `MISSED_GRASP`）**：初始定位 `[0.1047, -0.1971, 0.0521]`，叠加 `+55 mm X` 首抓偏移后抓空（`gripper_width = 0.001 m`），VLM 识别 `MISSED_GRASP` 并触发第 1 次复位重定位。
  2. **失败 #2（Attempt 2 — 无人为偏移的真实语义误抓 `WRONG_OBJECT`！本片最高光亮点）**：
     - 此时人为偏移已归零（`offset_xy = [0, 0]`），但重定位网格 `[24, 50]` 偏到了紧邻目标的红白牛奶盒上，机械臂**实打实抓起并抬高了红白牛奶盒**（`gripper_width = 0.0648 m`，`sim_lifted=False`，双视角清晰可见夹着牛奶盒）。
     - 如果系统只看夹爪宽度（`0.0648 m` 看起来像抓住了东西），就会误把牛奶盒放进篮子拿 `0` 分！但双视角 VLM 依靠**语义视觉理解**一眼识别出抓的是牛奶盒而非红绿番茄酱罐，判定 **`WRONG_OBJECT`**。
     - 状态机立即松爪把牛奶盒安全放回桌面、抬升清空视野，并将 *“Attempt #2 near [24, 50] lifted wrong red/white carton”* 写入失败记忆重新定位，VLM 将网格修正至 `[24.5, 60.0]`（`[0.1056, -0.2079, 0.0629]`）。
  3. **恢复成功（Attempt 3）**：第 3 抓精准抓起番茄酱罐（`gripper_width = 0.0630 m`，阶段分 `50`）并安全入篮（得分 `100`）。
- **PPT / Pre 使用要点**：**强推做重点演示页！** 它用硬证据回应两个潜在质疑：（1）不仅能处理人为注入偏移，还能应对**真实无偏移自然发生的干扰物误抓**；（2）证明 **VLM 语义视觉校验不可替代**——纯本体 `gripper_width` 无法区分抓的是不是目标物体，必须靠双视角 VLM 辨识语义。

---

### CH 04：异常恢复 + 腕部相机精细视觉伺服（`G5_closed_loop_wrist_servo` / Ep 03 / `seed=2`）
- **视频区间**：章节卡 `01:20.8–01:23.8`，正片 `01:23.8–01:51.8`
- **原始日志与关键帧**：[`ep_03_seed2.jsonl`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_03_seed2.jsonl)、[`ep03_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a1.png) → [`ep03_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a2.png) → [`ep03_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_after_place.png)
- **发生了什么失败与伺服修正？**
  - **失败 #1（Attempt 1 — 受扰抓取未抬起目标）**：首抓受 `+55 mm X` 偏移未能抬起目标罐（`sim_lifted=False`，`gripper_width = 0.001 m`）；全局画面中夹爪投影紧贴旁边棕色瓶，VLM 标记为 `WRONG_OBJECT` 并触发复位重定位至 `[55, 70]`（`[0.1566, 0.0391, 0.0150]`）。
  - **腕部视觉伺服（`WRIST SERVO`）**：第 2 抓下降前，控制器请求以最低净空 `clearance_z = 0.24 m`（`move_above_avoiding_obstacles()` 实际取 `max(0.24, current_eef_z)`，复位后末端常维持在 `≥ 0.30 m`）悬停拍摄带中心绿色十字准星的腕部特写；VLM 读出罐体位于 `[50, 63]`（偏离准星下方 13 格），经标定轴映射施加 **`dx = -20.8 mm, dy = 0.0 mm`** 精细修正，将目标点校正为 `[0.1358, 0.0391, 0.0150]`。
  - **恢复成功（Attempt 2）**：修正后第 2 抓一次稳固夹起目标罐（`0.0629 m`）并入篮，仅用 **4 个高层步**完成（同 `seed=2` 下无伺服的 `G1` Ep 03 需要 6 步，`G4` Ep 03 失败）。
- **PPT / Pre 使用要点**：展示“**全局粗定位 + 腕部近景精对准**”的工程潜力；同时**务必配一句严谨权衡**：在 `G5` Ep 13 (`seed=12`) 中，伺服连续 3 次给出 `-X` 修正把末端拉偏（推测与高空悬停高度下的相机-指尖视差假设有关，因未逐次记录实际悬停位姿高度需后续标定验证），因此 `G5` 整体成功率 `93.3%` 略低于 `G1` 的 `100%`，未来需在明确悬停高度下实测标定光轴偏置中心 $(u_0, v_0)$。

---

### CH 05：物理压力测试（`0.35x` 摩擦 + `2.0x` 重物）连续两次失败与滑脱恢复（`G4_closed_loop_physics_stress` / Ep 09 / `seed=8`）
- **视频区间**：章节卡 `01:51.8–01:54.8`，正片 `01:54.8–02:23.6`
- **原始日志与关键帧**：[`ep_09_seed8.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_09_seed8.jsonl)、[`ep09_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a1.png) → [`ep09_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a2.png) → [`ep09_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a3.png) → [`ep09_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_after_place.png)
- **发生了哪两次失败？**
  1. **失败 #1（Attempt 1 — 受扰抓空 `MISSED_GRASP`）**：受 `+55 mm X` 首抓偏移抓空（`0.001 m`），复位重定位至网格 `[56, 48]`（`[-0.1516, 0.0592, 0.0223]`）。
  2. **失败 #2（Attempt 2 — 无偏移抓取失败与视频可见的低摩擦重物滑脱 `MISSED_GRASP`！物理压力核心证据）**：
     - 此时人为偏移已归零，遥测记录 Attempt 2 抓取失败（`sim_lifted=False`，`gripper_width` 合回 `0.001 m`，VLM 判定 `MISSED_GRASP`）；结合录屏与关键帧 [`ep09_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a2.png) 可直观看到，在 **`0.35x` 极低摩擦 + `2.0x` 双倍自重**下，夹爪闭合接触罐体边缘后未能带起沉重光滑的罐体而发生滑脱。
     - 双视角 VLM 识别出 `MISSED_GRASP`，结合上一轮失败点 `[56, 48]` 的文字记忆，将目标网格修正至 `[55, 47]`（世界坐标从 `[-0.1516, 0.0592, 0.0223]` 移至 `[-0.1744, 0.0500, 0.0207]`，平面总位移约 **`2.46 cm`**，其中 `ΔX = -2.28 cm, ΔY = -0.92 cm`）。
  3. **恢复成功（Attempt 3）**：精准对中后第 3 抓稳稳夹起沉重光滑的目标罐（`gripper_width = 0.0509 m`，全局视角可见清晰高空净空），平稳搬运入篮（`100/100`）。
- **PPT / Pre 使用要点**：直观说明**物理参数漂移（变滑、变沉）会显著收窄抓取对中容错窗口**，而闭环失败记忆重定位能让系统在 `0.35x / 2.0x` 高压下仍维持 **93.3%（14/15）** 高成功率。

---

## 3. 全量实验 4 例真实闭环失败速查（论文第 5 节 & PPT“局限与改进”页素材）

在 4 组闭环共 **60 局**有效评测中，仅有 **4 局失败**（全部集中在消融/压力组 `G3`、`G4`、`G5`，主基线 `G1` 为 `15/15` 全胜）。答辩主动展示这些真实失败并给出根因和改进方案，会显著提升报告与 Pre 的科研严谨度：

| 失败局次 | 得分 | 失败原因 | 核心根因（日志实锤） | 改进方案 | 关键日志与截图 |
|---|---:|---|---|---|---|
| **`G3` Ep 01** (`global_only`, `seed=0`) | `50` | `MISSED_GRASP`（触达 `max_steps=12` 上限） | 缺腕部相机导致 Attempt 1 虽已抬起（`sim_lifted=True`, `0.042 m`）却被单全局视角误判为假阴性 `MISSED_GRASP`；Attempt 2 边缘浅夹（`0.0277 m`）在搬运途中真实滑脱（`slipped_during_carry=True` → `DROPPED_OUTSIDE`），掉落密集区后 4 次重抓均偏 | 保留腕部双视角；当 `gripper_width > 0.025 m` 与单视角判定冲突时引入微抬复核；跌落重抓采用前景深度聚类过滤桌面噪点 | [`ep_01_seed0.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_01_seed0.jsonl)、[`ep01_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a1.png)、[`ep01_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_after_place.png) |
| **`G3` Ep 13** (`global_only`, `seed=12`) | `0` | `WRONG_OBJECT`（重试耗尽） | 缺腕部近景时，VLM 面对 `0.001 m` 空夹爪与背景红色纸盒投影重叠，两次幻觉误判 `WRONG_OBJECT`，带偏重定位 | 双视角腕部特写直接消除投影歧义（同 `seed=12` 在 `G1` 与 `G4` 均 100% 成功） | [`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_13_seed12.jsonl)、[`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep13_c1_grasp_a2.png) |
| **`G4` Ep 03** (`0.35x/2.0x`, `seed=2`) | `0` | `MISSED_GRASP`（重试耗尽） | 目标紧邻棕色瓶干扰物且极滑极沉；固定幅值防原地打转探索（`±1.2 cm`）先碰触棕色瓶触发 `WRONG_OBJECT`，反向探索又略微过调偏离罐心 | 低摩擦重物下降低下降速度并延长合爪保压；将探索偏移约束在局部 RGB-D 物体高度峰包络内 | [`ep_03_seed2.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_03_seed2.jsonl)、[`ep03_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a3.png) |
| **`G5` Ep 13** (`wrist_servo`, `seed=12`) | `0` | `MISSED_GRASP`（重试耗尽） | 全局 RGB-D 在 Attempt 2–4 均准确给出 `x ≈ 0.152 m`（同 `seed=12` 的 `G1` Ep 13 首抓受扰抓空后，于第 2 抓一次重抓成功），但腕部伺服在 `clearance_z ≥ 0.24 m` 悬停（复位后实际可达 `≥ 0.30 m`）下连续 3 次施加 `-X` 修正（`-40 / -11 / -19 mm`）拉偏末端；一种合理解释是悬停相机相对指尖存在未标定视差（待记录实际悬停位姿进一步验证） | 在受控悬停高度下记录末端位姿并标定腕部相机光轴零点 $(u_0, v_0)$，替代默认几何中心 `(50, 50)` | [`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_13_seed12.jsonl)、[`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a2.png) |

> **审校透明度注记（`G1` Ep 01）**：在 `G1` Ep 01 中，首次释放已使 LIBERO 判定完成（`_done=True`），但 VLM 误报了一次 `STILL_HOLDING` 导致后续重试为空操作（若从 `bd42397` 原始统计 `15/18 = 83.3%` 中扣除该空操作，物理恢复率为 `14/17 = 82.4%`）。因此演示视频中未选用 `G1` Ep 01，而选用物理动作完全真实的 `G1` Ep 08（CH 03），并在当前 `HEAD` 代码中新增了 `retry_noop_env_done` 防护。

---

## 4. PPT 结构建议（10 页学术答辩模板）

| 页码 | 推荐页面标题 | 核心排版与放图素材 | 建议时长 |
|---|---|---|---:|
| **P1** | 封面：基于纯 RGB-D 感知与多模态大模型的 MuJoCo 桌面操作闭环控制系统 | 标题 + 仿真场景双视角静态首图（凸显 6 物体干扰 + 篮筐） | 15s |
| **P2** | 问题背景与痛点：为什么开环 VLM 机械臂极易失效？ | 左侧放 3 大痛点（定位漂移 / 干扰物误抓 / 低摩擦滑脱）；右侧放 **CH 01（开环 0 分）截图** | 35s |
| **P3** | 系统总体架构：零特权 Robot-Use Agent Harness | 直接复刻 [`report_zh.md`](../report/report_zh.md) 图 1（三层解耦：仿真层 / 感知与状态机层 / `OSC_POSE` 原语层） | 45s |
| **P4** | 关键技术 ①：零特权纯 RGB-D 2D→3D 定位 | 放 0–100 网格全局图示例 + 针孔反投影公式 $\mathbf{p}_c = z_{\text{eff}}K^{-1}[u,v,1]^T$ + 3 个工程细节（独立全局图防横坐标减半、`5×5` 中值滤波、`+2.5cm` 质心偏置） | 45s |
| **P5** | 关键技术 ②：`OSC_POSE` 动作原语与双阶段闭环恢复状态机 | 5 个动作原语卡片 + 5 类异常路由表 + 4 个机制（抓/放节点静态验图、失败记忆反馈、防原地打转微扰、步数/重试上限） | 50s |
| **P6** | 仿真场景与评测协议：碰撞安全洗牌 + 可控扰动矩阵 | 展示不同 Seed 洗牌桌面布局对比图 + 0/50/100 严格 BDDL 计分规则 + `G1`–`G5` 五组实验矩阵 | 35s |
| **P7** | 定量实验结果（5 组 × 15 局 = 75 局） | 放 `G1`–`G5` 柱状图（成功率 & 恢复率）+ 精简对照总表；突出 **`0.0% → 100.0%`**、`G1` vs `G3`（`-13.3 pp`）和 `G4`（`93.3%`） | 60s |
| **P8** | 演示视频现场播放 / 重点恢复分镜展示 | 嵌入 [`videos/demo.mp4`](../videos/demo.mp4)（时间紧可直接重点播 **CH 01+02 同种子对比**、**CH 03 误抓牛奶盒恢复**、**CH 05 低摩擦滑脱恢复**） | 90–150s |
| **P9** | 典型失败案例深度剖析与工程启示 | 精选 2–3 例（`G3 Ep 01` 单视角假阴性+搬运滑脱、`G4 Ep 03` 低摩擦邻近干扰物、`G5 Ep 13` 腕部视差过调），配关键帧截图 + 针对性改进 | 50s |
| **P10** | 总结、与前沿 RUA 工作对比及未来工作 | 总结核心成果；简要对比零训练 Harness vs Fast-RUA（SFT/RL + SAM3）/ PEAR（直出 3D EEF）；3 条未来方向（6-DoF yaw 抓取、腕部光轴标定、真机/RoboTwin 迁移） | 35s |

---

## 5. Pre 口头汇报提纲与高频答辩 Q&A 速查

### 5.1 Pre 三段式主线（控时 5–8 分钟）
1. **开场抓痛点（1 min）**：用 CH 01 开环失败引出——把大模型直接串到底层控制器，只要首抓偏几厘米就会“对着空气搬完收工”（15 局 `0%`）。
2. **讲清怎么做（2 min）**：围绕“**零特权纯 RGB-D 反投影 + 封装 `OSC_POSE` 避障原语 + 事件驱动双视角恢复状态机**”讲三层解耦，强调**不是流式喂视频**，闭环单局仅离散调用 VLM `3–13` 次（含定位、验收与可选伺服，组均值 `5.4–6.5` 次）。
3. **秀证据与诚实反思（2–4 min）**：展示 5 组 75 局数据梯队（`G1 100% > G4/G5 93.3% > G3 86.7% >> G2 0%`），配合演示视频重点讲 **CH 03（无偏移真实误抓牛奶盒靠语义救回）** 与 **CH 05（`0.35x` 低摩擦 + `2.0x` 重物滑脱后对中救回）**，最后主动剖析 4 例真实失败与改进方向收尾。

### 5.2 老师高频追问标准严谨话术（8 题）

1. **Q：开环 `G2` 为什么是 `0%`？是不是你们故意加 `+5.5 cm` 偏移把它打挂的？**
   - **A**：是的，这是按作业“使用 IK/OSC 原语需加入可控扰动”要求主动设计的公平对比协议。无扰动时精准 RGB-D 配合 `OSC_POSE` 首抓往往直接成功，测不出恢复闭环的价值；所有 5 组都施加**完全一致的 `+5.5 cm` 首抓偏移 + 6 物体碰撞安全洗牌**，`G2` 掉到 `0%` 证明扰动真实有效，而 `G1` 拉回 `100%`（`G4` 叠加上 `0.35x` 摩擦和 `2.0x` 重物仍达 `93.3%`）证明了恢复闭环的有效性。同时我们也有大量**无偏移后续阶段自然发生的恢复**（如 CH 03 误抓牛奶盒、CH 05 低摩擦滑脱）。
2. **Q：这个 `+5.5 cm` 首抓偏移是把物体瞬移了吗？**
   - **A**：完全不是瞬移。它只是把第 1 次下发给底层控制器的目标 XY 坐标偏置了 `+5.5 cm`，机械臂按 MuJoCo 真实物理连续飞过去抓空，模拟现实中的手眼标定误差或初始定位漂移；桌面洗牌也只在每局 `reset()` 摆桌子并静置 10 步后完成，任务开始后零瞬移。
3. **Q：你们没有读仿真真值，2D 图片怎么得到 3D 坐标的？**
   - **A**：用 RGB-D 针孔相机几何反投影。VLM 在带 `0–100` 网格的单独全局 RGB 图上给出 2D 像素点，Python 取对齐深度图上该点 `5×5` 邻域有效中值深度加 `+2.5 cm` 表面到质心偏置，再用公开相机内参 $K$ 与外参 $T_{w,c}$ 反投影得到机械臂世界坐标 $[X, Y, Z]$ 并对 $Z$ 做桌面安全限幅，全程零仿真特权。
4. **Q：动作原语是 MuJoCo 自带的 API 吗？**
   - **A**：不是。LIBERO/robosuite 提供的是最底层单步控制接口 `env.step(action)`（底层为 `OSC_POSE` 末端增量伺服）；我们在 `control/motion_primitives.py` 里通过循环调用单步接口，自己封装了比例伺服、停滞早停、高空安全净空（`z ≥ 0.30 m`）、搬运滑脱快检与安全复位这一套动作原语。
5. **Q：Recovery 是 VLM 流式实时看视频帧触发的吗？**
   - **A**：不是流式喂视频（太慢且太费 Token），而是**事件驱动的关键节点静态快照验收**。动作执行期间全靠本地高频物理仿真；只在“抓完抬升（`after_grasp`，附带合法 `gripper_width` 线索）”和“放完撤回（`after_place`，纯视觉验收）”两个离散节点拍静态图调 1 次 VLM（加上初始/重定位和可选伺服，闭环单局总调用 `3–13` 次、各组均值 `5.4–6.5` 次）。只有搬运途中的滑脱快检是纯本地毫秒级监测 `gripper_width`。
6. **Q：这本质上是 VLM Tool Use 吗？和 Fast-RUA / PEAR 有什么区别？**
   - **A**：本质上属于 Robot-Use Agent（RUA）的零样本 Harness 路线。与 **PEAR**（VLM 直接输出 3D 末端位姿 EEF）不同，我们和 **Fast-RUA** 一样把 3D 几何计算和动作执行卸载给 Python 工具；区别在于 Fast-RUA 外挂了 SAM3 分割服务并做了大规模 SFT + 在线 GRPO RL 后训练让小模型自由多轮编排，而我们在零训练条件下依托通用 VLM 的零样本语义推理，用显式双阶段恢复状态机做安全护栏，实现低成本高确定性。
7. **Q：为什么开了腕部伺服的 `G5`（`93.3%`）反而比没开的 `G1`（`100%`）低了一局？**
   - **A**：这是非常真实的工程权衡。在 `seed=2`（CH 04）上腕部伺服确实通过 `dx = -20.8 mm` 对齐比 `G1` 少用 2 步完成恢复；但在 `seed=12`（`G5` Ep 13）上，伺服在 `clearance_z ≥ 0.24 m` 悬停（复位后实际可达 `≥ 0.30 m`）下连续 3 次向 `-X` 修正覆盖了原本准确的全局 RGB-D 定位（推测与悬停视角下的相机-指尖视差有关，待记录实际悬停位姿验证）。改进方式是在受控悬停高度下标定光轴零点 $(u_0, v_0)$ 而非默认图像中心 `(50, 50)`。
8. **Q：系统目前最大的局限是什么？**
   - **A**：主要有三点：（1）当前为 3-DoF 顶抓原语，未预测平面旋转角 `yaw`，面对细长或窄缝物体不如 6-DoF 灵活；（2）云端 VLM 单次约 4–5 秒，距离真机亚秒实时还需接入本地部署/推测解码；（3）腕部伺服需补齐悬停光轴偏置标定与局部深度包络约束。
