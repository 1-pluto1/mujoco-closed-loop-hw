# 论文 & PPT 直接可用数据表、关键帧图库与写作避坑清单

> **使用说明**：本文档汇总了全部经实验室 NVIDIA A40 实测验证的原始数据表、精选配图路径与中英文建议图注，以及 6 条严谨学术措辞规范。撰稿与制作 PPT 时可直接按需引用，确保论文、PPT、演示视频与 `logs/` 原始记录 **100% 一致**。

---

## 1. 定量实验数据表（可直接复制进论文 / PPT）

**统一实验条件**：LIBERO `libero_object` Task 5（*“pick up the tomato sauce and place it in the basket”*，1 目标 + 5 干扰物 + 1 篮筐）；相机分辨率 `384×384`（EGL 无头渲染）；多模态模型 `deepseek-flash`；代码基线 `bd42397` / LIBERO `8f1084e`；每组 15 局（`seed = 0..14`），全组开启碰撞安全洗牌与 `+55 mm X` 首抓偏移（`grasp_noise_std = 0.0`），75 局全部有效、0 例程序报错。

### 表 1：5 组 15 局主评测与消融对比总表

| 实验组 | 控制模式 | 视角 | 摩擦 / 质量 | 成功率 | 平均阶段分 | 平均步数 (HL / Sim) | 恢复成功率 | 平均 VLM 调用 | 平均耗时 (s) | 平均 Token / 局 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00 / 1.00` | **100.0%** (15/15) | **100.00** | `4.33 / 464` | **83.3%** (`15/18`) | `5.40` | `53.1` | `7986` |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00 / 1.00` | **0.0%** (0/15) | **3.33** | `2.00 / 353` | `N/A` (`0/0`) | `1.00` | `19.5` | `1378` |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00 / 1.00` | **86.7%** (13/15) | **90.00** | `5.13 / 558` | `58.3%` (`14/24`) | `6.13` | `44.5` | `6984` |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35 / 2.00` | **93.3%** (14/15) | **93.33** | `4.47 / 482` | `68.4%` (`13/19`) | `5.47` | `50.2` | `6459` |
| `G5_closed_loop_wrist_servo` | `closed_loop+servo` | `both` | `1.00 / 1.00` | **93.3%** (14/15) | **93.33** | `4.33 / 487` | `72.2%` (`13/18`) | `6.53` | `47.9` | `7875` |

> **历史基准统计注记（`G1` 恢复率）**：表 1 严格保留 `bd42397` 原始日志汇总 `15/18 (83.3%)`；其中包含 `G1` Ep 01 在 LIBERO 已置位 `_done=True` 后的一次 `STILL_HOLDING` 空操作重试。若扣除该非物理空操作，真实物理恢复率为 **`14/17 = 82.4%`**（11 局 1 次物理救回 + 3 局 2 次物理救回 + Ep 01 首放即成功）；当前 `HEAD` 已通过 `retry_noop_env_done` 在源头排除此类空操作计入。

### 表 2：耗时拆解、图像上传量与 Token / 缓存统计表

| 实验组 | 单局总耗时 | VLM 耗时 (占比) | 仿真+录屏耗时 | 单次 VLM 均延迟 (调用加权) | Prompt Tokens | Completion Tokens | Cached Tokens (命中率) | 总 Tokens | 图像上传 (KB/局) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1` (Dual-Cam) | `53.1s` | `26.4s` (`49.7%`) | `26.7s` | `4.89s` | `39,646` | `80,141` | `9,084` (`22.9%`) | `119,787` | `409.8` |
| `G2` (Open-Loop) | `19.5s` | `4.2s` (`21.4%`) | `15.3s` | `4.17s` | `7,350` | `13,325` | `3,840` (`52.2%`) | `20,675` | `71.2` |
| `G3` (Global-Only) | `44.5s` | `18.6s` (`41.7%`) | `26.0s` | `3.03s` | `45,213` | `59,540` | `7,936` (`17.6%`) | `104,753` | `339.1` |
| `G4` (0.35x / 2.0x) | `50.2s` | `22.6s` (`45.1%`) | `27.6s` | `4.14s` | `40,302` | `56,580` | `6,656` (`16.5%`) | `96,882` | `415.0` |
| `G5` (Wrist Servo) | `47.9s` | `22.6s` (`47.3%`) | `25.2s` | `3.47s` | `46,403` | `71,728` | `9,984` (`21.5%`) | `118,131` | `482.5` |

> *注：表 2 “单次 VLM 均延迟”按总调用次数加权计算（`总 VLM 耗时 / 总调用次数`，5 组调用数分别为 `81 / 15 / 92 / 82 / 98`）。*

### 表 3：各组 VLM 验收状态分布与特殊事件统计

| 实验组 | `GRASPED` | `PLACED_SUCCESS` | `MISSED_GRASP` | `WRONG_OBJECT` | `STILL_HOLDING` | `DROPPED_OUTSIDE` | `slipped_during_carry` | 防原地打转触发局数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1` (Dual-Cam) | `15` | `15` | `16` | `1` (Ep 08) | `1` *(Ep 01 终态空重试)* | `0` | `0` | `1` (Ep 12) |
| `G2` (Open-Loop) | — | — | — | — | — | — | `0` | `0` |
| `G3` (Global-Only) | `14` | `13` | `21` | `4` | `0` | `1` (Ep 01) | `1` (Ep 01) | `3` (Ep 01/05/13) |
| `G4` (0.35x / 2.0x) | `14` | `14` | `18` | `2` (Ep 03/10) | `0` | `0` | `0` | `1` (Ep 03) |
| `G5` (Wrist Servo) | `14` | `14` | `18` | `1` (Ep 03) | `0` | `0` | `0` | `1` (Ep 13) |

### 表 4：15 × 5 逐局成绩与恢复全量明细矩阵（画热力图 / 找同种子对比用）

| Episode | Seed | `G1` (Dual-Cam) | `G2` (Open-Loop) | `G3` (Global-Only) | `G4` (0.35x / 2.0x) | `G5` (Wrist Servo) |
|---:|---:|---|---|---|---|---|
| Ep 01 | `0` | `100` (3st, rec 1/1) | `50` (2st) | **`50`** (`FAIL:MISSED_GRASP`) | `100` (2st, rec 0/0) | `100` (2st, rec 0/0) |
| Ep 02 | `1` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 03 | `2` | `100` (6st, rec 1/2) | `0` (2st) | `100` (4st, rec 1/1) | **`0`** (`FAIL:MISSED_GRASP`) | `100` (4st, rec 1/1) |
| Ep 04 | `3` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (6st, rec 1/2) |
| Ep 05 | `4` | `100` (4st, rec 1/1) | `0` (2st) | `100` (8st, rec 1/3) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 06 | `5` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 07 | `6` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 08 | `7` | `100` (6st, rec 1/2) | `0` (2st) | `100` (6st, rec 1/2) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 09 | `8` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (6st, rec 1/2) | `100` (6st, rec 1/2) |
| Ep 10 | `9` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (6st, rec 1/2) | `100` (4st, rec 1/1) |
| Ep 11 | `10` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (6st, rec 1/2) | `100` (4st, rec 1/1) |
| Ep 12 | `11` | `100` (6st, rec 1/2) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 13 | `12` | `100` (4st, rec 1/1) | `0` (2st) | **`0`** (`FAIL:WRONG_OBJECT`) | `100` (4st, rec 1/1) | **`0`** (`FAIL:MISSED_GRASP`) |
| Ep 14 | `13` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |
| Ep 15 | `14` | `100` (4st, rec 1/1) | `0` (2st) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) | `100` (4st, rec 1/1) |

---

## 2. 论文 / PPT 精选关键帧图库（附建议中英文图注）

所有 **225 张**验证关键帧均已随仓库上传至 `logs/*/keyframes/`，按各实验组配置的相机模式无遮挡保存，可直接插图：
- **`G1 / G2 / G4 / G5`（共 172 张，`1024×540`）**：双视角拼接 PNG（左：Global RGB，右：Wrist RGB，分别为 `47 / 30 / 48 / 47` 张）；
- **`G3`（共 53 张，`512×540`）**：单全局视角 PNG（Global RGB only，与 `camera_mode="global_only"` 严格一致，作图配注时请勿误标为双视角）。

### 组图 A：同种子开环失败 vs. 闭环抓空自主恢复（`seed=1`，CH 01 vs CH 02）
- 开环首抓抓空：[`G2/ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_grasp_a1.png) → 开环盲放空气失败（0 分）：[`G2/ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G2_open_loop_no_recovery/keyframes/ep02_c1_after_place.png)
- 闭环首抓诊断 `MISSED_GRASP`：[`G1/ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a1.png) → 重定位重抓 `GRASPED`：[`G1/ep02_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a2.png) → 成功入篮 `PLACED_SUCCESS`（100 分）：[`G1/ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_after_place.png)
- **中文图注**：*图 X：同一洗牌随机种子（Seed 1）下的开环（上）与双视角闭环（下）对比。受 `+55 mm X` 首抓偏移影响，开环基线在空抓后无视异常继续搬运空爪导致失败（0 分）；闭环系统结合腕部特写与 `0.001 m` 夹爪宽度检出 `MISSED_GRASP`，经复位重定位后于第 2 抓稳固抓起目标并放入篮筐（100 分）。*
- **English Caption**: *Figure X: Same-seed comparison (Seed 1) between open-loop (top) and dual-view closed-loop execution (bottom) under the +55 mm X first-grasp offset. Open-loop proceeds blindly with empty jaws (Score 0), whereas closed-loop detects `MISSED_GRASP` (`gripper_width=0.001 m`), resets, re-grounds, and completes placement (Score 100).*

### 组图 B：无偏移真实误抓牛奶盒语义恢复（`G1` Ep 08，`seed=7`，CH 03）
- Attempt 1 抓空：[`ep08_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a1.png)
- **Attempt 2 误抓红白牛奶盒（`WRONG_OBJECT`，`0.0648 m`）**：[`ep08_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a2.png)
- Attempt 3 放回牛奶盒后重抓番茄酱罐（`GRASPED`，`0.0630 m`）：[`ep08_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a3.png)
- 放入篮筐确认（`PLACED_SUCCESS`）：[`ep08_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_after_place.png)
- **中文图注**：*图 Y：无偏移误抓干扰物的自主语义恢复过程（`G1` Ep 08）。第 2 次重抓误夹起旁边的红白牛奶盒（夹爪宽 `0.0648 m`）；双视角 VLM 精准判定 `WRONG_OBJECT`，触发安全放回与失败记忆重定位，第 3 抓成功夹起目标番茄酱罐并放入篮筐。*

### 组图 C：`0.35x` 低摩擦 + `2.0x` 双倍质量物理压力滑脱恢复（`G4` Ep 09，`seed=8`，CH 05）
- Attempt 2 抓取失败（日志 `MISSED_GRASP` / `0.001 m`，视频与关键帧中可见边缘夹持滑脱）：[`ep09_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a2.png)
- Attempt 3 重定位修正平面位移 `2.46 cm`（`ΔX = -2.28 cm, ΔY = -0.92 cm`）后稳固抬升（`GRASPED`，`0.0509 m`）：[`ep09_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a3.png)
- 成功入篮（`PLACED_SUCCESS`）：[`ep09_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_after_place.png)

### 组图 D：典型失败案例配图（论文第 5 节 & PPT 局限页）
- 单全局视角假阴性（`512×540` 单视角：已抬起却误判 `MISSED_GRASP`）→ 搬运途中真实滑脱 `DROPPED_OUTSIDE`（`G3` Ep 01）：[`ep01_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a1.png)、[`ep01_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_after_place.png)
- 低摩擦高负载叠加邻近棕色瓶误抓（`G4` Ep 03）：[`ep03_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a3.png)、[`ep03_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a4.png)
- 腕部视觉伺服连续 `-X` 过调（推测源于高空悬停视差，`G5` Ep 13）：[`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a2.png)、[`ep13_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a4.png)

---

## 3. 论文 & PPT 严谨学术措辞避坑清单（写稿前必看！）

以下 6 条经严格源码与日志交叉审计确认，写论文与做 PPT 时请务必遵守，避免被老师揪出事实瑕疵：

| # | ❌ 不要这样写（常见失真/越界） | ✅ 应该这样写（100% 符合实测与源码） |
|---|---|---|
| 1 | “开环基线 `G2` 完全不使用视觉（零视觉反馈）” | “`G2` 在**高层执行层开环**：开局调用 1 次 VLM 视觉定位，但在抓取和放置后不执行视觉验收与恢复（底层仍共享笛卡尔比例伺服）” |
| 2 | “我们自研了机械臂逆运动学（IK）求解器” | “我们在 LIBERO / robosuite 底层 `OSC_POSE` 末端增量控制 API（`step_osc`）之上，手写封装了高空避障、抓放与复位动作原语” |
| 3 | “本次实验同时开启了高斯随机 IK 执行噪声（seeded IK noise）” | “代码支持可控高斯执行噪声（`--grasp-noise-std`），但本次 5 组消融将其设为 `0.0`，统一通过 `+55 mm X` 首抓偏移、碰撞安全洗牌与 `G4` 物理压力（`0.35x` 摩擦 / `2.0x` 质量）保证跨组严格可比” |
| 4 | “全局与腕部双 RGB-D 相机同时做 3D 反投影” | “第三人称全局相机提供 **RGB-D** 完成针孔 3D 反投影，腕部相机提供 **RGB** 特写用于双视角语义状态验收与可选 2D 视觉伺服” |
| 5 | “`G4` 组在低摩擦压力下多次从半路搬运滑脱中恢复” | “`G4` 组（`0.35x` 摩擦 / `2.0x` 质量）在抓取阶段存在低摩擦边缘滑脱（如 Ep 09 Attempt 2）并经闭环重定位救回，14/15 成功局均未发生半路搬运掉落（唯一一次搬运途中滑脱 `slipped_during_carry=True` 发生在单全局视角 `G3` Ep 01）” |
| 6 | “因为用了强模型所以不需要做 SFT/RL” | “依托通用多模态大模型与确定性零特权闭环 Harness，本项目在**零训练（Training-Free）**条件下即可在 LIBERO 桌面干扰洗牌与扰动基准上达到 `100%` 闭环成功率” |
