# 系统原理、代码全解与常见疑问白话说明书

> **阅读目标**：看完本文即可完全掌握本项目的技术原理、代码组织、核心概念边界、指标定义以及与前沿工作（Fast-RUA / PEAR）的异同，无需逐行读源码也能清晰讲透整个系统。

---

## 1. 一句话看懂我们在做什么

本项目在 **LIBERO（MuJoCo / robosuite）** 多物体干扰桌面场景中，实现了一套**零仿真特权、零模型训练（Zero-Shot）**的 **Robot-Use Agent（RUA）闭环控制与评测 Harness**：
- **感知侧（纯 RGB-D）**：不读 MuJoCo 内部物体真值，只用第三人称全局 RGB-D 相机 + 腕部 RGB 相机 + 公开相机标定参数 $(K, T_{w,c})$ + 合法机械臂本体状态（末端位姿、夹爪张开宽度）；
- **决策侧（多模态 VLM，`deepseek-flash`）**：采用**事件驱动静态快照验收**（不是流式视频），负责在 0–100 网格图上定位物体/容器，并在抓取后、放置后检查是否成功或发生哪类异常；
- **执行侧（`OSC_POSE` 动作原语 + 显式恢复状态机）**：在 robosuite 单步控制 API 之上手写封装了避障抓放与安全复位技能，一旦验收失败即按 5 类异常路由自主恢复，并靠失败记忆、防原地打转微扰和步数/重试上限确保收敛不死循环。

---

## 2. 端到端完整执行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Env as LIBERO / MuJoCo 仿真层<br/>(env/libero_env.py)
    participant Vis as 3D 几何反投影模块<br/>(control/vision_estimator.py)
    participant Agent as 闭环状态机<br/>(control/closed_loop_agent.py)
    participant VLM as 多模态大模型<br/>(control/vlm_client.py)
    participant MP as OSC_POSE 动作原语<br/>(control/motion_primitives.py)

    Agent->>Env: reset(seed) 物理参数缩放 + 6 物体碰撞安全洗牌 + 静置 10 步
    Env-->>Agent: Observation (Global RGB-D, Wrist RGB, K, T_w_c, eef_pos, gripper_width)

    Note over Agent,VLM: 阶段 1：初始场景定位（独立全局图 + 0-100 网格）
    Agent->>Vis: draw_coordinate_grid(global_rgb, max_dim=512)
    Agent->>VLM: ground_scene(instruction, gridded_global_rgb)
    VLM-->>Agent: JSON {target_xy_norm, goal_xy_norm, plan}
    Agent->>Vis: unproject_norm_xy_to_world(xy_norm, depth_m, K, T_w_c)
    Vis-->>Agent: 3D 世界坐标 est_target_xyz, est_goal_xyz

    Note over Agent,MP: 阶段 2：抓取执行 + 抓后双视角验收循环（最多 1+3 次）
    loop Grasp Attempt 1..4
        opt 可选腕部伺服 (G5)
            Agent->>MP: 高空悬停 (clearance_z≥0.24m) 拍摄十字准星腕部图
            Agent->>VLM: wrist_align(wrist_crosshair_rgb)
            VLM-->>Agent: 微调偏移 delta_world_xy
        end
        Agent->>MP: approach_grasp_and_lift(target_xyz + 仅首抓偏移 dx=+55mm)
        MP->>Env: 循环调用 step_osc(dpos, gripper) (~140 步纯本地仿真)
        Env-->>Agent: 抬升检验位姿观测 (含 gripper_width)
        Agent->>VLM: verify_state("after_grasp", clean_global+wrist, gripper_width)
        alt VLM 判定 GRASPED
            VLM-->>Agent: status=GRASPED -> 跳出抓取循环进入搬运
        else MISSED_GRASP / WRONG_OBJECT / MISALIGNED
            VLM-->>Agent: needs_recovery=True
            Agent->>MP: release_and_reset_pose() 松爪放下 + 抬升清空视野
            Agent->>VLM: ground_scene(..., feedback="上次在 [x,y] 失败原因")
            Agent->>Vis: 反投影新 3D 点 (若距上次失败 <1.5cm 则叠加防原地打转微扰)
        end
    end

    Note over Agent,MP: 阶段 3：高空避障搬运放置 + 放后双视角验收
    Agent->>MP: transport_and_place(goal_xyz, clearance_z=0.32m, 实时监测 gripper_width 防滑脱)
    MP->>Env: 循环调用 step_osc(...)
    Agent->>VLM: verify_state("after_place", clean_global+wrist)
    alt PLACED_SUCCESS
        VLM-->>Agent: 任务成功结束
    else STILL_HOLDING
        Agent->>MP: 重定位篮筐 -> 更低释放高度 + 更长张爪保持重试
    else DROPPED_OUTSIDE
        Agent->>MP: release_and_reset_pose() -> 独立重定位 -> 开启第 2 轮重抓周期
    end

    Agent->>Env: check_stage() 后台隐私评测计分 (0 / 50 / 100)
```

---

## 3. 全仓代码模块地图（想查实现细节直接定位到这里）

| 文件路径 | 核心职责 | 关键函数 / 类 | 关键默认参数与说明 |
|---|---|---|---|
| [`env/base.py`](../env/base.py) | 抽象环境基类与观测结构定义 | `Observation`、`TabletopEnv`、`EnvConfig` | 严格隔离公开观测与仿真隐私真值；`Observation` 不含任何物体真值坐标或掩码 |
| [`env/libero_env.py`](../env/libero_env.py) | LIBERO (MuJoCo) 仿真适配器 | `LiberoTabletopEnv`、`_shuffle_tabletop_objects()`、`_apply_physics_perturbations()`、`check_stage()`、`step_osc()` | 1. 懒加载 RGB-D 与缓存 $K, T_{w,c}$ 提速；<br/>2. 对合法输入槽位执行碰撞安全洗牌（`seed+10007`，物体间距 `≥9.5 cm`，距篮筐 `≥14 cm`；若抖动重试耗尽则退回合法基准槽位）；<br/>3. 仅解析 BDDL 目标计 `50` 分（抬升 `>4.5 cm`），抓干扰物严格计 `0` 分 |
| [`control/vision_estimator.py`](../control/vision_estimator.py) | 纯 RGB-D 2D→3D 定位模块 | `draw_coordinate_grid()`、`unproject_norm_xy_to_world()` | 网格图封顶 `512px` 省视觉 Token；`5×5` 邻域有效深度中值（`0.1m < d < 5.0m`）；目标表面内偏置 `+0.025 m`（篮筐 `+0.040 m`）；$Z$ 限幅 `[0.015, 0.25] m` |
| [`control/vlm_client.py`](../control/vlm_client.py) | 零依赖 OpenAI 兼容多模态 HTTP 客户端 | `VLMClient`、`ground_scene()`、`verify_state()`、`wrist_align()` | 持久 HTTP Keep-Alive 连接池；支持代理与自动重试；`verify_state()` 发送无多余网格遮挡的双视角干净图 + `gripper_width` 线索；记录延迟与 Token / 缓存命中统计 |
| [`control/motion_primitives.py`](../control/motion_primitives.py) | 基于 `step_osc` 封装的高层动作原语 | `MotionPrimitives`、`move_to()`、`move_above_avoiding_obstacles()`、`approach_grasp_and_lift()`、`transport_and_place()`、`release_and_reset_pose()` | 比例增益 `kp = 6.0`；安全净空高度 `z_clear ≥ 0.30 m`；停滞早停（连续 10 步位移 `<2 mm`）；搬运途中实时监测 `gripper_width < 0.006 m` 触发滑脱快检 |
| [`control/closed_loop_agent.py`](../control/closed_loop_agent.py) | 闭环控制状态机与原始单局 HUD 录屏 | `ClosedLoopAgent`、`AgentConfig`、`EpisodeResult`、`render_hud_frame()` | `max_grasp_retries = 3`、`max_place_retries = 1`、`max_total_steps = 12`；含失败记忆反馈、防原地打转微扰（`<1.5 cm` 触发 `±1.2 cm` XY / `-8 mm` Z）及 `retry_noop_env_done` 防护 |
| [`eval/run_15_episodes.py`](../eval/run_15_episodes.py) | 单组 15 局自动评测与断点续跑 | `run_experiment()`、`is_experiment_complete()` | 按 `(episode_idx, seed)` 原子写检查点支持 `--resume`；将程序异常隔离为 `EPISODE_ERROR` 不污染有效成功率 |
| [`eval/run_ablation.py`](../eval/run_ablation.py) | 5 组消融与物理压力实验编排器 | `define_groups()`、`format_comparison_markdown()` | 统一驱动 `G1`–`G5`，生成 [`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md) |
| [`eval/extract_failure_cases.py`](../eval/extract_failure_cases.py) | 恢复与失败时间线自动提取器 | `extract_case_analysis()` | 从 `ep_XX_seedY.jsonl` 和 `keyframes/` 生成每组的 `case_analysis.md` |
| [`eval/build_demo_video.py`](../eval/build_demo_video.py) | 2–3 分钟演示视频自动编译器 | `compile_demo_video()`、`_crop_burned_in_hud()`、`_probe_video_hud_runs()` | O(1) 内存流式渲染；自动裁掉原始 MP4 上下内嵌 HUD 消除双层字幕；基于真实相位切帧精确对齐动作/冻帧与去剧透胶囊；`--strict-duration` 强制锁定 `120–180 s` |

---

## 4. 7 个最容易被问倒的核心概念（白话全解）

### 4.1 什么是“开环” vs “闭环”？
- **开环（`G2_open_loop_no_recovery`）**：不是“完全不用相机”，而是**高层任务执行层开环**——开局调用 1 次 VLM 算出物体和篮筐坐标后，机械臂按固定剧本 `抓 → 抬 → 搬 → 松手` 一条路走到黑，**中间不管抓没抓到、抓没抓错、掉没掉，绝不验收也不重来**。
- **闭环（`G1 / G3 / G4 / G5`）**：每完成一个关键动作（抓完抬起 / 放完撤回），立刻用相机+本体夹爪宽度回头验收；不对就复位、重定位、重试，形成“感知 → 执行 → 验收反馈 → 纠错重执行”的闭环。

### 4.2 动作原语是 MuJoCo 自带的 API 吗？
- **不是**。整个软件栈分 4 层：
  1. **MuJoCo**：底层物理引擎（只算碰撞、重力、摩擦和关节力矩）；
  2. **robosuite / LIBERO (`OSC_POSE`)**：提供单步控制 API `env.step(action)`（每步把机械臂末端挪动极小一段距离并换算为 7 关节力矩）；
  3. **动作原语（我们自己在 `control/motion_primitives.py` 手写封装）**：用循环连续调用几十～上百次单步 `step_osc()`，叠加比例伺服、停滞早停、安全抬升净空（`z ≥ 0.30 m`）和搬运滑脱快检，封装成 `move_to`、`move_above_avoiding_obstacles`、`approach_grasp_and_lift`、`transport_and_place`、`release_and_reset_pose`；
  4. **VLM + 闭环状态机（`control/closed_loop_agent.py`）**：像搭积木一样组合调用这些动作原语。

### 4.3 2D 图片怎么得到 3D 世界坐标？（为什么零特权？）
单靠普通 2D 彩图无法确定深度，系统采用 **RGB-D 针孔相机几何反投影**：
1. 给全局彩色图画 `0–100` 网格，单独发给 VLM（不拼腕部图，避免拼接图导致 VLM 横坐标减半误读），VLM 报出 2D 归一化坐标 `(x_norm, y_norm)` → 映射为像素 `(u, v)`；
2. 在逐像素对齐的真实米制深度图上，取 `(u, v)` 周围 `$5\times 5$` 邻域有效深度中值 $z_m$（抗边缘噪点），再沿视线加 `+2.5 cm` 表面到质心偏置得 $z_{\text{eff}} = z_m + 0.025\,\text{m}$；
3. 用公开相机内参矩阵 $K$ 还原相机坐标系 3D 点：$\mathbf{p}_c = z_{\text{eff}} K^{-1}[u, v, 1]^T$；
4. 用公开相机外参矩阵 $T_{w,c}$ 转换到机械臂世界坐标系：$\mathbf{p}_w = (T_{w,c}[\mathbf{p}_c; 1])_{0:3}$，并将 $Z$ 限幅在合法桌面范围 `[0.015, 0.25] m`。
- 整个过程与真实 Intel RealSense 等深度相机完全一致，**零读取 MuJoCo 内部物体真值**。

### 4.4 需要 Recovery 的错误是怎么制造的？首抓偏移是“瞬移”吗？
- **完全不是瞬移！** 全程物体与机械臂严格遵守 MuJoCo 连续物理运动。
- 异常来源分两层：
  1. **主动可控扰动（确保 5 组公平可复现）**：
     - **桌面 6 物体碰撞安全洗牌**（仅在每局 `reset()` 摆桌子并静置 10 步时完成，任务开始后零瞬移）；
     - **首抓 `+55 mm X` 偏移**：仅在每局第 1 次尝试抓取时，把发给底层控制器的目标 X 坐标偏置 `+0.055 m`（模拟手眼标定残差/初始定位漂移），机械臂真实连续走偏并抓空（从第 2 抓起偏移归零）；
     - **`G4` 物理参数压力**：把滑动摩擦缩至 `0.35x`、物体质量与转动惯量翻倍至 `2.0x`。
  2. **零人为干预自然涌现的真实次生错误**：第 2 抓及放置阶段人为偏移均为 `0`，但实验中依然真实出现了无偏移误抓牛奶盒（`G1 Ep 08`、`G4 Ep 10`）、低摩擦重物夹持滑脱（`G4 Ep 09`）及搬运途中真实滑脱掉落（`G3 Ep 01`），充分验证恢复机制并非特化脚本。

### 4.5 Recovery 是 VLM 流式实时接收视频帧触发的吗？
- **不是流式收图！** 每帧调 VLM 既慢（4–5 秒/次）又极其耗费 Token。
- 本系统采用 **“事件驱动的关键节点静态快照验收”**：
  - 动作执行期间（每轮约 100–160 步仿真）纯本地高频运行，**0 次 VLM 调用**；
  - 仅在 **抓完抬起（`after_grasp`，附带合法 `gripper_width` 线索）** 和 **放完撤回（`after_place`，纯视觉验收）** 两个离散节点拍 1 张静态图调 1 次 VLM（加上初始/重定位及可选腕部伺服，闭环单局总调用次数范围 `3–13` 次、各组均值 `5.40–6.53` 次）；
  - 唯一“实时高频监测”的是搬运原语中纯本地毫秒级读取 `gripper_width`，一旦物体半路滑脱立刻中止搬运交回 VLM 重抓。

### 4.6 显式恢复状态机的 5 个核心护栏是什么？
1. **抓后/放后必验**：两道强制质检关卡，未确认 `GRASPED` 不搬运，未确认 `PLACED_SUCCESS` 不算完；
2. **5 类异常显式路由**：`MISSED_GRASP` / `WRONG_OBJECT` / `MISALIGNED` → 松爪安全复位再重定位重抓；`STILL_HOLDING` → 原地更低释放+更长张爪重试；`DROPPED_OUTSIDE` → 复位重定位开启新一轮重抓；
3. **失败记忆反馈**：把上一轮失败坐标与原因写进重定位提示词，引导 VLM 避开历史错误点；
4. **防原地打转微扰（`anti_stuck_exploration`）**：若新定位点距上次失败点 `<1.5 cm`，自动叠加有界小偏置（`±1.2 cm` XY / `-8 mm` Z）打破局部死局；
5. **硬性终止上限**：单轮最多重抓 3 次、放置最多重试 1 次、整局最多 12 高层步，100% 杜绝死循环。

### 4.7 与前沿 RUA 工作（Fast-RUA / PEAR）的准确对比

| 对比维度 | **本项目（Zero-Shot RUA Harness）** | **Fast-RUA** | **PEAR** |
|---|---|---|---|
| **3D 坐标来源** | VLM 报 2D 网格点 → Python RGB-D 针孔反投影 | 外挂 **SAM3** 分割服务 + 深度测 3D 包围盒/朝向 | VLM 看图后**直接文本/JSON 输出 3D 末端位姿（EEF）** |
| **动作空间粒度** | 3-DoF 高空避障抓取/放置/复位技能原语 | 细粒度 6-DoF `goto(xyz,p,y,r)`、`arc`、`gripper` | 目标 3D EEF 位姿交给底层 IK/控制器 |
| **恢复编排方式** | 显式双阶段验收与 5 类异常恢复状态机 | 模型多轮对话自由调用 `look()` / `measure()` / `goto()` | 端到端多轮视觉推理更新目标 EEF |
| **是否需要训练** | **零训练（Zero-Shot）**，直接接通用 VLM API | 需要大规模专家 **SFT + 在线 GRPO RL 后训练** | 需要专门 **Post-Training** 教会 3D 空间坐标输出 |
| **适用定位** | 轻量、低成本、高确定性的桌面 Pick-and-Place 闭环验证 | 本地 `<1s` 亚秒实时、长程 6-DoF 通用操作与真机部署 | 端到端无技能库约束的通用具身 Agent 训练引擎 |

---

## 5. 核心指标计算公式与日志字段词典

### 5.1 为什么 `G1` 任务成功率 `100.0%`，而恢复成功率是 `83.3%`？
- **任务成功率（`success_rate`）** = `成功完成的局数 / 有效总局数`。`G1` 15 局全部放进篮筐，所以是 `15 / 15 = 100.0%`。
- **恢复成功率（`recovery_success_rate`）** = `单次恢复后直接转为成功的次数 / 触发恢复的总次数`。历史基准（`bd42397`）在 `G1` 15 局原始日志中记录了 **18 次**触发与 **15 次**成功（`15 / 18 = 83.3%`）。需要特别说明的是：该原始计数包含 `G1` Ep 01 在首次释放已使 LIBERO 置位 `_done=True` 后的一次 `STILL_HOLDING` 仿真空操作重试；若扣除该空操作，真实物理恢复统计为 **`14 / 17 = 82.4%`**（其中 **11 局**经 1 次物理恢复救回，Ep 03 / Ep 08 / Ep 12 **3 局**经第 2 次物理恢复救回，另有 Ep 01 首放即成功无需物理恢复）。当前 `HEAD` 代码已加入 `retry_noop_env_done` 防护，后续新跑实验不会再将环境终止后的空重试计入恢复率。
- **`G2` 恢复率为何记为 `N/A (0/0)`**：开环组从不触发恢复（`recovery_triggers = 0`），分母为 0，在报告、汇总表与视频片尾卡中规范记为 `N/A`。

### 5.2 双粒度步数 `Avg Steps (HL / Sim)` 是什么？
- **HL (`steps`)**：高层动作/规划步数（每次抓取尝试、复位重定位、搬运放置各计 1 步，例如一次抓空再重抓入篮通常是 `4` 步）。
- **Sim (`sim_steps`)**：底层 MuJoCo 实际执行的 `step_osc()` 物理控制总步数（例如 `G1` 平均 `464` 步，约合 `23.2 s` 仿真物理时间）。

### 5.3 原始日志字段速查
- **`logs/<exp_id>/summary.json`**：
  - `metadata`：完整实验配置、代码 commit（`bd42397`）、固定 LIBERO commit（`8f1084e`）、运行时间戳。
  - `summary`：汇总指标（`success_rate`、`avg_stage_score`、`avg_steps`、`avg_sim_steps`、`avg_vlm_calls`、`avg_duration_sec`、`avg_vlm_time_sec`、`avg_sim_time_sec`、`avg_tokens_per_episode`、`total_cached_tokens`、`total_image_upload_kb`、`recovery_triggers`、`recovery_successes`、`recovery_success_rate`）。
  - `episodes[]`：逐局明细，含 `init_layout`（洗牌后目标与篮筐初始 XY）、`vlm_latency_mean_s / p50 / p95 / max`、`prompt_tokens / completion_tokens / cached_tokens / reasoning_tokens`、`failure_reason`。
- **`logs/<exp_id>/ep_XX_seedY.jsonl`**：按时间顺序每行一条 JSON 事件，包含 `visual_grounding`、`verify_grasp`、`recovery_action`、`wrist_visual_servo`、`verify_place` 或 `after_grasp_open_loop`，完整留存每次坐标估计、夹爪宽度、`sim_lifted` 与 VLM 原文 `observation / status / reason`。
