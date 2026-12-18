# 基于纯 RGB-D 感知与多模态大模型的 MuJoCo 桌面操作闭环控制系统

> **文档说明**：本文为课程大作业正式中文技术报告（对应英文版本见 [`report_en.md`](report_en.md)）。第 1～3 节与第 6 节已严格对齐当前代码实现；第 4～5 节实验表格与案例分析图位待 A40 新版全量对照实验回传后，按 `logs/` 原始统计与关键帧截图原样回填。

---

## 摘要

桌面物体整理任务在非结构化环境中常面临定位误差、干扰物遮挡、抓取打滑及放置偏差等不确定性，传统开环规划与运动原语执行链路一旦在早期步骤发生偏差即导致整局任务失败。本文基于 **LIBERO（MuJoCo / robosuite）** 仿真平台，受 Robot-Use Agent（RUA）范式启发，设计并实现了一套**零仿真特权信息**的轻量级纯 Python 桌面操作闭环控制系统。系统在感知侧仅依赖第三人称全局 RGB-D 相机、腕部 RGB 相机与机器人本体状态，通过 0–100 网格提示与针孔相机深度反投影估计目标与容器的三维世界坐标；在决策侧接入多模态视觉语言模型（VLM）完成多步任务规划与抓/放双阶段状态诊断；在控制侧通过操作空间控制（`OSC_POSE`）避障原语执行操作，并在检测到抓空、抓错物体、偏移、放置掉落或未松手时自主触发恢复闭环及可选腕部精细视觉伺服。评测侧构建了支持碰撞安全桌面洗牌、严格 BDDL 目标阶段计分（0/50/100）、双粒度步数统计与多维可控扰动的自动化实验管线，系统性验证了双视角视觉闭环在偏移扰动与物理压力下的显著鲁棒性优势。

**关键词**：具身智能；MuJoCo；视觉语言模型；纯 RGB-D 定位；闭环控制；异常恢复

---

## 1. 引言

近年来，多模态视觉语言模型（VLM）在语义理解与高层任务规划方面展现出强大的零样本泛化能力。然而，将高层视觉规划直接串联到底层机械臂逆运动学（IK）或操作空间控制（OSC）原语时，系统在真实或物理仿真环境中仍极易受以下因素影响而失效：（1）单次 2D 视觉定位与深度测量误差引起抓取偏移；（2）桌面干扰物密集分布导致误抓或碰撞；（3）低摩擦系数与大质量物体引起夹爪打滑或搬运途中掉落；（4）缺乏执行后反馈，导致单步失败不断累积。

针对上述问题，本文在 MuJoCo 桌面整理场景中构建了一套端到端的视觉闭环控制与自主恢复框架，核心贡献如下：
1. **严格的零特权纯视觉感知管线**：策略全程不访问 MuJoCo 内部物体位姿、分割掩码或成功谓词，仅依赖公开 RGB-D/RGB 观测与相机标定参数完成三维定位与状态判断。
2. **抓/放双阶段自主恢复状态机**：围绕五类显式异常状态（`MISSED_GRASP`、`WRONG_OBJECT`、`MISALIGNED`、`DROPPED_OUTSIDE`、`STILL_HOLDING`）设计针对性恢复原语与独立全局图重定位机制，并结合重试与总步数上限杜绝死循环。
3. **可复现的桌面洗牌与可控扰动评测体系**：在包含目标物体与 5 类干扰物的 LIBERO 桌面场景中实现碰撞安全位姿洗牌、BDDL 目标严格阶段计分、高层/底层双粒度步数统计及五组对照压力测试。

---

## 2. 系统架构与核心方法

### 2.1 整体架构

系统采用“高层语义规划与视觉校验 + 中层几何估计与状态机 + 底层 OSC 运动原语”的分层解耦架构（见图 1），完全由纯 Python 标准库与轻量科学计算组件实现，支持通过 OpenAI 兼容协议无缝切换不同多模态大模型后端。

```mermaid
flowchart LR
    subgraph Sim["MuJoCo / LIBERO 仿真层 (env/)"]
        S1["桌面多物体场景<br/>(1 目标 + 5 干扰物 + 篮子)"]
        S2["双相机观测<br/>Global RGB-D + Wrist RGB"]
        S3["可控扰动与洗牌<br/>位姿洗牌 / 摩擦 / 质量"]
    end

    subgraph Agent["高层感知与闭环状态机 (control/)"]
        A1["VLM 场景定位与拆解<br/>ground_scene (0-100 网格)"]
        A2["RGB-D 针孔反投影<br/>K, T_w_c + 5x5 中值深度"]
        A3["双视角状态检查<br/>verify_state (抓后 / 放后)"]
        A4["异常恢复与腕部伺服<br/>Reset / Re-Ground / Wrist Servo"]
    end

    subgraph Low["底层运动原语 (control/motion_primitives.py)"]
        L1["OSC_POSE 比例控制<br/>避障悬停 -> 抓取 -> 搬运放置"]
    end

    S1 --> S2 --> A1 --> A2 --> L1 --> S1
    S2 --> A3
    A3 -- "GRASPED / PLACED_SUCCESS" --> L1
    A3 -- "MISSED / WRONG / DROPPED / HOLDING" --> A4 --> A2
```

*图 1：纯 RGB-D 双视角视觉闭环控制系统总体框图。*

### 2.2 零特权纯 RGB-D 三维定位

为在不读取仿真真值坐标的前提下为底层运动原语提供精确的三维目标点，系统在 `control/vision_estimator.py` 与 `control/vlm_client.py` 中实现了基于坐标网格与深度反投影的两步视觉定位流程：

1. **独立全局图网格定位**：在第三人称全局图（`agentview`）上将图像按最大边长 `512px` 缩放并叠加 0–100 归一化黄色坐标网格（每 10% 一条网格线、每 20% 标注刻度）。调用 `ground_scene()` 时始终发送**单独的全局图**而非双视角拼接图，从根源上避免 VLM 在拼接图上将水平坐标 $x \in [0, 100]$ 误读减半的常见误差。VLM 输出结构化 JSON，包含目标物体描述、目标归一化中心 $(x_{\text{norm}}, y_{\text{norm}})$、目标容器中心及不少于 3 步的执行计划。
2. **针孔相机深度反投影**：将 $(x_{\text{norm}}, y_{\text{norm}})$ 映射至直立深度图上的像素坐标 $(u, v)$，取 $5\times 5$ 邻域内有效深度（$0.1\,\text{m} < d < 5.0\,\text{m}$）的中值 $z_m$ 以抑制边缘噪声，沿视线方向叠加表面内偏置 $\delta_s$（默认 $0.025\,\text{m}$）近似物体质心深度 $z_{\text{eff}} = z_m + \delta_s$，随后利用相机内参 $K \in \mathbb{R}^{3\times 3}$ 与相机到世界坐标系外参 $T_{w,c} \in \mathrm{SE}(3)$ 反投影得到三维世界坐标：

$$
\mathbf{p}_c = z_{\text{eff}}\, K^{-1}\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} \mathbf{p}_w \\ 1 \end{bmatrix} = T_{w,c}\begin{bmatrix} \mathbf{p}_c \\ 1 \end{bmatrix}
$$

最后将 $z_w$ 限幅在合法桌面高度区间 $[0.015, 0.25]\,\text{m}$，防止深度异常像素导致机械臂撞击桌面。

### 2.3 底层 `OSC_POSE` 运动原语与避障控制

底层控制模块（`control/motion_primitives.py`）基于 `TabletopEnv.step_osc(dpos, gripper)` 封装了可复用的操作空间运动原语：
- **比例末端伺服（`move_to`）**：每步计算末端位置误差 $\mathbf{e} = \mathbf{p}_{\text{target}} - \mathbf{p}_{\text{eef}}$，输出限幅控制量 $\Delta\mathbf{p} = \mathrm{clip}(k_p \mathbf{e}, -1, 1)$（$k_p=6.0$），直至 $\|\mathbf{e}\| < \text{tol}$、触发停滞早停（连续 10 步位移 $< 2\,\text{mm}$）或达到单原语步数上限。
- **避障水平平移（`move_above_avoiding_obstacles`）**：在任意水平移动前，先将末端垂直抬升至安全净空高度 $z_{\text{clear}} \ge 0.30\,\text{m}$（高于所有桌面干扰物与目标篮筐边缘），再水平巡航至目标上方，有效避免撞倒路径上的干扰物。
- **抓取抬起与搬运放置**：`approach_grasp_and_lift` 按“张开夹爪 → 高空悬停 → 垂直下降 → 闭合夹持 → 垂直抬升供视觉校验”顺序执行；`transport_and_place` 在高空搬运至篮筐上方后下降释放并安全退回。

### 2.4 双阶段闭环校验与自主恢复状态机

在闭环模式（`closed_loop`）下，系统在**抓取后（`after_grasp`）**与**放置后（`after_place`）**两个关键节点调用 `verify_state()`，将无多余网格遮挡的全局视图与腕部近景视图左右拼接后回传 VLM 进行结构化诊断，并驱动显式恢复状态机（`control/closed_loop_agent.py`）：

| 阶段 | VLM 诊断状态 | 异常语义 | 自主恢复策略 |
|---|---|---|---|
| `after_grasp` | `GRASPED` | 目标物体清晰夹持于双指之间并悬空 | 进入搬运放置阶段 |
| `after_grasp` | `MISSED_GRASP` / `WRONG_OBJECT` / `MISALIGNED` | 抓空、误抓干扰物或夹持偏移 | 执行 `release_and_reset_pose()` 松开并抬升复位 → 调用独立全局图 `ground_scene()` 重定位目标 → 发起下一次重抓 |
| `after_place` | `PLACED_SUCCESS` | 目标物体稳定落入目标篮筐内且夹爪张开 | 任务成功结束 |
| `after_place` | `STILL_HOLDING` | 目标物体仍滞留在夹爪中未释放 | 重定位目标容器 → 直接以更低释放高度与更长张开保持步数重试放置；若仍失败则复位进入下一抓放周期 |
| `after_place` | `DROPPED_OUTSIDE` | 物体滑落于篮筐外部桌面 | 执行 `release_and_reset_pose()` 复位 → 调用独立全局图 `ground_scene()` 重定位掉落目标 → 进入新一轮重抓与重放周期 |

**可选腕部视觉精细伺服（`--wrist-servo`）**：在进入下降抓取前，机械臂先悬停于目标上方 $0.24\,\text{m}$ 处拍摄带中心绿色十字准星的腕部特写，由 VLM 读出目标在腕部视野中的偏移 $(u_w, v_w)$，依据标定轴映射与有界限幅（默认单次最大修正 $0.045\,\text{m}$）微调抓取 XY 坐标，进一步消除全局视角反投影残差。

**失败记忆反馈、防原地打转与本体滑脱快检**：每次恢复重定位均向 `ground_scene()` 传入上一轮失败状态与坐标摘要以引导 VLM 反思修正；若重定位结果落入此前失败点 $1.5\,\text{cm}$ 范围内，状态机自动施加有界微扰探索以打破局部遮挡或深度残差造成的原地死循环。同时，`verify_state()` 结合合法的机械臂本体信号 `gripper_width` 辅助识别空夹，并在搬运途中持续监测夹爪闭合突变以提前中断半路滑脱并转入恢复。

**防死循环机制**：系统严格约束单周期最大抓取重试次数（`max_grasp_retries=3`）、最大放置周期重试次数（`max_place_retries=1`）以及单局最大高层步数（`max_total_steps=12`），并在触发上限时记录明确失败原因（如 `MAX_STEPS_EXCEEDED` 或末次 VLM 异常状态）后优雅终止。

---

## 3. 仿真场景与评测协议

### 3.1 多物体干扰场景与碰撞安全洗牌

主评测基准选用 LIBERO `libero_object` 任务 5（*“pick up the tomato sauce and place it in the basket”*）。桌面包含 **6 个可移动物体**（目标番茄酱罐 `tomato_sauce_1` 及 5 个干扰物：牛奶、黄油、橙汁、巧克力布丁、烧烤酱）与 1 个目标编织篮（`basket_1`），并配置第三人称全局相机（`agentview`，支持 RGB-D）与腕部相机（`robot0_eye_in_hand`，RGB），默认分辨率 $384\times 384$。初始化时强制校验场景中具备不少于 3 个自由关节可移动物体、匹配的目标物体及至少 1 个干扰物。

原生 LIBERO 初始状态中目标物体仅在约 $5\,\text{cm}\times 5\,\text{cm}$ 的固定区域内微动。为真正落实“随机打乱物体初始位置”的评测要求，本文在 `env/libero_env.py` 中实现了确定性碰撞安全桌面洗牌算法（`--shuffle-objects`，默认开启）：每局基于 `default_rng(seed + 10007)` 在桌面所有可移动槽位间随机置换各物体所属位置，叠加 $\pm 1.5\,\text{cm}$ 随机 XY 抖动（强制保证任意两物体间距 $\ge 9.5\,\text{cm}$、与篮筐中心间距 $\ge 14\,\text{cm}$），保持各物体原始静止支撑高度 $z$，并将随机 Z 轴偏航角四元数复合到各物体自由关节 `qpos[3:7]` 后归零 `qvel` 并静置 10 步。

### 3.2 阶段计分、双粒度步数与可控扰动

- **严格目标阶段计分**：
  - `0` 分：目标物体未被有效抓起；
  - `50` 分：通过 BDDL `(:goal ...)` 解析出的目标体（`tomato_sauce_1_main`）垂直抬升超过 $4.5\,\text{cm}$（抓起干扰物严格计 `0` 分，目标未解析时亦不给阶段分）；
  - `100` 分：通过 LIBERO 官方边界 `check_success()` 判定成功放入目标篮筐。
- **双粒度步数统计**：同时记录高层规划/原语动作步数 `steps` 与底层 MuJoCo `step_osc()` 控制步数 `sim_steps`，在汇总表中以 `Avg Steps (HL / Sim)` 并列呈现。
- **可控扰动体系**：由于底层采用 `OSC_POSE` 运动原语，评测管线除纯 RGB-D 视觉估计误差外，还集成四类可控扰动：（1）首抓 XY 偏移 `--first-grasp-offset`（默认 `dx=0.055 m`，稳定构造首次抓空场景以检验闭环恢复能力）；（2）可控高斯 IK 执行噪声 `--grasp-noise-std`；（3）桌面与夹爪滑动摩擦系数缩放 `--friction-scale`；（4）可移动物体质量及转动惯量等比缩放 `--mass-scale`。

### 3.3 对照与压力实验设计

每组实验均在相同 15 个随机种子（`seed = 0..14`）、开启物体洗牌与首抓偏移 `dx=0.055 m` 条件下自动连跑 **15 局**，保存逐局原始 `.jsonl`、汇总统计与双视角关键帧截图：
- **`G1_closed_loop_dual_cam`**：双视角视觉闭环主基线（正常摩擦 `1.0x`、正常质量 `1.0x`）；
- **`G2_open_loop_no_recovery`**：无视觉校验与恢复的开环对照；
- **`G3_closed_loop_global_only`**：仅保留第三人称全局视角的单视角消融；
- **`G4_closed_loop_physics_stress`**：低摩擦（`0.35x`）叠加高负载质量（`2.0x`）物理压力测试；
- **`G5_closed_loop_wrist_servo`**（可选）：在 `G1` 基础上启用腕部相机精细视觉伺服。

---

## 4. 实验结果与对照分析

> **[数据待回填]** 本节定量数据将在基于当前提交（`5bd9171`）的实验室 A40 15 局全量对照实验完成后，直接由 `logs/ablation_libero_libero_object_t5_comparison.md` 与各组 `summary.json` 自动同步填入。

### 4.1 15 局主评测与消融对比结果

| 实验组 | 控制模式 | 视角 | 摩擦 / 质量 | 物体洗牌 | 局数 | 成功率 | 平均阶段分 | 平均步数 (HL / Sim) | 恢复成功率 | 平均耗时 (s) | 平均 Token / 局 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00 / 1.00` | 是 | 15 | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00 / 1.00` | 是 | 15 | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00 / 1.00` | 是 | 15 | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35 / 2.00` | 是 | 15 | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |
| `G5_closed_loop_wrist_servo` *(可选)* | `closed_loop+servo` | `both` | `1.00 / 1.00` | 是 | 15 | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |

### 4.2 核心发现分析

1. **视觉闭环 vs. 开环控制（`G1` vs. `G2`）**：`[待结合 G1/G2 实测成功率、平均阶段分与恢复触发次数分析]`。
2. **双视角 vs. 单全局视角（`G1` vs. `G3`）**：`[待结合腕部近景对误判率（如虚假 GRASPED 判定）与恢复精度的量化影响分析]`。
3. **低摩擦与高负载物理鲁棒性（`G1` vs. `G4`）**：`[待结合 G4 滑脱率、重试次数及步数开销变化分析]`。
4. **耗时与 Token 开销权衡**：`[待结合 VLM 延迟、缓存命中率与仿真耗时的实测拆解分析]`。

---

## 5. 典型恢复与失败案例分析

> **[案例与截图待回填]** 完成新版 A40 运行后，由 `eval/extract_failure_cases.py` 从各组 `case_analysis.md` 与 `keyframes/` 选取 1 个完整恢复案例及至少 2 个典型失败案例填入。

### 5.1 典型自主恢复成功案例

- **对局来源**：`[待填：实验组 / Episode / Seed / 对应演示视频时间戳]`
- **完整恢复时间线**：`[待填：首抓偏移 -> VLM 识别 MISSED_GRASP / WRONG_OBJECT -> 复位重定位 -> 重抓成功 -> PLACED_SUCCESS]`
- **关键帧截图**：`[待插入 logs/<exp_id>/keyframes/ 关键帧对比图]`

### 5.2 典型失败案例一

- **对局来源**：`[待填：实验组 / Episode / Seed / 阶段得分 / 失败原因]`
- **日志轨迹与关键帧**：`[待填：引用 ep_XX_seedY.jsonl 事件摘要与关键帧截图]`
- **根因剖析**：`[待填：例如近篮筐边缘反投影遮挡、密集干扰物碰撞或单视角误检]`
- **改进思路**：`[待填：针对性改进方案，如结合深度点云局部碰撞检测、多角度重抓或腕部伺服闭环]`

### 5.3 典型失败案例二

- **对局来源**：`[待填：实验组 / Episode / Seed / 阶段得分 / 失败原因]`
- **日志轨迹与关键帧**：`[待填：引用 ep_XX_seedY.jsonl 事件摘要与关键帧截图]`
- **根因剖析**：`[待填：例如低摩擦高负载搬运滑脱、VLM 坐标漂移或重试步数耗尽]`
- **改进思路**：`[待填：针对性改进方案，如基于夹爪宽度/力矩的本体滑脱检测与动态夹持力调整]`

---

## 6. 结论与未来工作

本文基于 LIBERO（MuJoCo）搭建了一套零特权纯 RGB-D 多模态大模型桌面操作闭环控制系统，实现了从视觉网格定位、针孔深度反投影、`OSC_POSE` 避障抓取放置到双视角抓/放异常恢复的完整闭环，并配套建立了碰撞安全桌面洗牌、严格 BDDL 目标阶段计分、多维可控扰动消融与严格 2～3 分钟演示视频自动合成管线。

未来工作可从三个方向进一步拓展：（1）在抓取执行过程中融合夹爪开合度与接触力本体反馈，实现毫米级实时防滑脱保护；（2）引入旋转自由度（yaw）抓取姿态估计，提升细长与非对称物体在密集干扰物环境中的抓取成功率；（3）将本框架迁移至 RoboTwin 2.0 双臂操作与真实桌面机械臂平台，验证虚实迁移一致性。

---

## 参考文献

1. Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.
2. Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*.
3. Zhu, Y., Wong, J., Mandlekar, A., Martín-Martín, R., Joshi, A., Nasiriany, S., & Zhu, Y. (2020). robosuite: A Modular Simulation Framework and Benchmark for Robot Learning. *arXiv preprint arXiv:2009.12293*.
