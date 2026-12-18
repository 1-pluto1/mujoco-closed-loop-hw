# 基于纯 RGB-D 感知与多模态大模型的 MuJoCo 桌面操作闭环控制系统

> **文档说明**：本文为课程大作业正式中文技术报告（对应英文版本见 [`report_en.md`](report_en.md)）。文中所有实验数据与案例轨迹均严格来自实验室 NVIDIA A40 集群（MuJoCo EGL 无头渲染，代码基线 `bd42397`，LIBERO 固定基线 `8f1084e`，多模态模型 `deepseek-flash`）的 5 组 75 局全量录屏评测原始日志 [`logs/`](../logs/)。

---

## 摘要

桌面物体整理任务在非结构化环境中常面临定位误差、干扰物遮挡、抓取打滑及放置偏差等不确定性，传统开环规划与运动原语执行链路一旦在早期步骤发生偏差即导致整局任务失败。本文基于 **LIBERO（MuJoCo / robosuite）** 仿真平台，受 Robot-Use Agent（RUA）范式启发，设计并实现了一套**零仿真特权信息**的轻量级纯 Python 桌面操作闭环控制系统。系统在感知侧仅依赖第三人称全局 RGB-D 相机、腕部 RGB 相机与机器人本体状态，通过 0–100 网格提示与针孔相机深度反投影估计目标与容器的三维世界坐标；在决策侧接入多模态视觉语言模型（VLM）完成多步任务规划与抓/放双阶段状态诊断；在控制侧通过操作空间控制（`OSC_POSE`）避障原语执行操作，并在检测到抓空、抓错物体、偏移、放置掉落或未松手时自主触发恢复闭环及可选腕部精细视觉伺服。评测侧构建了支持碰撞安全桌面洗牌、严格 BDDL 目标阶段计分（0/50/100）、双粒度步数统计与多维可控扰动的自动化实验管线。在包含 5 类桌面干扰物、每局随机洗牌及 `+5.5 cm` 首抓偏移的 5 组 75 局对照评测中，双视角视觉闭环系统达到 **100.0%（15/15）** 成功率与 **100.00** 平均阶段分（开环对照仅 **0.0%** / **3.33** 分），在 `0.35x` 低摩擦与 `2.0x` 双倍质量物理压力下仍保持 **93.3%（14/15）** 成功率，充分验证了双视角视觉闭环在扰动与物理不确定性下的显著鲁棒性。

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
- **可控扰动体系**：由于底层采用 `OSC_POSE` 运动原语，评测管线除纯 RGB-D 视觉估计误差外，还集成四类可控扰动：（1）首抓 XY 偏移 `--first-grasp-offset`（`eval/run_15_episodes.py` 直接 CLI 默认为 `0.0 0.0`，消融编排 `eval/run_ablation.py` 与一键脚本 `scripts/run_smoke.sh` / `scripts/run_all.sh` 统一设为 `dx=0.055 m, dy=0.0 m`，以稳定构造首次抓空场景检验闭环恢复能力）；（2）可控高斯 IK 执行噪声 `--grasp-noise-std`；（3）桌面与夹爪滑动摩擦系数缩放 `--friction-scale`；（4）可移动物体质量及转动惯量等比缩放 `--mass-scale`。

### 3.3 对照与压力实验设计

每组实验均在相同 15 个随机种子（`seed = 0..14`）、开启物体洗牌与首抓偏移 `dx=0.055 m` 条件下自动连跑 **15 局**，保存逐局原始 `.jsonl`、汇总统计与按各组相机模式渲染的关键帧截图（`G1/G2/G4/G5` 为 `1024×540` 双视角拼接共 172 张，`G3` 为 `512×540` 单全局视角共 53 张，合计 225 张）：
- **`G1_closed_loop_dual_cam`**：双视角视觉闭环主基线（正常摩擦 `1.0x`、正常质量 `1.0x`）；
- **`G2_open_loop_no_recovery`**：无视觉校验与恢复的开环对照；
- **`G3_closed_loop_global_only`**：仅保留第三人称全局视角的单视角消融；
- **`G4_closed_loop_physics_stress`**：低摩擦（`0.35x`）叠加高负载质量（`2.0x`）物理压力测试；
- **`G5_closed_loop_wrist_servo`**（可选）：在 `G1` 基础上启用腕部相机精细视觉伺服。

---

## 4. 实验结果与对照分析

本节全部定量结果均由实验代码基线 `bd42397`（LIBERO 固定基线 `8f1084e`）在实验室 NVIDIA A40 GPU 服务器（`render_backend=egl`，相机分辨率 `384×384`，多模态模型 `deepseek-flash`）上运行 5 组全量 15 局自动测试（共 **75 局有效对局、0 例异常中断、每组 15 个唯一洗牌初始目标位姿、全程 75 段双视角录屏**）获得，原始汇总见 [`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md) 及各组 `summary.json`。

### 4.1 15 局主评测与消融对比结果

| 实验组 | 控制模式 | 视角 | 摩擦 / 质量 | 物体洗牌 | 局数 | 成功率 | 平均阶段分 | 平均步数 (HL / Sim) | 恢复成功率 | 平均耗时 (s) | 平均 Token / 局 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00 / 1.00` | 是 | 15 | **100.0%** (15/15) | **100.00** | `4.33 / 464` | **83.3%** (`15/18`) | `53.1` | `7986` |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00 / 1.00` | 是 | 15 | **0.0%** (0/15) | **3.33** | `2.00 / 353` | `N/A` (`0/0`) | `19.5` | `1378` |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00 / 1.00` | 是 | 15 | **86.7%** (13/15) | **90.00** | `5.13 / 558` | `58.3%` (`14/24`) | `44.5` | `6984` |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35 / 2.00` | 是 | 15 | **93.3%** (14/15) | **93.33** | `4.47 / 482` | `68.4%` (`13/19`) | `50.2` | `6459` |
| `G5_closed_loop_wrist_servo` *(可选)* | `closed_loop+servo` | `both` | `1.00 / 1.00` | 是 | 15 | **93.3%** (14/15) | **93.33** | `4.33 / 487` | `72.2%` (`13/18`) | `47.9` | `7875` |

### 4.2 核心发现分析

1. **视觉闭环 vs. 开环控制（`G1` vs. `G2`）**：在随机桌面洗牌与 `+5.5 cm` 首抓 XY 偏移扰动下，高层开环基线 `G2`（仅开局调用 1 次 VLM 定位，执行后不做视觉校验与恢复）成功率为 **0.0%（0/15）**、平均阶段分仅 **3.33**（仅 Ep 01 擦边抓起目标获 50 分但最终未落入篮筐，其余 Ep 02–15 全部因 `MISSED_GRASP_OPEN_LOOP` 得 0 分）。相比之下，双视角闭环主基线 `G1` 成功率跃升至 **100.0%（15/15，+100.0 pp）**、平均阶段分 **100.00（+96.67 分）**；历史 `bd42397` 原始日志在 15 局中共记录 **18 次**触发与 **15 次**成功（`83.3%`），其中包含 16 次抓空恢复（`MISSED_GRASP`）、1 次无偏移真实误抓干扰物恢复（Ep 08 `WRONG_OBJECT`）以及 Ep 01 在首次放置已使仿真器置位 `_done=True` 后的一次 `STILL_HOLDING` 空操作重试（见第 5.1 节说明；若扣除该非物理空操作，真实物理恢复率为 **`14/17 = 82.4%`**，即 11 局 1 次物理救回 + 3 局 2 次物理救回）。
2. **双视角 vs. 单全局视角（`G1` vs. `G3`）**：移除腕部近景相机后，`G3` 成功率下降 **13.3 pp**（`100.0% → 86.7%`，13/15），平均阶段分下降 **10.00 分**（`100.00 → 90.00`），恢复成功率大幅下降 **25.0 pp**（`83.3% → 58.3%`，`14/24` vs. `15/18`），同时平均步数膨胀至 `5.13 / 558`（`G1` 为 `4.33 / 464`）、平均 VLM 调用升至 `6.13` 次/局（`G1` 为 `5.40` 次/局）。日志表明，缺少腕部特写会引发两类典型单视角误判：一是将已抬起的目标罐因背景重叠误判为 `MISSED_GRASP` 假阴性（`G3` Ep 01），二是将 `gripper_width = 0.001 m` 的空夹爪在红色干扰物背景下误判为 `WRONG_OBJECT` 幻觉（`G3` Ep 13）。
3. **低摩擦与高负载物理鲁棒性（`G1` vs. `G4`）**：在滑动摩擦降至 `0.35x` 且所有可移动物体质量与转动惯量翻倍（`2.00x`）的严苛物理压力下，双视角闭环 `G4` 依然取得 **93.3%（14/15）** 成功率与 **93.33** 平均阶段分，仅在 Ep 03（`seed=2`）因目标紧邻棕色瓶干扰物且表面极滑而耗尽重试预算；其平均步数（`4.47 / 482`）与恢复触发次数（19 次）仅略高于常态基线 `G1`（`4.33 / 464`、18 次），验证了失败记忆重定位、防原地打转微扰与双视角校验对物理参数漂移的高度适应能力。
4. **腕部精细视觉伺服的收益与权衡（`G1` vs. `G5`）**：开启 `--wrist-servo` 后，`G5` 取得 **93.3%（14/15）** 成功率（平均每局调用腕部伺服 `1.20` 次、总 VLM 调用 `6.53` 次）。在干扰物密集场景中，腕部伺服展现了加速收敛能力——例如在 `seed=2` 上，`G5` Ep 03 在首抓未抬起目标（`gripper_width = 0.001 m`，VLM 标为 `WRONG_OBJECT`）后复位重定位，再通过 `dx = -0.0208 m` 腕部对齐仅用 **4 步高层原语**完成恢复与放置（同种子下 `G1` Ep 03 需 6 步、`G4` Ep 03 失败）；但在 `seed=12`（`G5` Ep 13）上，腕部伺服在请求最低净空 `clearance_z = 0.24 m`（`move_above_avoiding_obstacles()` 实际取 `max(0.24, current_eef_z)`，复位后末端可保持在 `≥ 0.30 m`）下连续 3 次向 `-X` 方向修正（`-0.040 m / -0.011 m / -0.019 m`），覆盖了原本准确的全局 RGB-D 坐标与防原地打转探索（推测源于悬停视角下的相机-指尖视差，由于历史日志未逐次记录实际悬停位姿高度，该机制列为待标定验证假设），提示未来应在明确悬停高度下标定腕部视差中心并加入偏移幅值校验。
5. **耗时与 Token 开销拆解**：在主基线 `G1` 中，单局平均耗时 **53.1 s**，其中 VLM 推理通信占 **26.4 s（49.7%，均值 4.89 s/次）**、MuJoCo EGL 仿真与视频帧编码占 **26.7 s（50.3%）**，二者基本均衡。受 `512px` 网格封顶与单图 JPEG 压缩优化，各闭环组单局图像上传量仅 **339–483 KB**（`G1` 为 `409.8 KB/局`，`G2` 仅 `71.2 KB/局`）；Prompt 前缀缓存命中率（`cached_tokens / prompt_tokens`）在 `G1` 达 **22.9%**（`9,084 / 39,646`）、在 `G2` 达 **52.2%**（`3,840 / 7,350`）。各组 `completion_tokens` 占比高于 `prompt_tokens`（如 `G1` 为 `80,141` vs. `39,646`），主要来源于 `deepseek-flash` 模型内部推理 token 开销，总计 75 局全量实验消耗 `460,228` tokens，整体推理与通信成本轻量可控。

---

## 5. 典型恢复与失败案例分析

本节全部轨迹与关键帧均由 `eval/extract_failure_cases.py` 从各组 `.jsonl` 原始事件日志与 `keyframes/` 截图提取，严格一一对应。演示视频 [`videos/demo.mp4`](../videos/demo.mp4)（`150.05 s`，`1280×720 H.264`，采用单层帧精确外置字幕与无遮挡双视角裁切）完整收录了下列代表性恢复片段。

### 5.1 典型自主恢复成功案例

#### 案例 A：同种子开环失败 vs. 双视角抓空自主恢复（`G1` Ep 02 vs. `G2` Ep 02，`seed=1`）
- **对局来源**：`G1_closed_loop_dual_cam` / Episode `02` / `seed=1`（阶段分 `100`，`4` 高层步 / `378` 底层仿真步，恢复 `1/1`；演示视频 `CH 02: 00:24.5–00:45.2`，对照同种子开环失败 `G2` Ep 02 见 `CH 01: 00:07.5–00:21.5`）。
- **完整恢复时间线**（[`ep_02_seed1.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_02_seed1.jsonl)）：
  1. **初始定位（Step 0）**：桌面洗牌后，独立全局图网格定位于 `est_target_xyz = [-0.1596, 0.0290, 0.0294]`、篮筐 `est_goal_xyz = [0.0320, 0.2723, 0.0825]`。
  2. **首抓受扰抓空与诊断（Step 1）**：注入 `+5.5 cm` 首抓偏移后机械臂抓空（`sim_lifted=False`，本体 `gripper_width = 0.001 m`）；双视角 `verify_state()` 结合近景空夹爪与 0.001 m 宽度明确诊断为 **`MISSED_GRASP`**（同种子开环组 `G2` Ep 02 未做抓后验收，继续空爪盲搬至篮筐并松手完成 2 个高层步，最终以 `0` 分结束）。
  3. **复位与失败记忆重定位（Step 2）**：触发 `OPEN_LIFT_REALIGN_RETRY` 抬升复位，并向 `ground_scene()` 注入失败反馈，重定位至网格 `[54.0, 48.0]`（`updated_est_target_xyz = [-0.1552, 0.0392, 0.0202]`）。
  4. **重抓与放置验证（Step 3–4）**：第 2 次抓取稳固夹起番茄酱罐（`gripper_width = 0.0627 m`，`sim_lifted=True`，VLM 判定 **`GRASPED`**），随后高空避障搬运入篮并确认 **`PLACED_SUCCESS`**（得分 `100`）。
- **关键帧序列**：
  - 抓空诊断（Attempt 1）：[`ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a1.png)
  - 重定位重抓成功（Attempt 2）：[`ep02_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a2.png)
  - 放置成功确认：[`ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_after_place.png)

#### 案例 B：多类型真实异常恢复实录（无偏移误抓牛奶盒 / 腕部伺服纠偏 / 低摩擦重物滑脱重抓）
- **无偏移真实误抓干扰物恢复（`G1` Ep 08，`seed=7`，演示视频 `CH 03: 00:48.2–01:20.8`）**：首抓受 `+5.5 cm` 偏移抓空（`MISSED_GRASP`）后，第 2 次无偏移重抓因干扰物紧邻导致实际夹起并抬高了旁边的红白牛奶盒（`gripper_width = 0.0648 m`，`sim_lifted=False`）。双视角 `verify_grasp` 精准识别出 **`WRONG_OBJECT`**，触发安全松爪放下牛奶盒并带失败记忆重定位至 `[24.5, 60.0]`（`[0.1056, -0.2079, 0.0629]`），第 3 次成功抓起番茄酱罐（`0.0630 m`）并完成入篮（[`ep_08_seed7.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_08_seed7.jsonl)、[`ep08_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a2.png) → [`ep08_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a3.png) → [`ep08_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_after_place.png)）。
- **腕部视觉伺服纠偏与低摩擦重物滑脱恢复（`G5` Ep 03，`seed=2`，演示视频 `CH 04: 01:23.8–01:51.8`；以及 `G4` Ep 09，`seed=8`，演示视频 `CH 05: 01:54.8–02:23.6`）**：在 `G5` Ep 03 中，受扰首抓未能抬起目标罐（`gripper_width = 0.001 m`，VLM 结合背景棕色瓶标记为 `WRONG_OBJECT`），系统复位重定位至 `[55.0, 70.0]` 后，腕部视觉伺服基于近景十字准星施加 `dx = -20.8 mm` 精细修正，第 2 次一次抓起目标罐（`0.0629 m`）并入篮（[`ep03_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a1.png) → [`ep03_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a2.png) → [`ep03_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_after_place.png)）。在 `0.35x` 摩擦与 `2.0x` 质量压力下的 `G4` Ep 09 中，第 2 次无偏移抓取失败（遥测记录 `MISSED_GRASP` / `0.001 m`，录屏与关键帧中可见夹爪夹住光滑重物罐边缘后在抬升时滑脱），系统带失败记忆重定位至 `[55.0, 47.0]`（`[-0.1744, 0.0500, 0.0207]`，相对前次坐标平面修正 `2.46 cm`，其中 `ΔX = -2.28 cm`），第 3 次稳固抬起目标罐（`gripper_width = 0.0509 m`）并放入篮筐（[`ep_09_seed8.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_09_seed8.jsonl)、[`ep09_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a2.png) → [`ep09_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a3.png) → [`ep09_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_after_place.png)；此外同组 `G4` Ep 10 亦成功完成连续 `MISSED_GRASP` 与牛奶盒 `WRONG_OBJECT` 恢复）。
- **日志审校注记（`G1` Ep 01）**：在 `G1` Ep 01（[`ep_01_seed0.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_01_seed0.jsonl)）中，目标于首次释放时即已落入篮筐并使 LIBERO 环境置位 `_done=True`，但 VLM 首次放置检验误报了 `STILL_HOLDING`；由于仿真器已终止，随后的重试放置分支为空操作，并未产生额外物理动作（若从 `bd42397` 原始统计 `15/18 = 83.3%` 中扣除该空操作，对应物理恢复率为 `14/17 = 82.4%`）。该局最终仍属首次放置成功，演示视频中已改用物理动作完全真实的 `G1` Ep 08 作为 CH 03，且在后续代码版本中新增了 `retry_noop_env_done` 检测以杜绝将环境终止后的空重试计入物理恢复统计。

### 5.2 典型失败案例一：单全局视角假阴性引发的搬运滑脱与重抓耗尽

- **对局来源**：`G3_closed_loop_global_only` / Episode `01` / `seed=0` / 阶段得分 **`50`** / 高层步数 `12`（底层 `1325` 步）/ 失败原因：`MISSED_GRASP`（触发单局 `max_total_steps = 12` 保护上限）。
- **日志轨迹与关键帧**（[`ep_01_seed0.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_01_seed0.jsonl)）：
  1. **Cycle 1 Attempt 1**（[`ep01_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a1.png)）：目标罐实际已被抓起（`sim_lifted=True`，`gripper_width = 0.042 m`），但由于缺少腕部近景确认，单全局视角下罐体与桌面投影重叠，VLM 发生**假阴性误判（`MISSED_GRASP`）**并主动松开重来。
  2. **Cycle 1 Attempt 2 & 搬运滑脱**（[`ep01_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a2.png) → [`ep01_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_after_place.png)）：第 2 次重抓边缘夹持较浅（`gripper_width = 0.0277 m`，`sim_lifted=True`），在水平搬运途中触发本体夹爪滑脱快检（`slipped_during_carry=True`），VLM 判定 `DROPPED_OUTSIDE` 并启动第 2 轮 `REGRASP_AND_REPLACE`。
  3. **Cycle 2 连续失手**（[`ep01_c2_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c2_grasp_a1.png) ～ [`ep01_c2_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c2_grasp_a4.png)）：掉落后的罐体紧贴桌面中心密集区，重定位在 `[51.0, 64.0]` 至 `[47.0, 61.5]` 间震荡（一次深度投影下探至限幅下界 `z = 0.015 m`），虽在 Attempt 2 触发防原地打转探索 `[+0.012, 0.0, -0.008]`，但仍连续 4 次空抓（`0.001 m`），最终在 Step 12 优雅退出。
- **根因剖析**：缺少腕部相机导致首次已成功的抓取被误判放弃，错失稳定中心抓点；二次边缘抓取在搬运中滑脱后，罐体停落在前景干扰物遮挡与深度边缘噪声区，单视角深度反投影出现厘米级偏移。
- **改进思路**：保留腕部双视角校验（已在 `G1` 同一 `seed=0` 上直接验证成功）；当本体信号 `gripper_width > 0.025 m` 与单视角视觉判定冲突时，引入短暂抬升微动（lift-and-check）确认物体是否随末端同步位移；并对跌落重抓采用多像素邻域鲁棒深度拟合（去除桌面背景深度）。

### 5.3 典型失败案例二：低摩擦高负载与邻近干扰物干扰叠加

- **对局来源**：`G4_closed_loop_physics_stress` / Episode `03` / `seed=2` / 阶段得分 **`0`** / 高层步数 `7`（底层 `801` 步）/ 失败原因：`MISSED_GRASP`（`0.35x` 摩擦与 `2.0x` 质量条件下耗尽 `max_grasp_retries = 3`）。
- **日志轨迹与关键帧**（[`ep_03_seed2.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_03_seed2.jsonl)）：
  1. **Attempt 1–2**（[`ep03_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a1.png)、[`ep03_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a2.png)）：首抓因 `+5.5 cm` 偏移抓空；重定位至 `[55.0, 66.0]`（`[0.1503, 0.0385, 0.0371]`）后，受低摩擦（`0.35x`）与双倍自重（`2.0x`）叠加目标旁棕色瓶挤压影响，夹爪闭合后滑脱抓空（`gripper_width = 0.001 m`）。
  2. **Attempt 3 误抓干扰物**（[`ep03_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a3.png)）：防原地打转探索叠加 `[+0.012, 0.0, -0.008]` 偏置至 `[0.1579, 0.0349, 0.0284]`，反而触及相邻棕色瓶；双视角 VLM 准确识别为 **`WRONG_OBJECT`** 并触发 `REGRASP_AND_REPLACE`。
  3. **Attempt 4 反向过调**（[`ep03_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a4.png)）：下轮反向探索 `[-0.012, 0.0, -0.008]` 叠加新坐标移动至 `x = 0.1327 m`，略微偏离罐体中心并再次抓空，到达 `max_grasp_retries = 3` 后终止。
- **根因剖析**：在低摩擦高负载环境下，允许的抓取对中误差窗口显著收窄；当目标罐与高瘦干扰物（棕色瓶）距离较近时，固定幅值的盲目 XY 探索（`±1.2 cm`）容易跨过罐体边缘碰触干扰物或反向过调。
- **改进思路**：在极低摩擦场景下自动降低抓取下降与闭合速度、延长闭合保持时间以增大静摩擦建立时间；同时将防原地打转探索与局部 RGB-D 深度凸起峰（centroid peak）结合，使探索始终约束在目标物体几何包络内部，避免偏移至邻近干扰物。

### 5.4 其余两组偶发失败补充剖析（`G3` Ep 13 与 `G5` Ep 13）

为保证全部 60 局闭环测试的 4 例失败均得到完整归因，另外两例 `seed=12` 失败如下：
- **`G3` Ep 13（`global_only`，得分 `0`，[`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_13_seed12.jsonl)）**：缺少腕部特写时，VLM 在 Attempt 2 与 Attempt 4 面对 `gripper_width = 0.001 m` 的空夹爪与背景红色纸盒重叠画面，误判为 **`WRONG_OBJECT`**（[`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep13_c1_grasp_a2.png)、[`ep13_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep13_c1_grasp_a4.png)），导致重定位被误导至干扰物区域；加入腕部视图后，同一 `seed=12` 在 `G1` 与 `G4` 中均成功完成。
- **`G5` Ep 13（`wrist_servo`，得分 `0`，[`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_13_seed12.jsonl)）**：全局 RGB-D 在 Attempt 2–4 均准确给出目标中心 `x ≈ 0.152 m`（同种子 `G1` Ep 13 首抓受扰抓空后，于第 2 抓一次重抓成功），但 `wrist_visual_servo` 在请求最低净空 `clearance_z = 0.24 m`（`move_above_avoiding_obstacles()` 实际取 `max(0.24, current_eef_z)`，复位后悬停高度可达 `≥ 0.30 m`）下读出目标位于十字准星下方 `y_norm = 57..75`，连续施加 `-0.040 m / -0.011 m / -0.019 m` 的 `-X` 修正，反将末端拉离罐体中心（[`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a2.png) ～ [`ep13_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a4.png)）。一种合理假设是高空悬停下腕部相机与夹爪指尖存在未标定的透视视差（因日志未逐次记录实际悬停末端位姿高度，有待后续实测确认）。改进方向为在固定受控悬停高度下记录末端位姿并标定腕部相机光轴零点 $(u_0, v_0)$，而非默认以图像几何中心 `(50, 50)` 作为零误差点。

---

## 6. 结论与未来工作

本文基于 LIBERO（MuJoCo）搭建了一套零特权纯 RGB-D 多模态大模型桌面操作闭环控制系统，实现了从视觉网格定位、针孔深度反投影、`OSC_POSE` 避障抓取放置到双视角抓/放异常恢复的完整闭环，并配套建立了碰撞安全桌面洗牌、严格 BDDL 目标阶段计分、多维可控扰动消融与严格 2～3 分钟演示视频自动合成管线。

未来工作可从三个方向进一步拓展：（1）在抓取执行过程中融合夹爪开合度与接触力本体反馈，实现毫米级实时防滑脱保护；（2）引入旋转自由度（yaw）抓取姿态估计，提升细长与非对称物体在密集干扰物环境中的抓取成功率；（3）将本框架迁移至 RoboTwin 2.0 双臂操作与真实桌面机械臂平台，验证虚实迁移一致性。

---

## 参考文献

1. Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.
2. Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*.
3. Zhu, Y., Wong, J., Mandlekar, A., Martín-Martín, R., Joshi, A., Nasiriany, S., & Zhu, Y. (2020). robosuite: A Modular Simulation Framework and Benchmark for Robot Learning. *arXiv preprint arXiv:2009.12293*.
