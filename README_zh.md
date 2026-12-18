# MuJoCo 桌面操作闭环控制系统

<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

本项目基于 **LIBERO（MuJoCo / robosuite）**（另提供 RoboTwin 2.0 可选适配接口），受 Robot-Use Agent（RUA）范式启发，构建了一套轻量级纯 Python 桌面操作闭环控制系统。系统在**零仿真特权信息**约束下，将高层多模态视觉语言模型（VLM，负责任务拆解与双视角状态诊断）与底层操作空间控制原语（`OSC_POSE`）闭环接通，实现对抓空、抓错物体、位置偏移、放置掉落与未松手等异常的自主检测与恢复。

---

## 快速导航（写论文 / 做 PPT / 准备 Pre / 读代码）

本仓库已沉淀完整的自助说明文档、实测日志、配图与成品视频，直接按需查阅即可完整了解系统与实验细节：

| 资料入口 | 用途说明 |
|---|---|
| **[`videos/demo.mp4`](videos/demo.mp4)** | **最终 2 分 30 秒标注演示视频（`150.05 s`）**：完整展示开环失败 vs. 同种子抓空恢复、误抓牛奶盒语义恢复、腕部视觉伺服与 `0.35x` 摩擦 / `2.0x` 重物滑脱恢复 |
| **[`docs/README.md`](docs/README.md)** | **文档总导航**：按“写论文 / 做 PPT / 准备 Pre / 读代码”一键定位对应资料 |
| **[`docs/system_walkthrough.md`](docs/system_walkthrough.md)** | **系统原理与代码全解**：端到端时序图、模块代码地图、7 大易混淆概念白话拆解、指标公式及与 Fast-RUA / PEAR 对比 |
| **[`docs/demo_storyboard_and_pre_guide.md`](docs/demo_storyboard_and_pre_guide.md)** | **演示视频分镜剖析与 Pre 指南**：5 章精确时间轴、每一次失败/恢复拆解、4 例真实闭环失败、10 页 PPT 模板、Pre 讲稿与 8 题答辩 Q&A |
| **[`docs/paper_and_ppt_assets.md`](docs/paper_and_ppt_assets.md)** | **论文 / PPT 素材库**：定量总表、耗时/Token 拆解表、15×5 逐局矩阵、带中英文图注的关键帧图库（172 双视角 + 53 `G3` 单视角）与 6 条严谨措辞避坑清单 |
| **[`report/report_zh.md`](report/report_zh.md)** / **[`report/report_en.md`](report/report_en.md)** | **定稿中英文正式技术报告**（已按 A40 实测数据与关键帧全量回填） |
| **[`logs/ablation_libero_libero_object_t5_comparison.md`](logs/ablation_libero_libero_object_t5_comparison.md)** | **5 组 × 15 局 A40 实测对比总表**（附 75 局原始 `.jsonl` 与 225 张关键帧） |

### 5 组 75 局核心实验结果速览（`libero_object` Task 5，每组 15 局洗牌 + `+55 mm` 首抓偏移）

| 实验组 | 控制模式 | 视角 | 摩擦 / 质量 | 成功率 | 平均阶段分 | 平均步数 (HL / Sim) | 恢复成功率 | 平均耗时 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`G1_closed_loop_dual_cam`** | `closed_loop` | `both` | `1.00 / 1.00` | **100.0%** (15/15) | **100.00** | `4.33 / 464` | **83.3%** (`15/18`) | `53.1s` |
| **`G2_open_loop_no_recovery`** | `open_loop` | `both` | `1.00 / 1.00` | **0.0%** (0/15) | **3.33** | `2.00 / 353` | `N/A` (`0/0`) | `19.5s` |
| **`G3_closed_loop_global_only`** | `closed_loop` | `global_only` | `1.00 / 1.00` | **86.7%** (13/15) | **90.00** | `5.13 / 558` | `58.3%` (`14/24`) | `44.5s` |
| **`G4_closed_loop_physics_stress`** | `closed_loop` | `both` | `0.35 / 2.00` | **93.3%** (14/15) | **93.33** | `4.47 / 482` | `68.4%` (`13/19`) | `50.2s` |
| **`G5_closed_loop_wrist_servo`** | `closed_loop+servo` | `both` | `1.00 / 1.00` | **93.3%** (14/15) | **93.33** | `4.33 / 487` | `72.2%` (`13/18`) | `47.9s` |

---

## 核心特性

- **零特权纯 RGB-D 感知**：策略仅接收第三人称全局 RGB-D 图像、腕部 RGB 图像、针孔相机内外参（`K`, `T_w_c`）及机械臂末端本体位姿，严禁向策略暴露任何仿真真值物体坐标、分割掩码或成功判定器。
- **抓/放双阶段视觉闭环恢复**：每步操作完成后均将最新双视角画面回传 VLM 检查状态，完整覆盖 `MISSED_GRASP`、`WRONG_OBJECT`、`MISALIGNED`、`DROPPED_OUTSIDE` 与 `STILL_HOLDING` 五类异常恢复路径；支持可选腕部视觉精细伺服（`--wrist-servo`），并内置重试次数与总步数上限防止死循环。
- **碰撞安全桌面洗牌与严格目标计分**：每局在桌面全部可移动物体（`libero_object` 含 1 个目标物体与 5 个干扰物）间执行确定性位姿置换、安全抖动与随机偏航角合成，同时保持各物体原始支撑高度。阶段计分（`0 / 50 / 100`）严格校验 BDDL 解析出的目标物体，抓起干扰物不计阶段分。
- **可复现评测与演示视频管线**：提供 15 局自动评测、5 组消融/压力实验编排（`G1`–`G5`）、VLM 判决时间线与关键帧提取，以及带严格时长校验（120～180 秒）的 H.264（`yuv420p`）演示视频自动编译器。

---

## 系统架构

```mermaid
flowchart LR
    Env["LIBERO MuJoCo 仿真环境<br/>全局 RGB-D + 腕部 RGB<br/>物体洗牌与物理扰动"]
    Plan["VLM 场景定位与规划<br/>0-100 网格定位 + >=3 步拆解"]
    Proj["RGB-D 3D 反投影<br/>K, T_w_c + 中值深度估计"]
    Ctrl["OSC_POSE 运动原语<br/>避障悬停 / 抓取 / 搬运放置"]
    Verify["VLM 双视角状态校验<br/>抓后校验 / 放后校验"]
    Recover["自主恢复控制器<br/>松开复位 / 独立重定位 / 腕部伺服"]

    Env --> Plan --> Proj --> Ctrl --> Env
    Env --> Verify
    Verify -- "GRASPED / PLACED_SUCCESS" --> Ctrl
    Verify -- "MISSED / WRONG / DROPPED / HOLDING" --> Recover --> Proj
```

---

## 目录结构

```text
.
├── env/                         # 桌面环境适配与物理扰动
│   ├── base.py                  # 统一 TabletopEnv 抽象接口与无特权 Observation 定义
│   ├── libero_env.py            # LIBERO 适配：双相机、碰撞安全物体洗牌、BDDL 目标计分
│   └── robotwin_env.py          # RoboTwin 2.0 可选适配接口（GPU 环境）
├── control/                     # 高层 VLM 闭环与底层 OSC/IK 运动原语
│   ├── vlm_client.py            # 零依赖 OpenAI 兼容 VLM 客户端
│   ├── vision_estimator.py      # 坐标网格绘制与针孔相机 RGB-D 2D->3D 反投影
│   ├── motion_primitives.py     # 避障接近、抓取抬起、搬运放置与安全复位原语
│   └── closed_loop_agent.py     # 闭环状态机、抓/放双阶段恢复、IK 噪声与 HUD 视频导出
├── eval/                        # 自动评测、对照实验与演示视频编译
│   ├── run_15_episodes.py       # 15 局随机评测与全量遥测日志导出
│   ├── run_ablation.py          # G1-G5 对照/压力实验编排与 Markdown 汇总表生成
│   ├── extract_failure_cases.py # 恢复成功与典型失败案例时间线及关键帧提取
│   ├── build_demo_video.py      # 2~3 分钟带标题卡/章节/标注的 H.264 演示视频编译
│   └── demo_manifest.json       # 对应 videos/demo.mp4 的 5 章节可复现分镜清单
├── scripts/                     # 一键环境配置、测试、验收与全量复现脚本
│   ├── setup_env.sh             # 创建虚拟环境、安装锁定版本 LIBERO 与环境自检
│   ├── run_tests.sh             # 一键运行全部离线 CPU 单元测试（42 项）
│   ├── run_smoke.sh             # 一键运行 1 局抓空->诊断->重抓验收并录屏
│   └── run_all.sh               # 一键跑齐 G1-G5 对照实验并复现 2~3 分钟演示视频
├── docs/                        # 完整自助文档（原理、分镜失败剖析、PPT/Pre 指南与素材库）
│   ├── README.md                # 文档总阅读导航
│   ├── system_walkthrough.md    # 端到端原理、代码地图、易混淆概念与 Fast-RUA/PEAR 对比
│   ├── demo_storyboard_and_pre_guide.md # 演示视频 5 章失败剖析、10 页 PPT 模板与答辩 Q&A
│   └── paper_and_ppt_assets.md  # 论文/PPT 数据表、15x5 矩阵、关键帧图库与措辞避坑清单
├── report/                      # 正式中英文学术课程报告
│   ├── README.md                # 报告溯源与 PDF 导出说明
│   ├── report_zh.md             # 中文正式报告（论文格式）
│   └── report_en.md             # 英文正式报告（论文格式）
├── tests/                       # 离线 CPU 单元测试（无需启动 MuJoCo 仿真）
├── logs/                        # 原始运行日志（.jsonl）、汇总统计、案例分析与关键帧
├── videos/                      # 最终成品演示视频（`demo.mp4` 已入库；75 局原始录屏保持忽略）
├── requirements.txt             # Python 核心、LIBERO 与测试依赖
├── .env.example                 # 环境变量配置模板
├── README.md                    # 项目文档（英文主文档）
└── README_zh.md                 # 项目文档（简体中文）
```

---

## 环境配置

**运行要求**：Python 3.11；Linux GPU 环境推荐 `MUJOCO_GL=egl`，无 GPU 本地渲染需安装 `libosmesa6` 并使用 `MUJOCO_GL=osmesa`。

```bash
# 1. 创建 .venv、安装依赖并拉取锁定版本的 LIBERO（commit 8f1084e3）
bash scripts/setup_env.sh --with-libero
# 若已有本地 LIBERO 源码，可省略 --with-libero，并在 .env 中配置 LIBERO_ROOT

# 2. 配置 OpenAI 兼容 VLM API 密钥
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_LOW_API_KEY（或 VLM_API_KEY / VLM_BASE_URL / VLM_MODEL）

# 3. 执行环境完整性自检
bash scripts/setup_env.sh --check-only
```

---

## 快速开始（一键脚本）

```bash
# 1. 运行离线 CPU 单元测试（42 项，无需 GPU/MuJoCo）
bash scripts/run_tests.sh

# 2. 单局快速验收（开启 fail-fast 与产物校验：首抓偏移 -> VLM 检测抓空 -> 自动重抓并录屏）
bash scripts/run_smoke.sh

# 3. 端到端全量复现（默认跑齐 G1-G5 x 15 局 + 案例时间线提取 + 输出 videos/demo_reproduced.mp4，不覆盖已入库 videos/demo.mp4）
bash scripts/run_all.sh

# 可选：断点续跑（克隆后无原始 MP4 时自动做指标续跑并保留 videos/demo.mp4）、只跑 G1-G4 或按组筛选（支持 --dry-run）
RESUME=1 bash scripts/run_all.sh
INCLUDE_WRIST_SERVO=0 RECORD_FIRST_N=3 bash scripts/run_all.sh
ABLATION_GROUPS="G1 G3" EPISODES=15 bash scripts/run_all.sh
```

---

## 评测协议与消融实验矩阵

- **主评测场景**：LIBERO `libero_object` 任务 5（`pick up the tomato sauce and place it in the basket`），桌面包含 **6 个可移动物体**（1 个目标物体 + 5 个干扰物）与 1 个目标篮子。
- **阶段计分规则**：`0` 分（未抓起目标）、`50` 分（BDDL 验证目标物体抬升 `> 4.5 cm`，抓起干扰物不给分）、`100` 分（通过官方 `check_success()` 判定）。
- **统计指标**：最终成功率、平均阶段得分、双粒度平均步数（高层动作步 / 底层 OSC 仿真步 `Avg Steps (HL / Sim)`）、VLM 调用次数、恢复成功率、耗时与 Token 消耗。
- **可控扰动体系**：桌面物体洗牌（`--shuffle-objects`）、首抓 XY 偏移（`--first-grasp-offset`）、可控 IK 执行噪声（`--grasp-noise-std`）、滑动摩擦缩放（`--friction-scale`）与物体质量/惯量缩放（`--mass-scale`）。

| 实验组 | 控制模式 | 视角配置 | 摩擦系数 | 质量倍率 | 实验目的 |
|---|---|---|---:|---:|---|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00` | `1.00` | 双视角视觉闭环主基线 |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00` | `1.00` | 无视觉校验开环对照组 |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00` | `1.00` | 单视角 vs. 双视角消融对比 |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35` | `2.00` | 低摩擦 + 高负载物理压力测试 |
| `G5_closed_loop_wrist_servo`（可选） | `closed_loop+servo` | `both` | `1.00` | `1.00` | 腕部相机精细视觉伺服对比 |

---

## 常用手动命令

```bash
# 运行手动 Python 命令前，请先激活虚拟环境并加载 .env 密钥
source .venv/bin/activate
set -a && source .env && set +a

# 自定义 15 局随机评测
MUJOCO_GL=egl python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --mode closed_loop --camera-mode both \
  --shuffle-objects --first-grasp-offset 0.055 0.0 --grasp-noise-std 0.0 \
  --record-first-n 3 --save-keyframes

# 运行多组对照/压力实验
MUJOCO_GL=egl python3 eval/run_ablation.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --camera-size 384 --record-first-n 15 --include-wrist-servo

# 提取恢复成功候选与典型失败案例（含 VLM 时间线与关键帧路径）
python3 eval/extract_failure_cases.py --exp-dir logs/<experiment_id>

# 使用入库 5 章节分镜清单复现 2~3 分钟演示视频（需本地具备原始录屏）
python3 eval/build_demo_video.py --manifest eval/demo_manifest.json --strict-duration --output videos/demo_reproduced.mp4
```

> **后端说明**：本项目主实验与验收基于 **LIBERO（MuJoCo）** 完成；`env/robotwin_env.py` 为 RoboTwin 2.0 预留的可选 GPU 适配接口（需配置 `ROBOTWIN_ROOT`）。

---

## 课程技术报告与配套文档

- **全套自助说明文档（原理 / 分镜剖析 / PPT 与 Pre 素材）**：[`docs/README.md`](docs/README.md)
- **最终演示视频（`150.05 s`）**：[`videos/demo.mp4`](videos/demo.mp4)
- **中英文正式论文报告**（[`report/README.md`](report/README.md)）：
  - **中文报告**：[`report/report_zh.md`](report/report_zh.md)
  - **English Report**：[`report/report_en.md`](report/report_en.md)
