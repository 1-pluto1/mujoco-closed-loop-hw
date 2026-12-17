# MuJoCo 桌面操作闭环控制 — 课程大作业

本项目受 Robot-Use Agent（RUA）范式启发，面向 **LIBERO（MuJoCo）**（主实验验证后端，另提供 RoboTwin 2.0 可选接口适配）构建轻量级纯 Python 桌面操作闭环控制系统：
- **纯 RGB-D 无特权感知**：仅使用第三人称全局相机（RGB-D）与腕部相机（RGB）及机器人本体位姿，不向策略暴露任何仿真真值坐标。
- **高层多模态大模型闭环**：支持 DeepSeek / 任意 OpenAI 兼容 VLM API，完成 ≥3 步任务拆解、网格 2D 定位（反投影至 3D 世界坐标）及每步执行后的双视角状态检查。
- **底层 OSC/IK 运动原语与异常恢复**：通过 `OSC_POSE` 运动原语实现避障抓取、搬运放置与复位；在出现**抓空、抓错物体、偏移、放偏掉落、未松手**时自动触发恢复闭环（并支持可选腕部视觉伺服 `--wrist-servo`），同时设置重试与总步数上限防止死循环。
- **随机打乱与可控扰动评测**：每局在桌面 6 个物体（1 个目标 + 5 个干扰物）与目标篮子之间真实打乱初始位姿，精确按 BDDL 目标判定阶段得分（抓起目标 50 分 / 放入目标容器 100 分），并支持首抓偏移、IK 执行噪声、低摩擦与质量变化等可控扰动。

## 目录结构

```text
.
├── env/                         # 环境封装（主后端 LIBERO MuJoCo + 可选 RoboTwin 2.0 适配）
│   ├── base.py                  # 统一 TabletopEnv 接口与无特权 Observation 定义
│   ├── libero_env.py            # LIBERO 适配：双相机、物体位姿打乱、目标阶段计分、摩擦/质量扰动
│   └── robotwin_env.py          # RoboTwin 2.0 可选适配接口（GPU 环境）
├── control/                     # 高层 VLM 闭环与底层 OSC/IK 运动原语
│   ├── vlm_client.py            # 零依赖 OpenAI 兼容 VLM 客户端（双视角拼图 + JSON 诊断）
│   ├── vision_estimator.py      # 针孔相机 RGB-D 像素反投影与 3D 桌面坐标估计
│   ├── motion_primitives.py     # 避障接近、抓取、抬起、搬运放置、复位原语
│   └── closed_loop_agent.py     # 闭环状态机、抓/放双阶段恢复、腕部伺服、IK 噪声与 HUD 视频导出
├── eval/                        # 自动评测、对照实验与演示视频编译
│   ├── run_15_episodes.py       # 15 局随机评测（物体洗牌、阶段得分 50/100、扰动与遥测日志）
│   ├── run_ablation.py          # 对照/压力实验（G1~G5 分组筛选、自动提取案例与汇总对比表）
│   ├── extract_failure_cases.py # 提取重抓/失败案例的 VLM 判决时间线与关键帧路径
│   └── build_demo_video.py      # 自动合成 2~3 分钟带标题卡/章节/实时标注的 H.264 演示视频
├── scripts/                     # 一键环境配置、测试、单局验收与全量复现脚本
│   ├── setup_env.sh             # 创建虚拟环境、安装依赖、可选克隆 LIBERO 并自检
│   ├── run_tests.sh             # 一键运行全部离线 CPU 单元测试（无需 GPU/MuJoCo）
│   ├── run_smoke.sh             # 一键运行 1 局抓空->视觉发现->重抓成功实测并录屏
│   └── run_all.sh               # 一键跑完 15 局对照实验 + 案例提取 + 合成 2~3 分钟演示视频
├── tests/                       # CPU 离线单元测试（27 项）
├── logs/                        # 原始运行日志（.jsonl）、汇总表、案例分析与关键帧截图
├── videos/                      # 录制的双视角 MP4 与合成后的演示视频（gitignored）
├── requirements.txt             # Python 核心、LIBERO 与测试依赖
├── .env.example                 # 环境变量模板（API Key / LIBERO_ROOT / MUJOCO_GL）
└── README.md
```

## 快速开始（一键脚本）

### 1. 环境安装与配置
需要 **Python 3.11**（Linux GPU 推荐 `MUJOCO_GL=egl`，无 GPU 本地渲染需安装 `libosmesa6` 并使用 `MUJOCO_GL=osmesa`）：

```bash
# 1) 一键建 .venv 并安装全部依赖（如需自动克隆并安装 LIBERO，追加 --with-libero）
bash scripts/setup_env.sh --with-libero
# 若已有现成 LIBERO 源码，可跳过 --with-libero，改为在 .env 中设置 LIBERO_ROOT=/path/to/LIBERO

# 2) 配置 VLM API Key（复制模板并填入密钥）
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_LOW_API_KEY（或 VLM_API_KEY + VLM_BASE_URL + VLM_MODEL）

# 3) 再次自检环境
bash scripts/setup_env.sh --check-only
```

### 2. 一键验证与运行
```bash
# 离线 CPU 单元测试（无需 GPU/MuJoCo，验证洗牌、目标计分、恢复状态机与视频合成）
bash scripts/run_tests.sh

# 单局快速验收：注入首次抓取偏移 -> VLM 识别抓空 -> 自动重抓成功，并导出录屏与关键帧
bash scripts/run_smoke.sh

# 端到端全量复现：G1~G4 x 15 局对照实验 + 失败/恢复时间线提取 + 合成 2~3 分钟演示视频
bash scripts/run_all.sh

# 可选：包含 G5 腕部视觉伺服组，或仅跑指定分组（支持 --dry-run 先预览命令）
INCLUDE_WRIST_SERVO=1 bash scripts/run_all.sh
ABLATION_GROUPS="G1 G3" EPISODES=15 bash scripts/run_all.sh
```

## 常用手动命令（自定义实验）

```bash
# 15 局随机物体洗牌评测（默认 task-id=5: tomato sauce -> basket）
MUJOCO_GL=egl python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --mode closed_loop \
  --shuffle-objects --first-grasp-offset 0.055 0.0 --grasp-noise-std 0.0 \
  --record-first-n 3 --save-keyframes

# 5 组对照/压力实验（G1 双视角闭环 / G2 开环 / G3 仅全局 / G4 低摩擦0.35+重物2.0 / G5 腕部伺服）
MUJOCO_GL=egl python3 eval/run_ablation.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --camera-size 384 --record-first-n 3 --include-wrist-servo

# 提取指定实验目录的恢复候选与典型失败案例（含 VLM 时间线与关键帧路径）
python3 eval/extract_failure_cases.py --exp-dir logs/<实验目录名>

# 自动编译 2~3 分钟带标注与定量结果汇总卡的演示视频（H.264 yuv420p）
python3 eval/build_demo_video.py --auto --output videos/demo_final_2_3min.mp4
```

> **说明**：本项目主实验与验收默认基于 **LIBERO（MuJoCo）** 运行；`env/robotwin_env.py` 为 RoboTwin 2.0 预留的可选适配层（需 GPU 机器额外配置 `ROBOTWIN_ROOT`）。

## 组员分工（提交报告前填写）

| 组员 | 负责模块 | 具体内容 |
|---|---|---|
| 成员 1 | 环境与扰动（`env/`） | LIBERO 场景封装、双相机配置、物体位姿打乱、目标阶段计分与摩擦/质量扰动 |
| 成员 2 | 闭环控制（`control/`） | VLM 规划与双视角诊断、OSC/IK 运动原语、抓/放双阶段异常恢复与视频 HUD |
| 成员 3 | 评测与报告（`eval/` & 报告） | 15 局自动评测、对照实验统计、失败案例分析、2~3 分钟演示录屏与课程报告 |
