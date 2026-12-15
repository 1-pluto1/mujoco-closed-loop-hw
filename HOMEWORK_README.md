# MuJoCo 桌面操作闭环控制 — 课程大作业说明

本仓库基于开源 Robot-Use Agent 框架 [fast-rua/ORA](https://github.com/fast-rua/ORA) 二次开发，实现高层多模态大模型（规划、Code Mode 决策与视觉状态自检）与底层控制/运动规划（LIBERO MuJoCo / RoboTwin 2.0）的闭环抓取放置系统。

## 1. 目录结构（按课程大作业要求整理）

```text
.
├── env/                   # 场景与任务配置（LIBERO MuJoCo & RoboTwin 2.0、双相机、15 局种子与扰动变体）
│   └── task_specs.py
├── control/               # 闭环状态机、防死循环恢复策略（RecoveryPolicy）、阶段打分（50/100）与 ORA 封装
│   ├── recovery_policy.py
│   └── ora_runner.py
├── eval/                  # 15 局自动测试脚本、2 组对照实验脚本、失败/重抓案例提取脚本
│   ├── run_15_episodes.py
│   ├── run_ablation.py
│   └── extract_failure_cases.py
├── logs/                  # 15 局原始运行日志（.jsonl）、统计汇总表与精选截图
├── ora/ & ora-pi/         # ORA 核心 Agent 循环、3D 感知与运动工具底座
├── scripts/               # ORA 官方安装与运行入口（./scripts/ora）
└── HOMEWORK_README.md     # 本运行说明
```

## 2. 开发机 ↔ GitHub ↔ GPU 机器协作流程

1. **无卡开发机（改代码、写脚本、先跑 dry-run 验证流程）**：
   ```bash
   python3 eval/run_15_episodes.py --task libero_pick_place --dry-run
   git add env/ control/ eval/ HOMEWORK_README.md
   git commit -m "update homework scripts"
   git push origin main
   ```
2. **GPU 机器（NVIDIA GPU >= 24GB 跑 LIBERO，>= 32GB 跑 RoboTwin）**：
   ```bash
   git clone https://github.com/1-pluto1/mujoco-closed-loop-hw.git
   cd mujoco-closed-loop-hw
   uv sync --all-extras --locked

   # 安装 LIBERO（纯 MuJoCo，推荐主力）或 RoboTwin
   ./scripts/ora setup --env libero
   # ./scripts/ora setup --env robotwin

   # 配置大模型 API Key（默认 DeepSeek；也可用 `./scripts/ora providers add` 接入任意 OpenAI 兼容 API）
   ./scripts/ora providers key DEEPSEEK_LOW_API_KEY
   ```
   > 若想在无 GPU 机器上单独体验 ORA 本地 CPU 版 LIBERO，也可运行 `./scripts/ora setup && ./scripts/ora local --confirm-launch`。

## 3. 运行 15 局自动评测与对照实验

```bash
# 1) 连跑 15 局随机初始位置（LIBERO 闭环）
python3 eval/run_15_episodes.py \
  --task libero_pick_place \
  --mode closed_loop \
  --perturbation none \
  --episodes 15 \
  --gpu 0

# 2) 运行 2 组对照/压力实验（开环 vs 闭环、正常 vs 扰动）
python3 eval/run_ablation.py --task libero_pick_place --episodes 15 --gpu 0

# 3) 提取“抓空后重抓成功”的演示候选 & 典型失败案例
python3 eval/extract_failure_cases.py --exp-dir logs/libero_pick_place_closed_loop_none

# 4) 把跑完的原始日志推回 GitHub（切勿提交 .mp4 或 .env）
git add logs/
git commit -m "exp: upload 15-episode raw logs and ablation summary"
git push origin main
```

## 4. 录屏与复盘命令

ORA 会自动封存每局运行的轨迹与相机画面，导出 2~3 分钟课堂演示录屏（需包含一次抓空后自动重抓成功）：
```bash
./scripts/ora watch <RUN_ID>     # 终端回放每步推理、工具调用与恢复过程
./scripts/ora replay <RUN_ID>    # 浏览器回放或导出演示视频（.mp4 本地保存，不推 Git）
```

## 5. 组员分工（提交报告前填写）

| 组员姓名 | 负责模块 | 具体内容 |
|---|---|---|
| 成员 1 | 环境与场景（`env/`） | LIBERO/RoboTwin 桌面场景配置、双相机校验与扰动设计 |
| 成员 2 | 闭环控制（`control/`） | ORA Agent 接入、VLM 提示词与异常恢复/防死循环逻辑 |
| 成员 3 | 评测与报告（`eval/` & 报告） | 15 局评测、对照实验数据分析、失败案例分析与演示录屏 |
