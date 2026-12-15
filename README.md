# MuJoCo 桌面操作闭环控制 — 课程大作业

本项目受 Robot-Use Agent（RUA）范式启发，面向 **LIBERO（MuJoCo）** 与 **RoboTwin 2.0** 两个桌面操作基准，构建轻量级纯 Python 闭环控制系统：高层接入多模态大模型（支持 DeepSeek / 任意 OpenAI 兼容 VLM API）进行任务拆解与双视角状态检查，底层通过 OSC_POSE 运动原语执行避障抓取与放置，并在抓空、抓错或偏移时触发自主恢复闭环。

## 目录结构

```text
.
├── env/                       # 环境封装（仅适配 LIBERO MuJoCo 与 RoboTwin 2.0）
│   ├── base.py                # 统一 TabletopEnv 接口与观测/扰动配置
│   ├── libero_env.py          # LIBERO (MuJoCo/robosuite) 适配、双相机、摩擦/质量扰动
│   └── robotwin_env.py        # RoboTwin 2.0 适配（GPU 环境）
├── control/                   # 高层 VLM 闭环与底层运动原语
│   ├── vlm_client.py          # 零依赖 OpenAI 兼容 VLM 客户端（双视角拼图 + JSON 诊断）
│   ├── motion_primitives.py   # 避障接近、抓取、抬起、搬运放置、复位原语
│   └── closed_loop_agent.py   # 闭环状态机、抓空恢复策略、防死循环上限与视频导出
├── eval/                      # 自动评测与实验分析
│   ├── run_15_episodes.py     # 15 局随机评测、阶段得分（50/100）与原始日志导出
│   ├── run_ablation.py        # 对照/压力实验（开环 vs 闭环、单/双视角、低摩擦）
│   └── extract_failure_cases.py # 提取重抓成功录屏候选与失败案例
├── logs/                      # 原始运行日志（.jsonl）、汇总表与关键帧截图
└── README.md
```

## 快速运行

### 1. 环境准备
* **LIBERO（MuJoCo，支持 CPU OSMesa 与 GPU EGL）**：需安装 Python 3.11、`mujoco`、`robosuite==1.4.1`、`LIBERO`、`pillow`、`imageio`、`imageio-ffmpeg`（若使用本地 CPU 渲染需系统安装 `libosmesa6`）。
* **RoboTwin 2.0（GPU）**：设置环境变量 `ROBOTWIN_ROOT=/path/to/RoboTwin`。
* **VLM API Key**：
  ```bash
  export DEEPSEEK_LOW_API_KEY="sk-..."          # 默认调用 DeepSeek (deepseek-flash)
  # 或自定义任意 OpenAI 兼容接口：
  # export VLM_API_KEY="..." VLM_BASE_URL="https://..." VLM_MODEL="..."
  ```

### 2. 单局“抓空 $\to$ 视觉发现 $\to$ 自动重抓成功”实测与录屏
```bash
# 通过 --first-grasp-offset 注入首次抓取偏移扰动，稳定触发并录制闭环恢复过程
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 0 \
  --episodes 1 --mode closed_loop \
  --first-grasp-offset 0.055 0.0 \
  --record-video --save-keyframes
```
*(GPU 机器上把 `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` 换成 `MUJOCO_GL=egl` 即可高速渲染。)*

### 3. 运行 15 局自动评测与对照实验
```bash
# 15 局随机初始位置评测
python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 0 \
  --episodes 15 --mode closed_loop --first-grasp-offset 0.055 0.0

# 对照/压力实验（开环 vs 闭环、单视角 vs 双视角、正常 vs 低摩擦）
python3 eval/run_ablation.py --backend libero --suite libero_object --task-id 0 --episodes 15

# 提取重抓成功案例与典型失败案例
python3 eval/extract_failure_cases.py --exp-dir logs/<实验目录名>
```

## 组员分工（提交报告前填写）

| 组员 | 负责模块 | 具体内容 |
|---|---|---|
| 成员 1 | 环境与扰动（`env/`） | LIBERO/RoboTwin 场景封装、双相机配置、摩擦/质量与偏移扰动 |
| 成员 2 | 闭环控制（`control/`） | DeepSeek VLM 规划与状态诊断、OSC 运动原语、异常恢复状态机 |
| 成员 3 | 评测与报告（`eval/` & 报告） | 15 局自动评测、对照实验统计、失败案例分析与演示录屏 |
