# MuJoCo 桌面操作闭环控制 — 课程大作业

本项目受 Robot-Use Agent（RUA）范式启发，面向 **LIBERO（MuJoCo）** 与 **RoboTwin 2.0** 两个桌面操作基准，构建轻量级纯 Python 闭环控制系统：高层接入多模态大模型（支持 DeepSeek / 任意 OpenAI 兼容 VLM API）进行任务拆解与双视角状态检查，底层通过 OSC_POSE 运动原语执行避障抓取与放置，并在抓空、抓错或偏移时触发自主恢复闭环。

## 目录结构

```text
.
├── env/                       # 环境封装（仅适配 LIBERO MuJoCo 与 RoboTwin 2.0）
│   ├── base.py                # 统一 TabletopEnv 接口与观测/扰动配置
│   ├── libero_env.py          # LIBERO (MuJoCo/robosuite) 适配、双相机、物体打乱、目标阶段计分与物理扰动
│   └── robotwin_env.py        # RoboTwin 2.0 适配（GPU 环境）
├── control/                   # 高层 VLM 闭环与底层运动原语
│   ├── vlm_client.py          # 零依赖 OpenAI 兼容 VLM 客户端（双视角拼图 + JSON 诊断）
│   ├── vision_estimator.py    # 针孔相机 RGB-D 像素反投影与 3D 桌面坐标估计
│   ├── motion_primitives.py   # 避障接近、抓取、抬起、搬运放置、复位原语
│   └── closed_loop_agent.py   # 闭环状态机、抓空/放置恢复策略、腕部视觉伺服与视频导出
├── eval/                      # 自动评测、实验分析与演示视频编译
│   ├── run_15_episodes.py     # 15 局随机评测（物体洗牌、阶段得分 50/100、IK 扰动与日志）
│   ├── run_ablation.py        # 对照/压力实验（G1~G5 分组过滤、自动提取失败与汇总表）
│   ├── extract_failure_cases.py # 提取重抓/失败案例的 VLM 判决时间线与关键帧路径
│   └── build_demo_video.py    # 编译 2~3 分钟带标题卡/章节/实时字幕的 H.264 演示视频
├── tests/                     # CPU 离线单元测试（无需 MuJoCo 即可验证逻辑）
├── logs/                      # 原始运行日志（.jsonl）、汇总表与关键帧截图
├── videos/                    # 录制的双视角 MP4 与编译后的演示视频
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
  --backend libero --suite libero_object --task-id 5 \
  --episodes 1 --mode closed_loop \
  --shuffle-objects --first-grasp-offset 0.055 0.0 \
  --record-video --save-keyframes
```
*(GPU 机器上把 `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` 换成 `MUJOCO_GL=egl` 即可高速渲染。)*

### 3. 运行 15 局自动评测与对照实验
```bash
# 15 局随机物体洗牌与初始位置评测（支持 --grasp-noise-std / --wrist-servo / --no-shuffle-objects）
python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --mode closed_loop \
  --shuffle-objects --first-grasp-offset 0.055 0.0 --grasp-noise-std 0.0

# 5 组对照/压力实验（G1 双视角闭环 / G2 开环 / G3 仅全局 / G4 低摩擦高负载 / 可选 G5 腕部伺服）
python3 eval/run_ablation.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --camera-size 384 --record-first-n 3 --include-wrist-servo

# 仅重跑指定分组（例如仅跑 G3）
python3 eval/run_ablation.py --groups G3 --episodes 15

# 提取重抓成功案例与典型失败案例（含 VLM 时间线与关键帧）
python3 eval/extract_failure_cases.py --exp-dir logs/<实验目录名>

# 自动编译 2~3 分钟带标注与实验结果汇总的演示视频（H.264 yuv420p）
python3 eval/build_demo_video.py --auto --output videos/demo_compiled.mp4
```

### 4. 运行 CPU 单元测试
```bash
.venv/bin/python -m pytest tests/
```

## 组员分工（提交报告前填写）

| 组员 | 负责模块 | 具体内容 |
|---|---|---|
| 成员 1 | 环境与扰动（`env/`） | LIBERO/RoboTwin 场景封装、双相机配置、摩擦/质量与偏移扰动 |
| 成员 2 | 闭环控制（`control/`） | DeepSeek VLM 规划与状态诊断、OSC 运动原语、异常恢复状态机 |
| 成员 3 | 评测与报告（`eval/` & 报告） | 15 局自动评测、对照实验统计、失败案例分析与演示录屏 |
