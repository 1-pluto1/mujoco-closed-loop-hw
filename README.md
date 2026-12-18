# Closed-Loop Tabletop Manipulation in MuJoCo

<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

A lightweight, pure-Python closed-loop tabletop manipulation system built on **LIBERO (MuJoCo / robosuite)** (with an optional RoboTwin 2.0 adapter). Inspired by the Robot-Use Agent (RUA) paradigm, the framework couples a multimodal Vision-Language Model (VLM) for high-level task decomposition and dual-camera state verification with Operational Space Control (`OSC_POSE`) motion primitives, enabling autonomous detection and recovery from grasp and placement failures under zero privileged simulator information.

---

## Key Features

- **Zero-Privilege Pure RGB-D Perception**: The policy receives only third-person RGB-D imagery, wrist-mounted RGB imagery, pinhole camera calibration (`K`, `T_w_c`), and robot end-effector proprioception. No simulator ground-truth object poses, segmentation masks, or oracle predicates are exposed.
- **Dual-Stage Visual Closed-Loop Recovery**: Every execution step is inspected across global and wrist views. Explicit state-machine recovery branches handle `MISSED_GRASP`, `WRONG_OBJECT`, `MISALIGNED`, `DROPPED_OUTSIDE`, and `STILL_HOLDING`, complemented by optional eye-in-hand visual servoing (`--wrist-servo`) and strict retry/step bounds against infinite loops.
- **Collision-Free Tabletop Randomization & Strict Target Scoring**: Each episode shuffles all movable tabletop objects (1 target + 5 distractors in `libero_object`) across collision-free slots with random Z-axis yaw while preserving resting heights. Stage scores (`0 / 50 / 100`) are enforced strictly against BDDL-parsed target bodies, never crediting distractor lifts.
- **Reproducible Evaluation & Video Pipeline**: Automated 15-episode evaluation, 5-group ablation/stress-test orchestration (`G1`–`G5`), VLM timeline & keyframe extraction, and an H.264 (`yuv420p`) 2–3 minute annotated demonstration video compiler with strict duration enforcement.

---

## System Architecture

```mermaid
flowchart LR
    Env["LIBERO MuJoCo Env<br/>Global RGB-D + Wrist RGB<br/>Object Shuffling & Perturbations"]
    Plan["VLM Grounding & Planning<br/>0-100 Grid + >=3-Step Plan"]
    Proj["RGB-D 3D Unprojection<br/>K, T_w_c + Median Depth"]
    Ctrl["OSC_POSE Motion Primitives<br/>Obstacle-Clearing Hover / Grasp / Place"]
    Verify["VLM Dual-View Inspector<br/>after_grasp / after_place"]
    Recover["Recovery Controller<br/>Release / Reset / Re-Ground / Wrist Servo"]

    Env --> Plan --> Proj --> Ctrl --> Env
    Env --> Verify
    Verify -- "GRASPED / PLACED_SUCCESS" --> Ctrl
    Verify -- "MISSED / WRONG / DROPPED / HOLDING" --> Recover --> Proj
```

---

## Repository Structure

```text
.
├── env/                         # Tabletop environment adapters & physics perturbations
│   ├── base.py                  # Abstract TabletopEnv interface & zero-privilege Observation
│   ├── libero_env.py            # LIBERO adapter: dual cameras, shuffling, BDDL target scoring
│   └── robotwin_env.py          # Optional RoboTwin 2.0 adapter (GPU environment)
├── control/                     # High-level VLM closed-loop agent & low-level OSC primitives
│   ├── vlm_client.py            # Zero-dependency OpenAI-compatible VLM client
│   ├── vision_estimator.py      # Gridded overlay & pinhole RGB-D 2D-to-3D unprojection
│   ├── motion_primitives.py     # Obstacle-clearing approach, grasp, transport, place & reset
│   └── closed_loop_agent.py     # Closed-loop state machine, recovery, IK noise & HUD video export
├── eval/                        # Automated evaluation, ablations & video compilation
│   ├── run_15_episodes.py       # 15-episode randomized benchmark & telemetry exporter
│   ├── run_ablation.py          # G1-G5 ablation orchestrator & Markdown comparison generator
│   ├── extract_failure_cases.py # Recovery & failure VLM timeline / keyframe extractor
│   └── build_demo_video.py      # 2-3 min annotated H.264 (yuv420p) demo compiler
├── scripts/                     # One-click setup, test, smoke & full reproduction scripts
│   ├── setup_env.sh             # Virtualenv setup, pinned LIBERO install & self-check
│   ├── run_tests.sh             # Offline CPU pytest suite (38 unit tests)
│   ├── run_smoke.sh             # 1-episode missed-grasp recovery verification & recording
│   └── run_all.sh               # End-to-end G1-G4/G5 evaluation + 2-3 min demo video build
├── report/                      # Formal bilingual technical reports (English & Chinese)
│   ├── README.md                # Report structure & result synchronization guide
│   ├── report_en.md             # Formal English technical report
│   └── report_zh.md             # Formal Simplified Chinese technical report
├── tests/                       # Offline CPU unit test suite (no MuJoCo rollout required)
├── logs/                        # Raw JSONL logs, summaries, case analyses & keyframes
├── videos/                      # Recorded MP4 episodes & compiled demo videos (gitignored)
├── requirements.txt             # Python runtime, LIBERO & test dependencies
├── .env.example                 # Environment variable configuration template
├── README.md                    # Project documentation (English)
└── README_zh.md                 # Project documentation (Simplified Chinese)
```

---

## Environment Setup

**Requirements**: Python 3.11, Linux with GPU EGL rendering (`MUJOCO_GL=egl`, recommended) or CPU OSMesa rendering (`libosmesa6`, `MUJOCO_GL=osmesa`).

```bash
# 1. Create virtualenv, install dependencies, and clone pinned LIBERO (commit 8f1084e3)
bash scripts/setup_env.sh --with-libero
# If using an existing LIBERO checkout, omit --with-libero and set LIBERO_ROOT in .env.

# 2. Configure VLM API credentials (OpenAI-compatible endpoint)
cp .env.example .env
# Edit .env and set DEEPSEEK_LOW_API_KEY (or VLM_API_KEY, VLM_BASE_URL, VLM_MODEL).

# 3. Verify environment integrity
bash scripts/setup_env.sh --check-only
```

---

## Quickstart (One-Click Scripts)

```bash
# Run offline CPU unit tests (38 tests, no GPU/MuJoCo required)
bash scripts/run_tests.sh

# Run a 1-episode closed-loop smoke test (injected first-grasp offset -> VLM detection -> re-grasp)
bash scripts/run_smoke.sh

# Run the complete 15-episode ablation suite (G1-G4), extract timelines, and compile the 2-3 min demo video
bash scripts/run_all.sh

# Optional: resume an interrupted run, include G5 (wrist servo), or run a subset (supports --dry-run)
RESUME=1 bash scripts/run_all.sh
INCLUDE_WRIST_SERVO=1 bash scripts/run_all.sh
ABLATION_GROUPS="G1 G3" EPISODES=15 bash scripts/run_all.sh
```

---

## Evaluation Protocol & Ablation Matrix

- **Primary Benchmark**: LIBERO `libero_object` Task 5 (`pick up the tomato sauce and place it in the basket`), containing **6 movable tabletop objects** (1 target + 5 distractors) and 1 goal basket.
- **Stage Scoring**: `0` (not grasped), `50` (verified target object lifted `> 4.5 cm`; distractor lifts receive `0`), `100` (official `check_success()` passed).
- **Reported Metrics**: Success Rate, Average Stage Score, Dual-Granularity Steps (`Avg Steps (HL / Sim)`), VLM Calls, Recovery Rate, Wall-Clock Latency, and Token Usage.
- **Controllable Perturbations**: Tabletop object shuffling (`--shuffle-objects`), first-grasp XY offset (`--first-grasp-offset`), seeded IK execution noise (`--grasp-noise-std`), sliding friction scaling (`--friction-scale`), and object mass/inertia scaling (`--mass-scale`).

| Group | Mode | Camera | Friction | Mass | Purpose |
|---|---|---|---:|---:|---|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00` | `1.00` | Primary dual-view closed-loop baseline |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00` | `1.00` | Open-loop control without visual verification |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00` | `1.00` | Single-view vs. dual-view camera ablation |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35` | `2.00` | Low-friction & high-mass physical stress test |
| `G5_closed_loop_wrist_servo` *(opt.)* | `closed_loop+servo` | `both` | `1.00` | `1.00` | Calibrated eye-in-hand pre-grasp servoing |

---

## Manual CLI Reference

```bash
# Custom 15-episode randomized evaluation
MUJOCO_GL=egl python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --mode closed_loop --camera-mode both \
  --shuffle-objects --first-grasp-offset 0.055 0.0 --grasp-noise-std 0.0 \
  --record-first-n 3 --save-keyframes

# Run selected ablation groups
MUJOCO_GL=egl python3 eval/run_ablation.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --camera-size 384 --record-first-n 3 --include-wrist-servo

# Extract recovery candidates, failure timelines & keyframe pointers
python3 eval/extract_failure_cases.py --exp-dir logs/<experiment_id>

# Compile a strict 2-3 minute annotated H.264 (yuv420p) demo video
python3 eval/build_demo_video.py --auto --strict-duration --output videos/demo_final_2_3min.mp4
```

> **Backend Note**: All primary experiments and tests target **LIBERO (MuJoCo)**. `env/robotwin_env.py` is provided as an optional adapter for RoboTwin 2.0 on GPU hosts with `ROBOTWIN_ROOT` configured.

---

## Technical Reports

Formal bilingual technical report drafts are maintained under [`report/`](report/README.md):
- **English**: [`report/report_en.md`](report/report_en.md)
- **简体中文**: [`report/report_zh.md`](report/report_zh.md)
