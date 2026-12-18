# Closed-Loop Tabletop Manipulation in MuJoCo

<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

A lightweight, pure-Python closed-loop tabletop manipulation system built on **LIBERO (MuJoCo / robosuite)** (with an optional RoboTwin 2.0 adapter). Inspired by the Robot-Use Agent (RUA) paradigm, the framework couples a multimodal Vision-Language Model (VLM) for high-level task decomposition and dual-camera state verification with Operational Space Control (`OSC_POSE`) motion primitives, enabling autonomous detection and recovery from grasp and placement failures under zero privileged simulator information.

---

## Quick Navigation (Paper / PPT / Pre / Code)

Everything needed to understand the system, write the paper, build presentation slides, or deliver the oral presentation is self-contained in this repository:

| Resource | Purpose |
|---|---|
| **[`videos/demo.mp4`](videos/demo.mp4)** | **Final 2.5-min annotated H.264 demo video (`150.05 s`)**: open-loop failure vs. missed-grasp recovery, milk-carton wrong-object recovery, wrist visual servo, and `0.35x` friction / `2.0x` mass slip recovery |
| **[`docs/README.md`](docs/README.md)** | **Central Documentation Hub**: reading map by goal (Paper / PPT / Pre / Code) |
| **[`docs/system_walkthrough.md`](docs/system_walkthrough.md)** | **End-to-End Architecture & Code Map**: sequence diagram, module guide, plain-language concept explanations, metric formulas, and Fast-RUA / PEAR comparison |
| **[`docs/demo_storyboard_and_pre_guide.md`](docs/demo_storyboard_and_pre_guide.md)** | **Demo Failure Analysis & Pre Guide**: chapter-by-chapter timestamps, every failure & recovery breakdown, 10-slide PPT outline, Pre script, and 8 Q&A answers |
| **[`docs/paper_and_ppt_assets.md`](docs/paper_and_ppt_assets.md)** | **Ready-to-Use Tables & Figure Gallery**: 5-group benchmark & latency/token tables, 15×5 episode matrix, curated keyframes with bilingual captions, and academic wording pitfalls |
| **[`report/report_en.md`](report/report_en.md)** / **[`report/report_zh.md`](report/report_zh.md)** | **Completed Bilingual Technical Reports** (English & Simplified Chinese, populated with verified A40 results) |
| **[`logs/ablation_libero_libero_object_t5_comparison.md`](logs/ablation_libero_libero_object_t5_comparison.md)** | **Verified 5-Group × 15-Episode A40 Benchmark Table** (backed by 75 raw `.jsonl` traces & 225 keyframes: 172 dual-view + 53 `G3` global-only) |

### Verified 5-Group Benchmark Snapshot (`libero_object` Task 5, 15 Shuffled Eps / Group, `+55 mm` 1st-Grasp X Offset)

| Group | Mode | Camera | Friction / Mass | Success | Avg Score | Avg Steps (HL / Sim) | Recovery Rate | Avg Time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`G1_closed_loop_dual_cam`** | `closed_loop` | `both` | `1.00 / 1.00` | **100.0%** (15/15) | **100.00** | `4.33 / 464` | **83.3%** (`15/18`) | `53.1s` |
| **`G2_open_loop_no_recovery`** | `open_loop` | `both` | `1.00 / 1.00` | **0.0%** (0/15) | **3.33** | `2.00 / 353` | `N/A` (`0/0`) | `19.5s` |
| **`G3_closed_loop_global_only`** | `closed_loop` | `global_only` | `1.00 / 1.00` | **86.7%** (13/15) | **90.00** | `5.13 / 558` | `58.3%` (`14/24`) | `44.5s` |
| **`G4_closed_loop_physics_stress`** | `closed_loop` | `both` | `0.35 / 2.00` | **93.3%** (14/15) | **93.33** | `4.47 / 482` | `68.4%` (`13/19`) | `50.2s` |
| **`G5_closed_loop_wrist_servo`** | `closed_loop+servo` | `both` | `1.00 / 1.00` | **93.3%** (14/15) | **93.33** | `4.33 / 487` | `72.2%` (`13/18`) | `47.9s` |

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
│   ├── build_demo_video.py      # 2-3 min annotated H.264 (yuv420p) demo compiler
│   └── demo_manifest.json       # Tracked 5-chapter curated storyboard manifest for videos/demo.mp4
├── scripts/                     # One-click setup, test, smoke & full reproduction scripts
│   ├── setup_env.sh             # Virtualenv setup, pinned LIBERO install & self-check
│   ├── run_tests.sh             # Offline CPU pytest suite (42 unit tests)
│   ├── run_smoke.sh             # 1-episode missed-grasp recovery verification & recording
│   └── run_all.sh               # End-to-end G1-G5 evaluation + 2-3 min demo video reproduction
├── docs/                        # Complete self-service guides (architecture, storyboard, PPT/Pre, assets)
│   ├── README.md                # Documentation reading map
│   ├── system_walkthrough.md    # End-to-end architecture, code map, concepts & Fast-RUA/PEAR comparison
│   ├── demo_storyboard_and_pre_guide.md # Video chapter failure analyses, 10-slide PPT & Pre Q&A guide
│   └── paper_and_ppt_assets.md  # Quantitative tables, 15x5 matrix, keyframe gallery & wording checklist
├── report/                      # Formal bilingual technical reports (English & Chinese)
│   ├── README.md                # Report provenance & PDF export reference
│   ├── report_en.md             # Formal English technical report
│   └── report_zh.md             # Formal Simplified Chinese technical report
├── tests/                       # Offline CPU unit test suite (no MuJoCo rollout required)
├── logs/                        # Raw JSONL logs, summaries, case analyses & keyframes
├── videos/                      # Final demo video (`demo.mp4` tracked; raw episode clips gitignored)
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
# Run offline CPU unit tests (42 tests, no GPU/MuJoCo required)
bash scripts/run_tests.sh

# Run a 1-episode closed-loop smoke test (fail-fast + artifact check: offset -> VLM detection -> re-grasp)
bash scripts/run_smoke.sh

# Run the complete 5-group x 15-episode ablation suite (G1-G5), extract timelines, and build videos/demo_reproduced.mp4
# (preserves tracked videos/demo.mp4; uses tracked eval/demo_manifest.json automatically for Task 5)
bash scripts/run_all.sh

# Optional: resume committed logs/ (metrics-only if raw MP4s are absent), skip G5, or run a subset (supports --dry-run)
RESUME=1 bash scripts/run_all.sh
INCLUDE_WRIST_SERVO=0 RECORD_FIRST_N=3 bash scripts/run_all.sh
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
# Activate virtualenv and export .env credentials before running manual Python commands
source .venv/bin/activate
set -a && source .env && set +a

# Custom 15-episode randomized evaluation
MUJOCO_GL=egl python3 eval/run_15_episodes.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --mode closed_loop --camera-mode both \
  --shuffle-objects --first-grasp-offset 0.055 0.0 --grasp-noise-std 0.0 \
  --record-first-n 3 --save-keyframes

# Run selected ablation groups
MUJOCO_GL=egl python3 eval/run_ablation.py \
  --backend libero --suite libero_object --task-id 5 \
  --episodes 15 --camera-size 384 --record-first-n 15 --include-wrist-servo

# Extract recovery candidates, failure timelines & keyframe pointers
python3 eval/extract_failure_cases.py --exp-dir logs/<experiment_id>

# Reproduce the exact 5-chapter curated H.264 demo video (requires recorded raw clips in videos/)
python3 eval/build_demo_video.py --manifest eval/demo_manifest.json --strict-duration --output videos/demo_reproduced.mp4
```

> **Backend Note**: All primary experiments and tests target **LIBERO (MuJoCo)**. `env/robotwin_env.py` is provided as an optional adapter for RoboTwin 2.0 on GPU hosts with `ROBOTWIN_ROOT` configured.

---

## Technical Reports & Documentation

- **Documentation Hub (Architecture / Storyboard / PPT & Pre Assets)**: [`docs/README.md`](docs/README.md)
- **Final Annotated Demo Video (`150.05 s`)**: [`videos/demo.mp4`](videos/demo.mp4)
- **Formal Bilingual Reports** ([`report/README.md`](report/README.md)):
  - **English**: [`report/report_en.md`](report/report_en.md)
  - **简体中文**: [`report/report_zh.md`](report/report_zh.md)
