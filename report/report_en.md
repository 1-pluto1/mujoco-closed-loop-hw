# Closed-Loop Vision-Language Tabletop Manipulation in MuJoCo Using Pure RGB-D Perception

> **Document Note**: Formal English technical report (Chinese counterpart available at [`report_zh.md`](report_zh.md)). All quantitative metrics and case studies below come directly from the 5-group, 75-episode full-recording evaluation run on the Lab NVIDIA A40 cluster (MuJoCo EGL headless rendering, code commit `bd42397`, pinned LIBERO commit `8f1084e`, VLM `deepseek-flash`), backed by raw logs and keyframes under [`logs/`](../logs/).

---

## Abstract

Tabletop object manipulation in cluttered environments frequently fails under open-loop execution due to visual localization drift, distractor interference, grasp slippage, and placement inaccuracies. Built on **LIBERO (MuJoCo / robosuite)** and inspired by the Robot-Use Agent (RUA) paradigm, this work presents a lightweight, pure-Python closed-loop manipulation framework operating under **zero privileged simulator information**. The policy consumes only third-person RGB-D imagery, eye-in-hand wrist RGB imagery, pinhole camera calibration parameters, and robot end-effector proprioception. A multimodal Vision-Language Model (VLM) performs multi-step task decomposition, coordinate-grid visual grounding, and dual-view post-action state verification, while low-level Operational Space Control (`OSC_POSE`) primitives execute obstacle-clearing pick-and-place motions. Upon detecting missed grasps, wrong-object grasps, misalignment, out-of-container drops, or unreleased grasps, an explicit state machine triggers targeted recovery actions and optional eye-in-hand visual servoing within bounded retry and step budgets. Across a 5-group, 75-episode evaluation suite featuring 5 tabletop distractors, collision-free per-episode object shuffling, strict BDDL target-only stage scoring (`0 / 50 / 100`), and a `+5.5 cm` first-grasp offset perturbation, our dual-camera closed-loop baseline achieves **100.0% (15/15)** task success and **100.00** average stage score versus **0.0% (0/15)** / **3.33** for open-loop execution, while maintaining **93.3% (14/15)** success under combined `0.35x` low-friction and `2.0x` heavy-mass physical stress.

**Keywords**: Embodied AI, MuJoCo, Vision-Language Models, Pure RGB-D Grounding, Closed-Loop Control, Autonomous Failure Recovery

---

## 1. Introduction

Multimodal Vision-Language Models (VLMs) offer strong zero-shot semantic reasoning for open-vocabulary robotic manipulation. However, chaining high-level VLM plans directly to low-level inverse kinematics (IK) or operational space control (OSC) primitives in open-loop fashion remains brittle in realistic physical scenes: (1) small 2D pixel or depth estimation errors induce grasp misses; (2) nearby tabletop distractors cause accidental wrong-object grasps or collisions; (3) reduced surface friction and heavier object masses promote mid-transport slippage; and (4) without visual execution feedback, single-step errors propagate irreversibly.

To address these failure modes, we build an end-to-end visual closed-loop tabletop manipulation system in MuJoCo with three main engineering contributions:
1. **Zero-Privilege Pure RGB-D Grounding**: The policy never accesses ground-truth object poses, segmentation masks, or oracle success predicates; 3D manipulation targets are reconstructed solely from gridded RGB views, metric depth, and camera intrinsics/extrinsics.
2. **Dual-Stage Visual Verification & Recovery State Machine**: Explicit visual checks after both grasp and placement handle five failure categories (`MISSED_GRASP`, `WRONG_OBJECT`, `MISALIGNED`, `DROPPED_OUTSIDE`, `STILL_HOLDING`) with standalone global-view re-grounding, optional wrist-camera visual servoing, and bounded retry/step caps.
3. **Reproducible Randomized Evaluation Pipeline**: Collision-free shuffling across cluttered multi-object tabletop scenes, strict target-only stage scoring, dual-granularity step telemetry, and a configurable 5-group ablation and stress-testing harness.

---

## 2. System Architecture and Methodology

### 2.1 System Overview

The system adopts a three-tier modular architecture decoupling simulation (`env/`), perception and closed-loop state-machine reasoning (`control/`), and automated evaluation (`eval/`), as illustrated in Figure 1. All VLM communication uses a zero-dependency OpenAI-compatible HTTP client supporting interchangeable multimodal model backends.

```mermaid
flowchart LR
    subgraph Sim["MuJoCo / LIBERO Environment (env/)"]
        S1["Cluttered Tabletop Scene<br/>(1 Target + 5 Distractors + Basket)"]
        S2["Dual-Camera Observations<br/>Global RGB-D + Wrist RGB"]
        S3["Shuffling & Perturbations<br/>Pose Shuffle / Friction / Mass"]
    end

    subgraph Agent["High-Level VLM & State Machine (control/)"]
        A1["Visual Grounding & Planning<br/>ground_scene (0-100 Grid)"]
        A2["Pinhole RGB-D Unprojection<br/>K, T_w_c + 5x5 Median Depth"]
        A3["Dual-View State Inspector<br/>verify_state (after_grasp / after_place)"]
        A4["Recovery & Wrist Servoing<br/>Reset / Re-Ground / Eye-in-Hand Align"]
    end

    subgraph Low["Low-Level Primitives (control/motion_primitives.py)"]
        L1["OSC_POSE Proportional Control<br/>Hover -> Grasp -> Transport & Place"]
    end

    S1 --> S2 --> A1 --> A2 --> L1 --> S1
    S2 --> A3
    A3 -- "GRASPED / PLACED_SUCCESS" --> L1
    A3 -- "MISSED / WRONG / DROPPED / HOLDING" --> A4 --> A2
```

*Figure 1: Architecture of the zero-privilege pure RGB-D dual-view closed-loop manipulation framework.*

### 2.2 Zero-Privilege Pure RGB-D 3D Localization

To estimate 3D grasp and placement coordinates without simulator ground truth (`control/vision_estimator.py`, `control/vlm_client.py`), perception proceeds in two stages:

1. **Standalone Gridded Global Grounding**: The third-person global RGB image (`agentview`) is scaled up to a `512px` maximum edge cap and overlaid with a 0–100 normalized yellow coordinate grid (10% grid lines, 20% border labels). `ground_scene()` always submits the standalone global image rather than a side-by-side composite, preventing horizontal coordinate halving artifacts common in stitched dual-view prompts. The VLM emits structured JSON containing target and container descriptions, normalized centers $(x_{\text{norm}}, y_{\text{norm}})$, and a multi-step plan ($\ge 3$ steps).
2. **Pinhole Camera Unprojection**: Normalized image coordinates map to upright depth-map pixel $(u, v)$. A $5\times 5$ median filter over valid depths ($0.1\,\text{m} < d < 5.0\,\text{m}$) yields robust surface depth $z_m$. Adding a surface-to-centroid ray offset $\delta_s$ (default $0.025\,\text{m}$) gives $z_{\text{eff}} = z_m + \delta_s$, which unprojects to world coordinates via camera intrinsics $K \in \mathbb{R}^{3\times 3}$ and extrinsics $T_{w,c} \in \mathrm{SE}(3)$:

$$
\mathbf{p}_c = z_{\text{eff}}\, K^{-1}\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} \mathbf{p}_w \\ 1 \end{bmatrix} = T_{w,c}\begin{bmatrix} \mathbf{p}_c \\ 1 \end{bmatrix}
$$

The resulting height $z_w$ is clamped to $[0.015, 0.25]\,\text{m}$ to guard against depth outliers driving the end-effector into the table surface.

### 2.3 Low-Level `OSC_POSE` Motion Primitives

`control/motion_primitives.py` wraps `TabletopEnv.step_osc(dpos, gripper)` into reusable manipulation primitives:
- **Proportional End-Effector Servoing (`move_to`)**: Computes Cartesian error $\mathbf{e} = \mathbf{p}_{\text{target}} - \mathbf{p}_{\text{eef}}$ and commands $\Delta\mathbf{p} = \mathrm{clip}(k_p \mathbf{e}, -1, 1)$ ($k_p = 6.0$) until convergence, stall early-exit ($< 2\,\text{mm}$ displacement over 10 consecutive steps), or step budget expiration.
- **Obstacle-Clearing Traversal (`move_above_avoiding_obstacles`)**: Vertical ascent to safe clearance height $z_{\text{clear}} \ge 0.30\,\text{m}$ precedes every horizontal transfer, keeping the end-effector and held object clear of tabletop distractors and basket walls.
- **Pick, Place, and Reset Primitives**: `approach_grasp_and_lift` executes open $\to$ hover $\to$ descend $\to$ close $\to$ inspection lift; `transport_and_place` carries the object at clearance height, descends above the goal container, releases, and retreats; `release_and_reset_pose` opens the gripper and retracts cleanly without descending below the current height.

### 2.4 Dual-Stage Visual Verification and Recovery State Machine

In `closed_loop` mode, `ClosedLoopAgent` (`control/closed_loop_agent.py`) invokes `verify_state()` on clean, ungridded side-by-side Global + Wrist views after both grasping (`after_grasp`) and placement (`after_place`):

| Stage | VLM Verdict | Semantics | Recovery Policy |
|---|---|---|---|
| `after_grasp` | `GRASPED` | Target securely held between fingers and lifted | Proceed to transport and placement |
| `after_grasp` | `MISSED_GRASP` / `WRONG_OBJECT` / `MISALIGNED` | Empty gripper, distractor grasped, or off-center | `release_and_reset_pose()` $\to$ standalone global `ground_scene()` re-localization $\to$ retry grasp |
| `after_place` | `PLACED_SUCCESS` | Target resting inside basket with open gripper | Terminate episode with success |
| `after_place` | `STILL_HOLDING` | Object failed to release above container | Re-ground goal container $\to$ direct retry with lower release height and extended hold; fall back to reset + re-grasp cycle if still unplaced |
| `after_place` | `DROPPED_OUTSIDE` | Object landed on table outside container | `release_and_reset_pose()` $\to$ standalone global `ground_scene()` re-localization $\to$ start next grasp-and-place cycle |

**Optional Eye-in-Hand Visual Servoing (`--wrist-servo`)**: Prior to descending, the robot hovers at $z = 0.24\,\text{m}$ above the estimated target and submits a crosshair-overlaid wrist image to `wrist_align()`. Detected pixel offsets $(u_w, v_w)$ refine target XY via configurable, validated backend calibration (`scale_m=0.16`, `max_delta_m=0.045`, LIBERO axis map `(-1.0, -1.0)`).

**Failure-Memory Feedback, Anti-Stuck Exploration, and Proprioceptive Slip Awareness**: Each recovery call to `ground_scene()` receives concise prior failure feedback so the VLM adjusts systematic localization offsets. If re-grounding repeats within $1.5\,\text{cm}$ of a previously failed grasp target in the same cycle, bounded XY/Z exploration breaks repeated edge misses. In addition, legitimate robot proprioception (`gripper_width`) informs `verify_state()` of nearly closed fingers and aborts mid-carry transport early if an object slips out mid-air.

**Anti-Infinite-Loop Guarantees**: Hard caps enforce `max_grasp_retries=3`, `max_place_retries=1`, and `max_total_steps=12`, ensuring deterministic termination with explicit failure attribution.

---

## 3. Simulation Environment and Evaluation Protocol

### 3.1 Cluttered Tabletop Scene and Collision-Free Shuffling

Primary evaluations run on LIBERO `libero_object` Task 5 (*"pick up the tomato sauce and place it in the basket"*), featuring **6 movable free-joint objects** (`tomato_sauce_1` plus 5 distractors: milk, butter, orange juice, chocolate pudding, BBQ sauce) and 1 basket (`basket_1`), observed via third-person RGB-D (`agentview`) and wrist RGB (`robot0_eye_in_hand`) cameras at $384\times 384$. On reset, `LiberoTabletopEnv._validate_scene_object_count()` enforces $\ge 3$ free-joint movable objects, a verified BDDL target match, and $\ge 1$ distractor.

Because default LIBERO `init_states` constrain each object to a small $5\times 5\,\text{cm}$ region, `env/libero_env.py` implements deterministic collision-free tabletop shuffling (`--shuffle-objects`, enabled by default). Using `default_rng(seed + 10007)`, all movable objects are permuted across valid tabletop slots with $\pm 1.5\,\text{cm}$ XY jitter subject to pairwise spacing $\ge 9.5\,\text{cm}$ and basket clearance $\ge 14\,\text{cm}$, preserving resting heights $z$, composing random world-Z yaw into free-joint quaternions `qpos[3:7]`, zeroing velocities `qvel`, and settling for 10 no-op steps.

### 3.2 Scoring, Dual-Granularity Steps, and Perturbations

- **Strict Target-Only Stage Scoring**: `0` (target not lifted), `50` (BDDL-parsed target `tomato_sauce_1_main` lifted $> 4.5\,\text{cm}$; distractor lifts and unresolved targets receive `0`), and `100` (official `check_success()` passed).
- **Dual-Granularity Step Telemetry**: Reports both high-level primitive steps (`steps`) and low-level MuJoCo `step_osc()` control steps (`sim_steps`) as `Avg Steps (HL / Sim)`.
- **Controllable Perturbations**: Tabletop shuffling (`--shuffle-objects`), first-grasp XY offset (`--first-grasp-offset`, which defaults to `0.0 0.0` in direct `eval/run_15_episodes.py` CLI and is set to `dx=0.055 m, dy=0.0 m` by `eval/run_ablation.py` and the `scripts/` wrappers to reliably induce missed-grasp recovery), seeded Gaussian IK execution noise (`--grasp-noise-std`), sliding friction scaling (`--friction-scale`), and movable-object mass/inertia scaling (`--mass-scale`).

### 3.3 Ablation and Stress-Test Matrix

All groups run **15 episodes** (`seed = 0..14`) with shuffling enabled, first-grasp offset `dx = 0.055 m`, full `.jsonl` telemetry, and saved per-mode inspection keyframes (172 dual-view `1024×540` PNGs across `G1/G2/G4/G5` and 53 global-only `512×540` PNGs in `G3`, totaling 225 PNGs):
- **`G1_closed_loop_dual_cam`**: Primary dual-camera closed-loop baseline (`friction=1.0, mass=1.0`);
- **`G2_open_loop_no_recovery`**: Open-loop baseline without visual inspection or recovery;
- **`G3_closed_loop_global_only`**: Single-camera (third-person only) ablation;
- **`G4_closed_loop_physics_stress`**: Physical stress test (`friction=0.35, mass=2.0`);
- **`G5_closed_loop_wrist_servo`** *(optional)*: Dual-camera closed-loop augmented with calibrated wrist visual servoing.

---

## 4. Experimental Results and Ablation Analysis

All quantitative results below were collected from commit `bd42397` (pinned LIBERO `8f1084e`) on the Lab NVIDIA A40 GPU server (`render_backend=egl`, `384×384` camera resolution, `deepseek-flash` multimodal backend) across **5 groups × 15 episodes = 75 valid episodes** (`0` runtime errors, `15/15` unique shuffled target layouts per group, all 75 dual-view MP4 rollouts recorded). Raw comparison outputs are stored in [`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md) and each group's `summary.json`.

### 4.1 15-Episode Benchmark and Ablation Summary

| Group | Mode | Camera | Friction / Mass | Shuffle | Episodes | Success Rate | Avg Stage Score | Avg Steps (HL / Sim) | Recovery Rate | Avg Time (s) | Avg Tokens / Ep |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00 / 1.00` | Yes | 15 | **100.0%** (15/15) | **100.00** | `4.33 / 464` | **83.3%** (`15/18`) | `53.1` | `7986` |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00 / 1.00` | Yes | 15 | **0.0%** (0/15) | **3.33** | `2.00 / 353` | `N/A` (`0/0`) | `19.5` | `1378` |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00 / 1.00` | Yes | 15 | **86.7%** (13/15) | **90.00** | `5.13 / 558` | `58.3%` (`14/24`) | `44.5` | `6984` |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35 / 2.00` | Yes | 15 | **93.3%** (14/15) | **93.33** | `4.47 / 482` | `68.4%` (`13/19`) | `50.2` | `6459` |
| `G5_closed_loop_wrist_servo` *(opt.)* | `closed_loop+servo` | `both` | `1.00 / 1.00` | Yes | 15 | **93.3%** (14/15) | **93.33** | `4.33 / 487` | `72.2%` (`13/18`) | `47.9` | `7875` |

### 4.2 Key Findings

1. **Closed-Loop vs. Open-Loop Recovery (`G1` vs. `G2`)**: Under per-episode tabletop shuffling and the `+5.5 cm` first-grasp XY perturbation, the high-level open-loop baseline `G2` (1 initial VLM grounding call, then fixed grasp-and-place with no post-action verification or recovery) drops to **0.0% (0/15)** success and **3.33** average stage score (only Ep 01 grazed the target for a partial score of `50` before failing placement, while Ep 02–15 all scored `0` via `MISSED_GRASP_OPEN_LOOP`). By contrast, dual-camera closed-loop `G1` reaches **100.0% (15/15, +100.0 pp)** and **100.00 (+96.67 pts)**, logging **18** recovery triggers with **83.3% (15/18)** raw recovery success in commit `bd42397`—comprising 16 missed-grasp recoveries (`MISSED_GRASP`), 1 genuine unperturbed wrong-object recovery (`WRONG_OBJECT`, Ep 08), and 1 post-termination `STILL_HOLDING` no-op on Ep 01 (see audit note in Section 5.1; excluding that simulator no-op yields **82.4% (14/17)** physical recovery rate across 11 one-recovery and 3 two-recovery episodes).
2. **Dual-View vs. Global-Only Inspection (`G1` vs. `G3`)**: Removing the eye-in-hand wrist camera reduces task success by **-13.3 pp** (`100.0% -> 86.7%`, 13/15), average stage score by **-10.00 pts** (`100.00 -> 90.00`), and recovery success rate by **-25.0 pp** (`83.3% -> 58.3%`, `14/24` vs. `15/18`), while inflating steps to `5.13 / 558` (vs. `4.33 / 464`) and VLM calls to `6.13/ep` (vs. `5.40/ep`). Detailed traces confirm two classic single-view failure mechanisms: a **false-negative `MISSED_GRASP`** on a validly lifted target occluded against the tabletop (`G3` Ep 01), and a **hallucinated `WRONG_OBJECT`** on an empty `0.001 m` gripper projected over red clutter (`G3` Ep 13).
3. **Robustness Under Low Friction and High Mass (`G1` vs. `G4`)**: Scaling sliding friction down to `0.35x` while doubling object mass and inertia (`2.00x`), dual-camera closed-loop `G4` still achieves **93.3% (14/15)** success and **93.33** stage score with only minor overhead (`4.47 / 482` steps vs. `4.33 / 464`; `19` vs. `18` recovery triggers). Only Ep 03 (`seed=2`) exhausted retries under combined slippage and adjacent brown-bottle clutter, demonstrating strong resilience to unmodeled physical shifts.
4. **Eye-in-Hand Wrist Servo Tradeoffs (`G1` vs. `G5`)**: Enabling `--wrist-servo` yields **93.3% (14/15)** success (`1.20` avg servo calls/ep, `6.53` total VLM calls/ep). On cluttered `seed=2`, wrist servo accelerated convergence—after Attempt 1 failed target lift (`gripper_width=0.001 m`, flagged `WRONG_OBJECT` by the VLM), `G5` Ep 03 reset, re-grounded, and applied `dx = -0.0208 m` alignment to place the target in **4 HL steps** (versus 6 HL steps in `G1` Ep 03 and failure in `G4` Ep 03). However, on `seed=12` (`G5` Ep 13), while requesting minimum hover clearance `clearance_z = 0.24 m` (`move_above_avoiding_obstacles()` enforces `max(0.24, current_eef_z)`, leaving the arm at `≥ 0.30 m` after recovery lift), `wrist_visual_servo` repeatedly shifted `-X` (`-0.040 / -0.011 / -0.019 m`) away from an accurate global RGB-D estimate; a plausible hypothesis is uncalibrated camera-to-fingertip parallax at hover height (pending explicit hover-pose telemetry), highlighting the need for height-controlled optical-axis calibration.
5. **Latency and Token Cost Breakdown**: In `G1`, mean episode time (**53.1 s**) splits evenly between VLM API round-trips (**26.4 s, 49.7%**, mean `4.89 s/call`) and MuJoCo EGL simulation + MP4 encoding (**26.7 s, 50.3%**). Thanks to the `512px` grid cap and JPEG encoding, image uploads average only **339–483 KB/ep** across closed-loop groups (`409.8 KB/ep` in `G1`, `71.2 KB/ep` in `G2`). Prompt-cache hit rates (`cached_tokens / prompt_tokens`) reach **22.9%** in `G1` (`9,084 / 39,646`) and **52.2%** in `G2` (`3,840 / 7,350`). Completion tokens exceed prompt tokens (`80,141` vs. `39,646` in `G1`) largely due to internal reasoning tokens emitted by `deepseek-flash`, totaling `460,228` tokens across all 75 episodes.

---

## 5. Case Studies: Recovery and Failure Analysis

All timelines and keyframe links below were extracted verbatim from raw `.jsonl` logs and `keyframes/` via `eval/extract_failure_cases.py`. Representative recovery clips are compiled into the 2.5-minute annotated demo video [`videos/demo.mp4`](../videos/demo.mp4) (`150.05 s`, `1280×720 H.264`, cropped single-layer subtitles synchronized frame-by-frame to physical action phases).

### 5.1 Representative Autonomous Recovery Cases

#### Case A: Same-Seed Open-Loop Failure vs. Closed-Loop Missed-Grasp Recovery (`G1` Ep 02 vs. `G2` Ep 02, `seed=1`)
- **Episode Reference**: `G1_closed_loop_dual_cam` / Episode `02` / `seed=1` (`stage_score=100`, `4` HL / `378` Sim steps, `1/1` recovery; demo video `CH 02: 00:24.5–00:45.2`, directly contrasted with same-seed open-loop failure `G2` Ep 02 in `CH 01: 00:07.5–00:21.5`).
- **Event Timeline** ([`ep_02_seed1.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_02_seed1.jsonl)):
  1. **Initial Grounding (Step 0)**: On the shuffled layout, standalone global RGB-D grounding estimates target `[-0.1596, 0.0290, 0.0294]` and basket `[0.0320, 0.2723, 0.0825]`.
  2. **Perturbed Miss & Diagnosis (Step 1)**: The `+5.5 cm` offset induces an empty grasp (`sim_lifted=False`, `gripper_width=0.001 m`). Dual-view `verify_state()` fuses wrist imagery and the `0.001 m` proprioceptive cue to emit **`MISSED_GRASP`** (whereas open-loop `G2` Ep 02 skips verification, continues blind transport and release across 2 HL steps, and finishes with score `0`).
  3. **Reset & Failure-Memory Re-Grounding (Step 2)**: `OPEN_LIFT_REALIGN_RETRY` retracts cleanly and re-queries standalone global grounding with prior failure feedback, refining target coordinates to grid `[54.0, 48.0]` (`[-0.1552, 0.0392, 0.0202]`).
  4. **Verified Re-Grasp & Placement (Steps 3–4)**: Attempt 2 lifts the tomato sauce can cleanly (`gripper_width=0.0627 m`, `sim_lifted=True`, verdict **`GRASPED`**), clears obstacles, and completes **`PLACED_SUCCESS`** (`100/100`).
- **Keyframes**:
  - Attempt 1 (`MISSED_GRASP`): [`ep02_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a1.png)
  - Attempt 2 (`GRASPED`): [`ep02_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_grasp_a2.png)
  - Placement (`PLACED_SUCCESS`): [`ep02_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep02_c1_after_place.png)

#### Case B: Multi-Modal Recovery Coverage (Unperturbed Milk-Carton `WRONG_OBJECT`, Wrist Servo, and Low-Friction Heavy-Mass Slip)
- **Genuine Unperturbed Wrong-Object Recovery (`G1` Ep 08, `seed=7`, Demo `CH 03: 00:48.2–01:20.8`)**: After Attempt 1 missed due to `+5.5 cm` offset (`MISSED_GRASP`), unperturbed Attempt 2 physically lifted the adjacent red/white milk carton (`gripper_width=0.0648 m`, `sim_lifted=False`). Dual-view `verify_grasp` accurately flagged **`WRONG_OBJECT`**, releasing the carton, re-grounding `[24.5, 60.0]` (`[0.1056, -0.2079, 0.0629]`), and lifting the tomato sauce can cleanly on Attempt 3 (`0.0630 m`) for `PLACED_SUCCESS` ([`ep_08_seed7.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_08_seed7.jsonl), [`ep08_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a2.png) $\to$ [`ep08_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_grasp_a3.png) $\to$ [`ep08_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/keyframes/ep08_c1_after_place.png)).
- **Eye-in-Hand Wrist Servo & Low-Friction Heavy-Mass Slip Recovery (`G5` Ep 03, `seed=2`, Demo `CH 04: 01:23.8–01:51.8`; and `G4` Ep 09, `seed=8`, Demo `CH 05: 01:54.8–02:23.6`)**: In `G5` Ep 03, perturbed Attempt 1 failed target lift (`gripper_width=0.001 m`, VLM flagged `WRONG_OBJECT` against an adjacent brown bottle); after resetting and re-grounding `[55.0, 70.0]`, `wrist_visual_servo` refined X by `-20.8 mm` to achieve a clean Attempt 2 grasp (`0.0629 m`) and placement ([`ep03_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a1.png) $\to$ [`ep03_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_grasp_a2.png) $\to$ [`ep03_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep03_c1_after_place.png)). Under `0.35x` friction and `2.0x` mass (`G4` Ep 09), unperturbed Attempt 2 failed lift (`MISSED_GRASP`, `gripper_width=0.001 m`, with video/keyframe visual evidence of rim contact and slippage); failure-memory re-grounding shifted to `[55.0, 47.0]` (`[-0.1744, 0.0500, 0.0207]`, planar displacement `~2.46 cm`, `ΔX = -2.28 cm`), lifting the heavy can securely on Attempt 3 (`gripper_width=0.0509 m`) and placing it cleanly into the basket ([`ep_09_seed8.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_09_seed8.jsonl), [`ep09_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a2.png) $\to$ [`ep09_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_grasp_a3.png) $\to$ [`ep09_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep09_c1_after_place.png); in addition, `G4` Ep 10 recovered sequentially from both `MISSED_GRASP` and milk-carton `WRONG_OBJECT`).
- **Audit Note (`G1` Ep 01)**: In `G1` Ep 01 ([`ep_01_seed0.jsonl`](../logs/ablation_libero_libero_object_t5_G1_closed_loop_dual_cam/ep_01_seed0.jsonl)), LIBERO already set `env._done=True` upon the first release inside the basket, while `verify_place` initially returned a false-negative `STILL_HOLDING`; consequently the retry branch was a simulator no-op with no additional physical frames (excluding that no-op from the verbatim `bd42397` total of `15/18 = 83.3%` gives a physical recovery rate of `14/17 = 82.4%`). We therefore showcase physically verified `G1` Ep 08 in CH 03 and hardened `ClosedLoopAgent` with a `retry_noop_env_done` guard to avoid crediting post-termination no-op retries in future runs.

### 5.2 Typical Failure Case 1: Single-View False Negative, Mid-Carry Slip & Re-Grasp Exhaustion

- **Episode Reference**: `G3_closed_loop_global_only` / Episode `01` / `seed=0` / Stage Score **`50`** / `12` HL (`1325` Sim) steps / Failure Reason: `MISSED_GRASP` (`max_total_steps=12` cap reached).
- **Log Trace & Keyframes** ([`ep_01_seed0.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_01_seed0.jsonl)):
  1. **Cycle 1 Attempt 1** ([`ep01_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a1.png)): Despite `+5.5 cm` offset, the can was validly lifted (`sim_lifted=True`, `gripper_width=0.042 m`). Lacking a wrist close-up, third-person perspective overlap with the floor caused a **false-negative `MISSED_GRASP`** verdict, forcing an unnecessary release.
  2. **Cycle 1 Attempt 2 & Mid-Carry Slip** ([`ep01_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_grasp_a2.png) $\to$ [`ep01_c1_after_place.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c1_after_place.png)): The re-grasp pinched the can edge (`gripper_width=0.0277 m`, `GRASPED`), which slipped mid-transport (`slipped_during_carry=True` caught by the proprioceptive slip guard), yielding `DROPPED_OUTSIDE` and triggering Cycle 2 `REGRASP_AND_REPLACE`.
  3. **Cycle 2 Misses** ([`ep01_c2_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c2_grasp_a1.png)–[`ep01_c2_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep01_c2_grasp_a4.png)): After falling into central clutter, grounding oscillated between `[51.0, 64.0]` and `[47.0, 61.5]` (once hitting the `z=0.015 m` floor clamp) and failed 4 consecutive retries (`0.001 m`), terminating cleanly at Step 12.
- **Root Cause**: Absence of the eye-in-hand camera induced an initial false-negative release; subsequent edge pinching slipped mid-carry into a cluttered foreground zone with noisy surface depth.
- **Proposed Improvement**: Always pair third-person and wrist cameras (`G1` succeeded cleanly on the same `seed=0`); add a brief lift-and-delta check whenever `gripper_width > 0.025 m` contradicts single-view visual doubt; and fit foreground-only object depth clusters to prevent background table pixels from pulling $z$ down.

### 5.3 Typical Failure Case 2: Low-Friction Heavy-Mass Slip Combined with Adjacent Distractor Clutter

- **Episode Reference**: `G4_closed_loop_physics_stress` / Episode `03` / `seed=2` / Stage Score **`0`** / `7` HL (`801` Sim) steps / Failure Reason: `MISSED_GRASP` (`max_grasp_retries=3` exhausted under `0.35x` friction & `2.0x` mass).
- **Log Trace & Keyframes** ([`ep_03_seed2.jsonl`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/ep_03_seed2.jsonl)):
  1. **Attempts 1–2** ([`ep03_c1_grasp_a1.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a1.png), [`ep03_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a2.png)): Attempt 1 missed due to `+5.5 cm` offset; Attempt 2 targeted `[0.1503, 0.0385, 0.0371]` but slipped off the heavy low-friction cylinder (`0.001 m`).
  2. **Attempt 3 Wrong-Object Grasp** ([`ep03_c1_grasp_a3.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a3.png)): Anti-stuck exploration applied `[+0.012, 0.0, -0.008]` (`[0.1579, 0.0349, 0.0284]`), accidentally lifting the neighboring brown bottle; dual-view VLM correctly flagged **`WRONG_OBJECT`** and triggered `REGRASP_AND_REPLACE`.
  3. **Attempt 4 Reverse Overshoot** ([`ep03_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G4_closed_loop_physics_stress/keyframes/ep03_c1_grasp_a4.png)): Reverse exploration `[-0.012, 0.0, -0.008]` shifted $x$ to `0.1327 m`, overshooting the can center (`0.001 m`) and exhausting the retry cap.
- **Root Cause**: Reduced friction (`0.35x`) and doubled mass (`2.0x`) shrink the feasible grasp-centering margin; fixed-magnitude blind exploration (`±1.2 cm`) near an adjacent bottle either clips the distractor or overshoots in the opposite direction.
- **Proposed Improvement**: Adapt descent speed and finger-closing dwell time for heavy slippery loads, and constrain anti-stuck exploration inside the target object's local RGB-D elevation peak so offsets stay on-target rather than drifting onto neighboring distractors.

### 5.4 Summary of Remaining Two Closed-Loop Failures (`G3` Ep 13 & `G5` Ep 13)

Accounting for all 4 failures across the 60 closed-loop episodes (`G1`/`G3`/`G4`/`G5`), both remaining failures occurred on `seed=12`:
- **`G3` Ep 13 (`global_only`, score `0`, [`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/ep_13_seed12.jsonl))**: Without wrist imagery, the VLM hallucinated **`WRONG_OBJECT`** on Attempts 2 and 4 despite `gripper_width=0.001 m` due to visual overlap with a background red carton ([`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep13_c1_grasp_a2.png), [`ep13_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G3_closed_loop_global_only/keyframes/ep13_c1_grasp_a4.png)); adding the wrist view resolved `seed=12` in both `G1` and `G4`.
- **`G5` Ep 13 (`wrist_servo`, score `0`, [`ep_13_seed12.jsonl`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/ep_13_seed12.jsonl))**: Global RGB-D accurately located the can at `x ≈ 0.152 m` across Attempts 2–4 (matching `G1` Ep 13's successful Attempt 2 re-grasp after the perturbed Attempt 1 miss), yet `wrist_visual_servo`—which requests minimum hover clearance `clearance_z=0.24 m` via `max(0.24, current_eef_z)` and can remain at `≥ 0.30 m` after recovery reset—repeatedly shifted `-X` by `-0.040 / -0.011 / -0.019 m`, overriding both global grounding and anti-stuck exploration ([`ep13_c1_grasp_a2.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a2.png)–[`ep13_c1_grasp_a4.png`](../logs/ablation_libero_libero_object_t5_G5_closed_loop_wrist_servo/keyframes/ep13_c1_grasp_a4.png)). A plausible hypothesis is uncalibrated camera-to-fingertip parallax at the elevated hover pose (exact hover heights were not logged in `bd42397`); recording hover poses and calibrating the gripper-center pixel $(u_0, v_0)$ at a controlled hover height directly addresses this systematic bias.

---

## 6. Conclusion and Future Work

We presented a zero-privilege, pure RGB-D closed-loop tabletop manipulation framework in LIBERO (MuJoCo) combining multimodal VLM planning and dual-camera state verification with `OSC_POSE` obstacle-clearing primitives and a bounded dual-stage recovery state machine. Alongside the controller, we established a reproducible evaluation harness featuring collision-free tabletop object shuffling, strict target-only stage scoring, dual-granularity step tracking, controllable perturbations, and strict 2–3 minute annotated demonstration video compilation.

Future directions include: (1) integrating continuous gripper-width and contact-force slip monitoring during mid-air transport; (2) extending 3D visual estimation to predict top-down grasp yaw for elongated objects in dense clutter; and (3) validating cross-embodiment transfer onto RoboTwin 2.0 bimanual tasks and physical tabletop manipulators.

---

## References

1. Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.
2. Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*.
3. Zhu, Y., Wong, J., Mandlekar, A., Martín-Martín, R., Joshi, A., Nasiriany, S., & Zhu, Y. (2020). robosuite: A Modular Simulation Framework and Benchmark for Robot Learning. *arXiv preprint arXiv:2009.12293*.
