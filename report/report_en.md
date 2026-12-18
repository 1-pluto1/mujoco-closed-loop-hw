# Closed-Loop Vision-Language Tabletop Manipulation in MuJoCo Using Pure RGB-D Perception

> **Document Note**: Formal English technical report (Chinese counterpart available at [`report_zh.md`](report_zh.md)). Sections 1–3 and 6 reflect the verified repository implementation; quantitative result cells and case-study entries in Sections 4–5 are reserved for post-A40 artifacts generated from commit `5bd9171`.

---

## Abstract

Tabletop object manipulation in cluttered environments frequently fails under open-loop execution due to visual localization drift, distractor interference, grasp slippage, and placement inaccuracies. Built on **LIBERO (MuJoCo / robosuite)** and inspired by the Robot-Use Agent (RUA) paradigm, this work presents a lightweight, pure-Python closed-loop manipulation framework operating under **zero privileged simulator information**. The policy consumes only third-person RGB-D imagery, eye-in-hand wrist RGB imagery, pinhole camera calibration parameters, and robot end-effector proprioception. A multimodal Vision-Language Model (VLM) performs multi-step task decomposition, coordinate-grid visual grounding, and dual-view post-action state verification, while low-level Operational Space Control (`OSC_POSE`) primitives execute obstacle-clearing pick-and-place motions. Upon detecting missed grasps, wrong-object grasps, misalignment, out-of-container drops, or unreleased grasps, an explicit state machine triggers targeted recovery actions and optional eye-in-hand visual servoing within bounded retry and step budgets. To ensure rigorous evaluation, we implement collision-free tabletop object shuffling, strict BDDL target-only stage scoring (`0 / 50 / 100`), dual-granularity step accounting (high-level and simulator control steps), and multi-axis controllable perturbations across a 15-episode ablation suite.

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
- **Controllable Perturbations**: Tabletop shuffling (`--shuffle-objects`), first-grasp XY offset (`--first-grasp-offset`, default `dx=0.055 m` to reliably induce missed-grasp recovery), seeded Gaussian IK execution noise (`--grasp-noise-std`), sliding friction scaling (`--friction-scale`), and movable-object mass/inertia scaling (`--mass-scale`).

### 3.3 Ablation and Stress-Test Matrix

All groups run **15 episodes** (`seed = 0..14`) with shuffling enabled, first-grasp offset `dx = 0.055 m`, full `.jsonl` telemetry, and saved dual-view keyframes:
- **`G1_closed_loop_dual_cam`**: Primary dual-camera closed-loop baseline (`friction=1.0, mass=1.0`);
- **`G2_open_loop_no_recovery`**: Open-loop baseline without visual inspection or recovery;
- **`G3_closed_loop_global_only`**: Single-camera (third-person only) ablation;
- **`G4_closed_loop_physics_stress`**: Physical stress test (`friction=0.35, mass=2.0`);
- **`G5_closed_loop_wrist_servo`** *(optional)*: Dual-camera closed-loop augmented with calibrated wrist visual servoing.

---

## 4. Experimental Results and Ablation Analysis

> **[Pending Post-A40 Data]** Quantitative entries below will be populated directly from `logs/ablation_libero_libero_object_t5_comparison.md` and each group's `summary.json` after executing the post-upgrade (`5bd9171`) 15-episode A40 evaluation suite.

### 4.1 15-Episode Benchmark and Ablation Summary

| Group | Mode | Camera | Friction / Mass | Shuffle | Episodes | Success Rate | Avg Stage Score | Avg Steps (HL / Sim) | Recovery Rate | Avg Time (s) | Avg Tokens / Ep |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_closed_loop_dual_cam` | `closed_loop` | `both` | `1.00 / 1.00` | Yes | 15 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `G2_open_loop_no_recovery` | `open_loop` | `both` | `1.00 / 1.00` | Yes | 15 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `G3_closed_loop_global_only` | `closed_loop` | `global_only` | `1.00 / 1.00` | Yes | 15 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `G4_closed_loop_physics_stress` | `closed_loop` | `both` | `0.35 / 2.00` | Yes | 15 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `G5_closed_loop_wrist_servo` *(opt.)* | `closed_loop+servo` | `both` | `1.00 / 1.00` | Yes | 15 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### 4.2 Key Findings

1. **Closed-Loop vs. Open-Loop Recovery (`G1` vs. `G2`)**: `[TBD: analyze success-rate recovery margin, stage-score gain, and recovery success rate]`.
2. **Dual-View vs. Global-Only Inspection (`G1` vs. `G3`)**: `[TBD: analyze the role of wrist close-ups in preventing false-positive GRASPED verdicts]`.
3. **Robustness Under Low Friction and High Mass (`G1` vs. `G4`)**: `[TBD: analyze slippage frequency, extra retry cycles, and overall task resilience]`.
4. **Latency and Token Cost Breakdown**: `[TBD: summarize VLM latency vs. simulation time and prompt-cache utilization]`.

---

## 5. Case Studies: Recovery and Failure Analysis

> **[Pending Post-A40 Artifacts]** Populate using timelines extracted by `eval/extract_failure_cases.py` (`case_analysis.md`) and dual-view screenshots from `logs/<exp_id>/keyframes/`.

### 5.1 Representative Autonomous Recovery Case

- **Episode Reference**: `[TBD: Experiment Group / Episode / Seed / Demo Video Timestamp]`
- **Event Timeline**: `[TBD: First-grasp offset -> VLM detects MISSED_GRASP / WRONG_OBJECT -> Reset & standalone re-ground -> Successful re-grasp -> PLACED_SUCCESS]`
- **Keyframes**: `[TBD: Embed dual-view PNG sequence from logs/<exp_id>/keyframes/]`

### 5.2 Typical Failure Case 1

- **Episode Reference**: `[TBD: Experiment Group / Episode / Seed / Stage Score / Failure Reason]`
- **Log Trace & Keyframes**: `[TBD: Summarize ep_XX_seedY.jsonl events and embed keyframes]`
- **Root Cause**: `[TBD: e.g., rim occlusion near basket, distractor collision, or single-view misjudgment]`
- **Proposed Improvement**: `[TBD: e.g., local depth-based collision avoidance, multi-angle re-approach, or wrist-servo alignment]`

### 5.3 Typical Failure Case 2

- **Episode Reference**: `[TBD: Experiment Group / Episode / Seed / Stage Score / Failure Reason]`
- **Log Trace & Keyframes**: `[TBD: Summarize ep_XX_seedY.jsonl events and embed keyframes]`
- **Root Cause**: `[TBD: e.g., high-mass/low-friction grasp slip, VLM grounding drift, or retry-budget exhaustion]`
- **Proposed Improvement**: `[TBD: e.g., proprioceptive gripper-width slip monitor and adaptive grasp force/retry scheduling]`

---

## 6. Conclusion and Future Work

We presented a zero-privilege, pure RGB-D closed-loop tabletop manipulation framework in LIBERO (MuJoCo) combining multimodal VLM planning and dual-camera state verification with `OSC_POSE` obstacle-clearing primitives and a bounded dual-stage recovery state machine. Alongside the controller, we established a reproducible evaluation harness featuring collision-free tabletop object shuffling, strict target-only stage scoring, dual-granularity step tracking, controllable perturbations, and strict 2–3 minute annotated demonstration video compilation.

Future directions include: (1) integrating continuous gripper-width and contact-force slip monitoring during mid-air transport; (2) extending 3D visual estimation to predict top-down grasp yaw for elongated objects in dense clutter; and (3) validating cross-embodiment transfer onto RoboTwin 2.0 bimanual tasks and physical tabletop manipulators.

---

## References

1. Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.
2. Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*.
3. Zhu, Y., Wong, J., Mandlekar, A., Martín-Martín, R., Joshi, A., Nasiriany, S., & Zhu, Y. (2020). robosuite: A Modular Simulation Framework and Benchmark for Robot Learning. *arXiv preprint arXiv:2009.12293*.
