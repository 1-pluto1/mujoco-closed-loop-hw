# Contributor & Agent Guide

Repository guide for **Closed-Loop Tabletop Manipulation in MuJoCo** (`mujoco-closed-loop-hw`), targeting **LIBERO (MuJoCo / robosuite)** with an optional RoboTwin 2.0 adapter.

## Repository Layout

- `env/`: Tabletop environment adapters (`base.py`, `libero_env.py`, `robotwin_env.py`) with dual cameras (`agentview` + `robot0_eye_in_hand`), collision-free tabletop object shuffling, BDDL target-only stage scoring, scene rubric validation, and physics perturbations (`friction_scale`, `mass_scale`).
- `control/`: Zero-dependency OpenAI-compatible VLM client (`vlm_client.py`), RGB-D 2D-to-3D unprojection (`vision_estimator.py`), `OSC_POSE` motion primitives (`motion_primitives.py`), and dual-stage closed-loop recovery state machine + HUD video renderer (`closed_loop_agent.py`).
- `eval/`: 15-episode benchmark runner (`run_15_episodes.py`), `G1`–`G5` ablation runner (`run_ablation.py`), VLM timeline/keyframe extractor (`extract_failure_cases.py`), and strict 2–3 minute H.264 demo compiler (`build_demo_video.py`).
- `scripts/`: One-click setup (`setup_env.sh`), offline test (`run_tests.sh`), smoke test (`run_smoke.sh`), and full reproduction (`run_all.sh`) scripts.
- `report/`: Formal bilingual technical reports (`report_zh.md`, `report_en.md`, `README.md`).
- `tests/`: Offline CPU-only pytest suite (`test_env_logic.py`, `test_control_agent.py`, `test_eval_scripts.py`).
- `logs/`: Experiment JSONL logs, summaries, case analyses, and selected keyframe PNGs.

## Engineering Invariants

- **Zero Privileged State**: Never expose simulator ground-truth object poses, segmentation masks, or oracle predicates inside `Observation` or VLM prompts.
- **Strict Target Scoring**: `check_stage()` awards 50 points exclusively when a verified BDDL target object is lifted `> 4.5 cm` (never on distractor lift or unresolved targets) and 100 points exclusively on official `check_success()`.
- **Pre-Commit Verification**: Always run `bash scripts/run_tests.sh` and `bash -n scripts/*.sh` before committing or submitting A40 jobs.

## Local lab GPU authorization (course project, 2026-12-15)

This checkout (`mujoco-closed-loop-hw`) is the course project "MuJoCo 桌面操作闭环控制".
The machine owner explicitly authorized this checkout on 2026-12-15 to use the lab
Lab-A40 server through the global `gpu-pool` CLI, as a project-specific exception to
the non-research GPU prohibition in `/home/ubuntu/code/AGENTS.md` §2.

Scope and limits:

- All A40 work goes through `gpu-pool` from this repository (`.gpu-pool.toml` + gitignored
  `env.sh`). Never use bare `ssh gpu` to grab cards or open remote tmux.
- On the GPU host write only under `$MUJOCO_HW_SERVER_WORK` on NFS (`MuJoCoClosedLoopHW`;
  repo checkout, envs, caches, outputs). Never write to `/`, `~`, `~/.cache` or `~/.local`
  there; the system disk `/` is nearly full. `ORA_HOSTS_DIR` points at a host profile whose
  `runtime_storage.tmp_root` is on NFS instead of `~/.cache/ora`.
- The local GCP machine stays code editing, light tests and scheduling only; no heavy
  DL stack or simulator runs locally.
- This exception covers only this course project; other non-research directories remain
  prohibited.
