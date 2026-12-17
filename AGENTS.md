# MuJoCo 桌面操作闭环控制 — Agent & Contributor Guide

This repository is the lightweight pure-Python course project **"MuJoCo 桌面操作闭环控制"** targeting **LIBERO (MuJoCo)** (and optional RoboTwin 2.0 adapter).

## Layout

- `env/`: tabletop environment adapters (`base.py`, `libero_env.py`, `robotwin_env.py`) with dual cameras (`agentview` + `robot0_eye_in_hand`), randomized tabletop object shuffling, BDDL target-only stage scoring, and physics perturbations (`friction_scale`, `mass_scale`).
- `control/`: zero-dependency OpenAI-compatible VLM client (`vlm_client.py`), RGB-D 2D-to-3D unprojection (`vision_estimator.py`), OSC_POSE / IK motion primitives (`motion_primitives.py`), and closed-loop verification / recovery state machine + HUD video renderer (`closed_loop_agent.py`).
- `eval/`: 15-episode evaluator (`run_15_episodes.py`), ablation runner (`run_ablation.py`), failure/recovery timeline extractor (`extract_failure_cases.py`), and 2–3 minute annotated demo video compiler (`build_demo_video.py`).
- `tests/`: lightweight CPU-only pytest suite (`test_env_logic.py`, `test_control_agent.py`, `test_eval_scripts.py`).
- `logs/`: raw `.jsonl` episode logs, `summary.json`, `summary.md`, `case_analysis.md`, and selected keyframe `.png`s (MP4 videos stay gitignored under `videos/`).

## Invariants

- The policy never receives privileged simulator ground truth (no GT object poses, segmentation, or success predicates in `Observation`).
- Stage scoring (`check_stage`) awards 50 points only when the parsed target object is lifted (never for lifting a distractor) and 100 points only when the benchmark's official `check_success()` succeeds.
- Run local CPU verification via `.venv/bin/python -m pytest -v tests/` before committing or submitting A40 jobs.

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
