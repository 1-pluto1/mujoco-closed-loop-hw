#!/usr/bin/env python3
"""Run 15 randomized episodes on LIBERO (MuJoCo) or RoboTwin 2.0 and export logs & metrics.

Examples:
  # Single-episode live smoke test with controllable first-grasp offset (triggers missed-grasp recovery!)
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python3 eval/run_15_episodes.py \
    --task-id 5 --episodes 1 --shuffle-objects --first-grasp-offset 0.055 0.0 --record-video --save-keyframes

  # Full 15-episode closed-loop evaluation on LIBERO:
  MUJOCO_GL=egl python3 eval/run_15_episodes.py \
    --task-id 5 --episodes 15 --mode closed_loop --shuffle-objects --first-grasp-offset 0.055 0.0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from control.closed_loop_agent import AgentConfig, ClosedLoopAgent
from control.vlm_client import VLMClient, VLMConfig
from env import EnvConfig, make_env


def summarize(records: list) -> dict:
    n = len(records)
    if n == 0:
        return {
            "num_episodes": 0,
            "success_rate": 0.0,
            "avg_stage_score": 0.0,
            "avg_steps": 0.0,
            "avg_sim_steps": 0.0,
            "avg_vlm_calls": 0.0,
            "avg_duration_sec": 0.0,
            "avg_vlm_time_sec": 0.0,
            "avg_sim_time_sec": 0.0,
            "avg_tokens_per_episode": 0.0,
            "avg_wrist_servo_adjustments": 0.0,
            "recovery_triggers": 0,
            "recovery_successes": 0,
            "recovery_success_rate": 0.0,
        }
    succ = sum(1 for r in records if r["success"])
    avg_score = sum(r["stage_score"] for r in records) / n
    avg_steps = sum(r["steps"] for r in records) / n
    avg_sim_steps = sum(r.get("sim_steps", 0) for r in records) / n
    avg_vlm = sum(r["vlm_calls"] for r in records) / n
    avg_dur = sum(r.get("duration_sec", 0.0) for r in records) / n
    avg_vlm_t = sum(r.get("vlm_time_sec", 0.0) for r in records) / n
    avg_sim_t = sum(r.get("sim_time_sec", 0.0) for r in records) / n
    avg_servo = sum(r.get("wrist_servo_adjustments", 0) for r in records) / n
    tot_prompt = sum(r.get("prompt_tokens", 0) for r in records)
    tot_comp = sum(r.get("completion_tokens", 0) for r in records)
    tot_cached = sum(r.get("cached_tokens", 0) for r in records)
    tot_tokens = sum(r.get("total_tokens", 0) for r in records)
    tot_img_kb = sum(r.get("image_upload_kb", 0.0) for r in records)
    trig = sum(r["recovery_triggers"] for r in records)
    rec_ok = sum(r["recovery_successes"] for r in records)
    return {
        "num_episodes": n,
        "success_rate": round(succ / n, 4),
        "avg_stage_score": round(avg_score, 2),
        "avg_steps": round(avg_steps, 2),
        "avg_sim_steps": round(avg_sim_steps, 1),
        "avg_vlm_calls": round(avg_vlm, 2),
        "avg_duration_sec": round(avg_dur, 2),
        "avg_vlm_time_sec": round(avg_vlm_t, 2),
        "avg_sim_time_sec": round(avg_sim_t, 2),
        "avg_tokens_per_episode": round(tot_tokens / n, 1),
        "avg_wrist_servo_adjustments": round(avg_servo, 2),
        "total_prompt_tokens": tot_prompt,
        "total_completion_tokens": tot_comp,
        "total_cached_tokens": tot_cached,
        "total_tokens": tot_tokens,
        "total_image_upload_kb": round(tot_img_kb, 1),
        "recovery_triggers": trig,
        "recovery_successes": rec_ok,
        "recovery_success_rate": round(rec_ok / trig, 4) if trig > 0 else 0.0,
    }


def _git_short_rev(path: Path) -> str:
    """Return short HEAD SHA only if `path` itself is the git repository top-level."""
    try:
        resolved = path.resolve()
        top = subprocess.check_output(
            ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if Path(top).resolve() != resolved:
            return ""
        out = subprocess.check_output(
            ["git", "-C", str(resolved), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


def build_run_metadata(args: argparse.Namespace, libero_root: Path | None = None) -> dict:
    libero_rev = ""
    candidate_root = libero_root
    if candidate_root is None and os.environ.get("LIBERO_ROOT"):
        candidate_root = Path(os.environ["LIBERO_ROOT"]).expanduser()
    if candidate_root is not None and candidate_root.is_dir():
        libero_rev = _git_short_rev(candidate_root)
    return {
        "backend": args.backend,
        "suite": args.suite,
        "task_id": args.task_id,
        "robotwin_task": args.robotwin_task,
        "mode": args.mode,
        "camera_mode": args.camera_mode,
        "wrist_servo": bool(args.wrist_servo),
        "episodes": args.episodes,
        "start_seed": args.start_seed,
        "friction_scale": args.friction_scale,
        "mass_scale": args.mass_scale,
        "shuffle_objects": bool(args.shuffle_objects),
        "grasp_noise_std": args.grasp_noise_std,
        "first_grasp_offset": [float(args.first_grasp_offset[0]), float(args.first_grasp_offset[1])],
        "max_retries": args.max_retries,
        "max_steps": args.max_steps,
        "camera_size": args.camera_size,
        "repo_git_rev": _git_short_rev(REPO_ROOT),
        "libero_git_rev": libero_rev,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_summary_md(exp_id: str, args: argparse.Namespace, summary: dict, records: list, out_md: Path) -> None:
    task_desc = f"{args.suite}/{args.task_id}" if args.backend == "libero" else args.robotwin_task
    lines = [
        f"# Evaluation Summary: `{exp_id}`",
        "",
        f"- **Backend**: `{args.backend}` | **Suite/Task**: `{task_desc}` | **Mode**: `{args.mode}`",
        (
            f"- **Camera**: `{args.camera_mode}` (`{args.camera_size}px`) | "
            f"**Wrist Servo**: `{bool(args.wrist_servo)}` | **Shuffle Objects**: `{bool(args.shuffle_objects)}`"
        ),
        (
            f"- **Friction**: `{args.friction_scale}` | **Mass Scale**: `{args.mass_scale}` | "
            f"**First-Grasp Offset**: `{args.first_grasp_offset}` | **Grasp Noise Std**: `{args.grasp_noise_std}`"
        ),
        f"- **Generated At**: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Episodes | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {summary['num_episodes']} | {summary['success_rate']*100:.1f}% | "
            f"{summary['avg_stage_score']:.2f} | {summary['avg_steps']:.2f} / {summary.get('avg_sim_steps', 0):.0f} | "
            f"{summary['avg_vlm_calls']:.2f} | {summary.get('avg_duration_sec', 0):.1f}s "
            f"({summary.get('avg_vlm_time_sec', 0):.1f}s / {summary.get('avg_sim_time_sec', 0):.1f}s) | "
            f"{summary.get('avg_tokens_per_episode', 0):.0f} | "
            f"{summary.get('total_tokens', 0)} ({summary.get('total_cached_tokens', 0)}) | "
            f"{summary['recovery_success_rate']*100:.1f}% |"
        ),
        "",
        "## Per-Episode Results",
        "",
        "| Ep | Seed | Success | Grasped | Score | Steps (HL/Sim) | VLM Calls | Recovery (ok/trig) | Failure Reason |",
        "|---:|---:|:---:|:---:|---:|---:|---:|:---:|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['episode_idx']:02d} | {r['seed']} | {'Y' if r['success'] else 'N'} | "
            f"{'Y' if r['grasped_target'] else 'N'} | {r['stage_score']} | {r['steps']}/{r.get('sim_steps', 0)} | "
            f"{r['vlm_calls']} | {r['recovery_successes']}/{r['recovery_triggers']} | "
            f"{r['failure_reason'] or '-'} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run 15 randomized episodes with VLM closed-loop control.")
    parser.add_argument("--backend", default="libero", choices=["libero", "robotwin"])
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=5)
    parser.add_argument("--robotwin-task", default="place_object_basket")
    parser.add_argument("--mode", default="closed_loop", choices=["closed_loop", "open_loop"])
    parser.add_argument("--camera-mode", default="both", choices=["both", "global_only"])
    parser.add_argument("--wrist-servo", action="store_true", help="Enable wrist-camera fine XY visual servoing")
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--mass-scale", type=float, default=1.0)
    parser.add_argument(
        "--shuffle-objects",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shuffle tabletop objects per episode (default: True)",
    )
    parser.add_argument(
        "--grasp-noise-std",
        type=float,
        default=0.0,
        help="Controllable seeded Gaussian XY perturbation std (m) on IK grasp execution",
    )
    parser.add_argument(
        "--first-grasp-offset",
        type=float,
        nargs=2,
        default=[0.0, 0.0],
        metavar=("DX", "DY"),
        help="Controllable XY offset (m) on attempt #1 to test missed-grasp recovery (e.g. 0.055 0.0)",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--camera-size", type=int, default=384, help="RGB-D camera resolution (384 recommended on GPU)")
    parser.add_argument("--record-video", action="store_true", help="Save side-by-side dual-camera MP4 under videos/")
    parser.add_argument("--record-first-n", type=int, default=0, help="Only record MP4 videos for the first N episodes")
    parser.add_argument("--save-keyframes", action="store_true", help="Save keyframe PNGs under logs/<exp_id>/keyframes/")
    parser.add_argument("--exp-id", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    task_label = f"{args.suite}_t{args.task_id}" if args.backend == "libero" else args.robotwin_task
    if args.exp_id:
        exp_id = args.exp_id
    else:
        exp_id = f"{args.backend}_{task_label}_{args.mode}_{args.camera_mode}_f{args.friction_scale}_m{args.mass_scale}"
        if not args.shuffle_objects:
            exp_id += "_noshuffle"
        if args.wrist_servo:
            exp_id += "_wservo"
        if args.grasp_noise_std > 0:
            exp_id += f"_n{args.grasp_noise_std}"
    log_dir = REPO_ROOT / "logs" / exp_id
    log_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir = (log_dir / "keyframes") if args.save_keyframes else None

    env_cfg = EnvConfig(
        backend=args.backend,
        suite=args.suite,
        task_id=args.task_id,
        robotwin_task=args.robotwin_task,
        camera_size=args.camera_size,
        friction_scale=args.friction_scale,
        mass_scale=args.mass_scale,
        shuffle_objects=args.shuffle_objects,
        record_video=bool(args.record_video or args.record_first_n > 0),
    )
    env = make_env(env_cfg)
    vlm = VLMClient(VLMConfig.from_env(camera_mode=args.camera_mode))
    agent = ClosedLoopAgent(
        env=env,
        vlm=vlm,
        config=AgentConfig(
            mode=args.mode,
            wrist_servo=args.wrist_servo,
            max_grasp_retries=args.max_retries,
            max_total_steps=args.max_steps,
            first_grasp_offset_xy=(args.first_grasp_offset[0], args.first_grasp_offset[1]),
            grasp_noise_std_m=args.grasp_noise_std,
        ),
    )

    records = []
    try:
        print(
            f"[eval] Running {args.episodes} episodes -> {log_dir} "
            f"(camera={args.camera_size}px, shuffle={args.shuffle_objects}, "
            f"mass={args.mass_scale}, grasp_noise={args.grasp_noise_std}, wrist_servo={args.wrist_servo})"
        )
        for idx in range(1, args.episodes + 1):
            seed = args.start_seed + idx - 1
            want_vid = args.record_video or (args.record_first_n > 0 and idx <= args.record_first_n)
            env.config.record_video = want_vid
            ep_log = log_dir / f"ep_{idx:02d}_seed{seed}.jsonl"
            ep_vid = (REPO_ROOT / "videos" / f"{exp_id}_ep{idx:02d}_seed{seed}.mp4") if want_vid else None
            res = agent.run_episode(
                episode_idx=idx,
                seed=seed,
                task_name=task_label,
                log_path=ep_log,
                video_path=ep_vid,
                save_keyframes_dir=keyframes_dir,
            )
            rec = res.to_summary_dict()
            rec["raw_log_path"] = str(ep_log.relative_to(REPO_ROOT))
            records.append(rec)
            tag = "SUCCESS" if res.success else f"FAIL({res.failure_reason})"
            print(
                f"  [Ep {idx:02d}/{args.episodes:02d} | seed={seed:02d}] {tag} | "
                f"score={res.stage_score} | steps={res.steps} | vlm={res.vlm_calls} | "
                f"rec={res.recovery_successes}/{res.recovery_triggers} | {res.duration_sec}s"
            )
            if res.video_path:
                print(f"    video -> {res.video_path}")
    finally:
        env.close()

    summary = summarize(records)
    active_libero_root = getattr(env, "libero_root", None)
    metadata = build_run_metadata(
        args,
        libero_root=Path(active_libero_root) if active_libero_root is not None else None,
    )
    (log_dir / "summary.json").write_text(
        json.dumps(
            {"experiment": exp_id, "metadata": metadata, "summary": summary, "episodes": records},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    write_summary_md(exp_id, args, summary, records, log_dir / "summary.md")
    print(
        f"[eval] Summary: Success={summary['success_rate']*100:.1f}%, "
        f"AvgScore={summary['avg_stage_score']:.2f}, AvgSteps={summary['avg_steps']:.2f}, "
        f"Recovery={summary['recovery_successes']}/{summary['recovery_triggers']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
