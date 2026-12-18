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


def is_error_record(rec: dict) -> bool:
    reason = str(rec.get("failure_reason") or "")
    return reason.startswith("EPISODE_ERROR") or reason.startswith("VLM_API_ERROR")


def summarize(records: list) -> dict:
    n_total = len(records)
    valid = [r for r in records if not is_error_record(r)]
    n = len(valid)
    n_err = n_total - n
    if n == 0:
        return {
            "num_episodes": n_total,
            "num_valid_episodes": 0,
            "num_error_episodes": n_err,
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
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cached_tokens": 0,
            "total_tokens": 0,
            "total_image_upload_kb": 0.0,
            "recovery_triggers": 0,
            "recovery_successes": 0,
            "recovery_success_rate": 0.0,
        }
    succ = sum(1 for r in valid if r["success"])
    avg_score = sum(r["stage_score"] for r in valid) / n
    avg_steps = sum(r["steps"] for r in valid) / n
    avg_sim_steps = sum(r.get("sim_steps", 0) for r in valid) / n
    avg_vlm = sum(r["vlm_calls"] for r in valid) / n
    avg_dur = sum(r.get("duration_sec", 0.0) for r in valid) / n
    avg_vlm_t = sum(r.get("vlm_time_sec", 0.0) for r in valid) / n
    avg_sim_t = sum(r.get("sim_time_sec", 0.0) for r in valid) / n
    avg_servo = sum(r.get("wrist_servo_adjustments", 0) for r in valid) / n
    tot_prompt = sum(r.get("prompt_tokens", 0) for r in valid)
    tot_comp = sum(r.get("completion_tokens", 0) for r in valid)
    tot_cached = sum(r.get("cached_tokens", 0) for r in valid)
    tot_tokens = sum(r.get("total_tokens", 0) for r in valid)
    tot_img_kb = sum(r.get("image_upload_kb", 0.0) for r in valid)
    trig = sum(r["recovery_triggers"] for r in valid)
    rec_ok = sum(r["recovery_successes"] for r in valid)
    return {
        "num_episodes": n_total,
        "num_valid_episodes": n,
        "num_error_episodes": n_err,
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
    rec_trig = summary.get("recovery_triggers")
    rec_rate_disp = "N/A" if (rec_trig is not None and int(rec_trig) == 0) else f"{summary['recovery_success_rate']*100:.1f}%"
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
        "| Episodes (Valid/Total) | Success Rate | Avg Score | Avg Steps (HL / Sim) | Avg VLM Calls | Avg Time (VLM / Sim) | Avg Tokens/Ep | Total Tokens (Cached) | Recovery Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {summary.get('num_valid_episodes', summary['num_episodes'])}/{summary['num_episodes']} | "
            f"{summary['success_rate']*100:.1f}% | "
            f"{summary['avg_stage_score']:.2f} | {summary['avg_steps']:.2f} / {summary.get('avg_sim_steps', 0):.0f} | "
            f"{summary['avg_vlm_calls']:.2f} | {summary.get('avg_duration_sec', 0):.1f}s "
            f"({summary.get('avg_vlm_time_sec', 0):.1f}s / {summary.get('avg_sim_time_sec', 0):.1f}s) | "
            f"{summary.get('avg_tokens_per_episode', 0):.0f} | "
            f"{summary.get('total_tokens', 0)} ({summary.get('total_cached_tokens', 0)}) | "
            f"{rec_rate_disp} |"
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
    parser.add_argument("--resume", action="store_true", help="Skip episodes already completed cleanly in logs/<exp_id>/summary.json")
    parser.add_argument("--fail-fast", action="store_true", help="Raise immediately on episode/API error instead of logging EPISODE_ERROR")
    parser.add_argument("--exp-id", default="")
    return parser


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


RESUME_MATCH_KEYS = (
    "backend",
    "suite",
    "task_id",
    "robotwin_task",
    "mode",
    "camera_mode",
    "wrist_servo",
    "friction_scale",
    "mass_scale",
    "shuffle_objects",
    "grasp_noise_std",
    "first_grasp_offset",
    "max_retries",
    "max_steps",
    "camera_size",
)


def _meta_val_equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_meta_val_equal(x, y) for x, y in zip(a, b))
    return a == b


def metadata_compatible(saved_meta: dict, expected_meta: dict) -> bool:
    if not isinstance(saved_meta, dict):
        return False
    for k in RESUME_MATCH_KEYS:
        if k not in saved_meta or k not in expected_meta:
            return False
        if not _meta_val_equal(saved_meta[k], expected_meta[k]):
            return False
    return True


def _strict_int(val) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def _load_resumable_records(
    summary_path: Path,
    expected_meta: dict,
    expected_keys: set[tuple[int, int]],
    repo_root: Path | None = None,
) -> dict[tuple[int, int], dict]:
    if not summary_path.is_file():
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not metadata_compatible(data.get("metadata") or {}, expected_meta):
        return {}
    base_root = repo_root or REPO_ROOT
    out: dict[tuple[int, int], dict] = {}
    for rec in data.get("episodes", []):
        if not isinstance(rec, dict) or is_error_record(rec):
            continue
        ep_i = _strict_int(rec.get("episode_idx"))
        seed = _strict_int(rec.get("seed"))
        if ep_i is None or seed is None:
            continue
        key = (ep_i, seed)
        if key not in expected_keys or key in out:
            continue
        raw_log = rec.get("raw_log_path")
        if not raw_log:
            continue
        lp = Path(raw_log)
        if not lp.is_absolute():
            lp = base_root / lp
        if not lp.is_file():
            continue
        out[key] = rec
    return out


def is_experiment_complete(
    summary_path: Path,
    expected_meta: dict,
    expected_keys: set[tuple[int, int]],
    repo_root: Path | None = None,
) -> bool:
    if not expected_keys or not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not metadata_compatible(data.get("metadata") or {}, expected_meta):
        return False
    raw_eps = data.get("episodes")
    if not isinstance(raw_eps, list) or len(raw_eps) != len(expected_keys):
        return False
    base_root = repo_root or REPO_ROOT
    seen: set[tuple[int, int]] = set()
    for rec in raw_eps:
        if not isinstance(rec, dict) or is_error_record(rec):
            return False
        ep_i = _strict_int(rec.get("episode_idx"))
        seed = _strict_int(rec.get("seed"))
        if ep_i is None or seed is None:
            return False
        key = (ep_i, seed)
        if key not in expected_keys or key in seen:
            return False
        raw_log = rec.get("raw_log_path")
        if not raw_log:
            return False
        lp = Path(raw_log)
        if not lp.is_absolute():
            lp = base_root / lp
        if not lp.is_file():
            return False
        seen.add(key)
    return seen == expected_keys


def _make_error_record(
    episode_idx: int,
    seed: int,
    args: argparse.Namespace,
    task_label: str,
    ep_log: Path,
    exc: Exception,
) -> dict:
    err_reason = f"EPISODE_ERROR: {type(exc).__name__}: {str(exc)[:160]}"
    ep_log.parent.mkdir(parents=True, exist_ok=True)
    # Append if events were already written (e.g. post-episode video error) instead of destroying trajectory logs.
    with ep_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": -1, "stage": "episode_error", "error": err_reason}, ensure_ascii=False) + "\n")
    return {
        "episode_idx": episode_idx,
        "seed": seed,
        "backend": args.backend,
        "task_name": task_label,
        "instruction": "",
        "mode": args.mode,
        "camera_mode": args.camera_mode,
        "friction_scale": float(args.friction_scale),
        "first_grasp_offset_xy": [float(args.first_grasp_offset[0]), float(args.first_grasp_offset[1])],
        "success": False,
        "grasped_target": False,
        "stage_score": 0,
        "steps": 0,
        "sim_steps": 0,
        "vlm_calls": 0,
        "recovery_triggers": 0,
        "recovery_successes": 0,
        "wrist_servo_adjustments": 0,
        "failure_reason": err_reason,
        "duration_sec": 0.0,
        "mass_scale": float(args.mass_scale),
        "shuffle_objects": bool(args.shuffle_objects),
        "grasp_noise_std_m": float(args.grasp_noise_std),
        "wrist_servo": bool(args.wrist_servo),
        "init_layout": {},
        "raw_log_path": str(ep_log.relative_to(REPO_ROOT)),
        "video_path": "",
    }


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

    summary_path = log_dir / "summary.json"
    expected_keys = {(idx, args.start_seed + idx - 1) for idx in range(1, args.episodes + 1)}
    expected_meta = build_run_metadata(args)
    resumable = (
        _load_resumable_records(summary_path, expected_meta, expected_keys, repo_root=REPO_ROOT)
        if args.resume
        else {}
    )
    records_by_key: dict[tuple[int, int], dict] = dict(resumable)

    def _ordered_records() -> list:
        return [records_by_key[k] for k in sorted(records_by_key)]

    def _persist_checkpoint() -> dict:
        recs = _ordered_records()
        s = summarize(recs)
        active_libero_root = getattr(env, "libero_root", None)
        meta = build_run_metadata(
            args,
            libero_root=Path(active_libero_root) if active_libero_root is not None else None,
        )
        _atomic_write_json(summary_path, {"experiment": exp_id, "metadata": meta, "summary": s, "episodes": recs})
        write_summary_md(exp_id, args, s, recs, log_dir / "summary.md")
        return s

    try:
        print(
            f"[eval] Running {args.episodes} episodes -> {log_dir} "
            f"(camera={args.camera_size}px, shuffle={args.shuffle_objects}, "
            f"mass={args.mass_scale}, grasp_noise={args.grasp_noise_std}, wrist_servo={args.wrist_servo}, "
            f"resume={args.resume}, resumed={len(resumable)})"
        )
        for idx in range(1, args.episodes + 1):
            seed = args.start_seed + idx - 1
            key = (idx, seed)
            ep_log = log_dir / f"ep_{idx:02d}_seed{seed}.jsonl"
            if key in resumable:
                rec = resumable[key]
                tag = "SUCCESS" if rec.get("success") else f"FAIL({rec.get('failure_reason')})"
                print(
                    f"  [Ep {idx:02d}/{args.episodes:02d} | seed={seed:02d}] RESUMED {tag} | "
                    f"score={rec.get('stage_score', 0)} | steps={rec.get('steps', 0)}/{rec.get('sim_steps', 0)}"
                )
                continue

            want_vid = args.record_video or (args.record_first_n > 0 and idx <= args.record_first_n)
            env.config.record_video = want_vid
            candidate_vid = REPO_ROOT / "videos" / f"{exp_id}_ep{idx:02d}_seed{seed}.mp4"
            ep_vid = candidate_vid if want_vid else None
            # Clean any stale log/video from an earlier attempt before retrying (even when recording is disabled)
            if ep_log.exists():
                ep_log.unlink(missing_ok=True)
            if candidate_vid.exists():
                candidate_vid.unlink(missing_ok=True)
            try:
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
                if rec.get("video_path"):
                    try:
                        rec["video_path"] = str(Path(rec["video_path"]).resolve().relative_to(REPO_ROOT.resolve()))
                    except ValueError:
                        pass
            except Exception as exc:
                if args.fail_fast:
                    raise
                rec = _make_error_record(idx, seed, args, task_label, ep_log, exc)
                records_by_key[key] = rec
                print(f"  [Ep {idx:02d}/{args.episodes:02d} | seed={seed:02d}] {rec['failure_reason']}")
                _persist_checkpoint()
                continue

            records_by_key[key] = rec
            tag = "SUCCESS" if rec.get("success") else f"FAIL({rec.get('failure_reason')})"
            print(
                f"  [Ep {idx:02d}/{args.episodes:02d} | seed={seed:02d}] {tag} | "
                f"score={rec.get('stage_score', 0)} | steps={rec.get('steps', 0)}/{rec.get('sim_steps', 0)} | "
                f"vlm={rec.get('vlm_calls', 0)} | "
                f"rec={rec.get('recovery_successes', 0)}/{rec.get('recovery_triggers', 0)} | "
                f"{rec.get('duration_sec', 0.0)}s"
            )
            if rec.get("video_path"):
                print(f"    video -> {rec['video_path']}")

            _persist_checkpoint()
    finally:
        if hasattr(vlm, "close"):
            vlm.close()
        env.close()

    summary = _persist_checkpoint()
    err_note = f", Errors={summary['num_error_episodes']}" if summary.get("num_error_episodes", 0) > 0 else ""
    print(
        f"[eval] Summary: Valid={summary.get('num_valid_episodes', summary['num_episodes'])}/{summary['num_episodes']}{err_note}, "
        f"Success={summary['success_rate']*100:.1f}%, "
        f"AvgScore={summary['avg_stage_score']:.2f}, AvgSteps={summary['avg_steps']:.2f}/{summary['avg_sim_steps']:.0f}, "
        f"Recovery={summary['recovery_successes']}/{summary['recovery_triggers']}"
    )
    if args.episodes > 0 and summary.get("num_valid_episodes", 0) == 0:
        print(
            f"[eval] ERROR: 0/{summary['num_episodes']} valid episodes completed cleanly (all episodes failed with errors).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
