#!/usr/bin/env python3
"""Run ablation & physics-stress experiments and generate a report-ready Markdown table."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_15_episodes import is_experiment_complete


@dataclass(frozen=True)
class AblationGroup:
    label: str
    mode: str
    camera_mode: str
    friction_scale: float
    mass_scale: float
    wrist_servo: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run homework ablation experiments.")
    parser.add_argument("--backend", default="libero", choices=["libero", "robotwin"])
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=5)
    parser.add_argument("--robotwin-task", default="place_object_basket")
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--offset-x", type=float, default=0.055, help="First-grasp XY offset to trigger missed grasp")
    parser.add_argument("--camera-size", type=int, default=384, help="RGB-D camera resolution (default: 384)")
    parser.add_argument("--record-first-n", type=int, default=0, help="Record MP4 videos for the first N episodes per group")
    parser.add_argument(
        "--mass-scale",
        type=float,
        default=1.0,
        help="Baseline object mass scale for non-stress groups (G4 stress uses 2.0 unless overridden >1.0)",
    )
    parser.add_argument(
        "--grasp-noise-std",
        type=float,
        default=0.0,
        help="Controllable Gaussian XY grasp noise std (m) forwarded to run_15_episodes.py",
    )
    parser.add_argument(
        "--shuffle-objects",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shuffle tabletop objects per episode (default: True)",
    )
    parser.add_argument(
        "--include-wrist-servo",
        action="store_true",
        help="Include optional G5_closed_loop_wrist_servo ablation group",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Optional group filter, e.g. --groups G1 G3 or --groups G3_closed_loop_global_only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed groups and forward --resume to partially completed groups",
    )
    return parser


def define_groups(args: argparse.Namespace) -> List[AblationGroup]:
    base_mass = float(args.mass_scale)
    stress_mass = 2.0 if base_mass == 1.0 else base_mass
    all_groups = [
        AblationGroup("G1_closed_loop_dual_cam", "closed_loop", "both", 1.0, base_mass, False),
        AblationGroup("G2_open_loop_no_recovery", "open_loop", "both", 1.0, base_mass, False),
        AblationGroup("G3_closed_loop_global_only", "closed_loop", "global_only", 1.0, base_mass, False),
        AblationGroup("G4_closed_loop_physics_stress", "closed_loop", "both", 0.35, stress_mass, False),
    ]
    g5 = AblationGroup("G5_closed_loop_wrist_servo", "closed_loop", "both", 1.0, base_mass, True)

    tokens: List[str] = []
    if args.groups:
        for item in args.groups:
            tokens.extend([t.strip().lower() for t in item.split(",") if t.strip()])

    include_g5 = bool(args.include_wrist_servo) or any(t.startswith("g5") for t in tokens)
    if include_g5:
        all_groups.append(g5)

    if not tokens:
        return all_groups

    selected: List[AblationGroup] = []
    for g in all_groups:
        gl = g.label.lower()
        prefix = gl.split("_", 1)[0]
        if any(t == gl or t == prefix or gl.startswith(t) for t in tokens):
            selected.append(g)
    if not selected:
        valid = ", ".join(g.label for g in all_groups)
        raise ValueError(f"No ablation groups matched {args.groups!r}. Valid groups: {valid}")
    return selected


def build_group_command(args: argparse.Namespace, group: AblationGroup, exp_id: str) -> List[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "eval" / "run_15_episodes.py"),
        "--backend",
        args.backend,
        "--suite",
        args.suite,
        "--task-id",
        str(args.task_id),
        "--robotwin-task",
        args.robotwin_task,
        "--mode",
        group.mode,
        "--camera-mode",
        group.camera_mode,
        "--friction-scale",
        str(group.friction_scale),
        "--mass-scale",
        str(group.mass_scale),
        "--grasp-noise-std",
        str(args.grasp_noise_std),
        "--shuffle-objects" if args.shuffle_objects else "--no-shuffle-objects",
        "--first-grasp-offset",
        str(args.offset_x),
        "0.0",
        "--episodes",
        str(args.episodes),
        "--camera-size",
        str(args.camera_size),
        "--save-keyframes",
        "--exp-id",
        exp_id,
    ]
    if group.wrist_servo:
        cmd.append("--wrist-servo")
    if args.record_first_n > 0:
        cmd.extend(["--record-first-n", str(args.record_first_n)])
    if getattr(args, "resume", False):
        cmd.append("--resume")
    return cmd


def _expected_group_meta(args: argparse.Namespace, group: AblationGroup) -> dict:
    return {
        "backend": args.backend,
        "suite": args.suite,
        "task_id": int(args.task_id),
        "robotwin_task": args.robotwin_task,
        "mode": group.mode,
        "camera_mode": group.camera_mode,
        "wrist_servo": bool(group.wrist_servo),
        "friction_scale": float(group.friction_scale),
        "mass_scale": float(group.mass_scale),
        "shuffle_objects": bool(args.shuffle_objects),
        "grasp_noise_std": float(args.grasp_noise_std),
        "first_grasp_offset": [float(args.offset_x), 0.0],
        "max_retries": 3,
        "max_steps": 12,
        "camera_size": int(args.camera_size),
    }


def _group_already_complete(exp_dir: Path, args: argparse.Namespace, group: AblationGroup) -> bool:
    expected_keys = {(idx, idx - 1) for idx in range(1, int(args.episodes) + 1)}
    return is_experiment_complete(
        exp_dir / "summary.json",
        expected_meta=_expected_group_meta(args, group),
        expected_keys=expected_keys,
        repo_root=REPO_ROOT,
    )


def format_comparison_markdown(
    args: argparse.Namespace,
    rows: Sequence[tuple[AblationGroup, dict]],
) -> str:
    task_desc = f"`{args.suite}` task {args.task_id}" if args.backend == "libero" else f"`{args.robotwin_task}`"
    lines = [
        f"# Ablation Results (`{args.backend}` / {task_desc})",
        "",
        (
            f"- **Episodes/Group**: `{args.episodes}` | **Camera Size**: `{args.camera_size}px` | "
            f"**Shuffle**: `{bool(args.shuffle_objects)}` | **First-Grasp Offset**: `({args.offset_x}, 0.0)` | "
            f"**Grasp Noise Std**: `{args.grasp_noise_std}`"
        ),
        "",
        (
            "| Group | Mode | Camera | Friction | Mass | Shuffle | Episodes | Success Rate | "
            "Avg Stage Score | Avg Steps (HL/Sim) | Recovery Rate | Avg Time | Avg Tokens |"
        ),
        "|---|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, s in rows:
        mode_disp = f"{group.mode}+servo" if group.wrist_servo else group.mode
        n_valid = s.get("num_valid_episodes", s["num_episodes"])
        n_err = s.get("num_error_episodes", 0)
        ep_disp = f"{n_valid}/{s['num_episodes']} ({n_err} err)" if n_err > 0 else f"{s['num_episodes']}"
        rec_trig = s.get("recovery_triggers")
        rec_disp = "N/A" if (rec_trig is not None and int(rec_trig) == 0) else f"{s['recovery_success_rate']*100:.1f}%"
        lines.append(
            f"| {group.label} | `{mode_disp}` | `{group.camera_mode}` | {group.friction_scale:.2f} | "
            f"{group.mass_scale:.2f} | {'Y' if args.shuffle_objects else 'N'} | {ep_disp} | "
            f"{s['success_rate']*100:.1f}% | {s['avg_stage_score']:.2f} | "
            f"{s['avg_steps']:.2f} / {s.get('avg_sim_steps', 0.0):.0f} | "
            f"{rec_disp} | {s.get('avg_duration_sec', 0.0):.1f}s | "
            f"{s.get('avg_tokens_per_episode', 0.0):.0f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    groups = define_groups(args)

    task_tag = f"{args.suite}_t{args.task_id}" if args.backend == "libero" else args.robotwin_task
    rows: List[tuple[AblationGroup, dict]] = []
    for group in groups:
        exp_id = f"ablation_{args.backend}_{task_tag}_{group.label}"
        exp_dir = REPO_ROOT / "logs" / exp_id
        if getattr(args, "resume", False) and _group_already_complete(exp_dir, args, group):
            print(f"[ablation] Skipping completed group -> {exp_id}")
        else:
            cmd = build_group_command(args, group, exp_id)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "eval" / "extract_failure_cases.py"),
                "--exp-dir",
                str(exp_dir),
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
        s = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
        rows.append((group, s))

    out_md = REPO_ROOT / "logs" / f"ablation_{args.backend}_{task_tag}_comparison.md"
    out_md.write_text(format_comparison_markdown(args, rows), encoding="utf-8")
    print(f"[ablation] Saved comparison table -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
