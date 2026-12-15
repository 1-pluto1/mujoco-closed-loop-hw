#!/usr/bin/env python3
"""Run 2-group ablation / stress-test experiments and generate a report-ready Markdown table."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run homework ablation experiments.")
    parser.add_argument("--backend", default="libero", choices=["libero", "robotwin"])
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--offset-x", type=float, default=0.055, help="First-grasp XY offset to trigger missed grasp")
    args = parser.parse_args()

    groups = [
        ("G1_closed_loop_dual_cam", "closed_loop", "both", 1.0, args.offset_x),
        ("G2_open_loop_no_recovery", "open_loop", "both", 1.0, args.offset_x),
        ("G3_closed_loop_global_only", "closed_loop", "global_only", 1.0, args.offset_x),
        ("G4_closed_loop_low_friction", "closed_loop", "both", 0.35, args.offset_x),
    ]

    rows = []
    for label, mode, cam, fric, dx in groups:
        exp_id = f"ablation_{args.backend}_{args.suite}_t{args.task_id}_{label}"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "eval" / "run_15_episodes.py"),
            "--backend",
            args.backend,
            "--suite",
            args.suite,
            "--task-id",
            str(args.task_id),
            "--mode",
            mode,
            "--camera-mode",
            cam,
            "--friction-scale",
            str(fric),
            "--first-grasp-offset",
            str(dx),
            "0.0",
            "--episodes",
            str(args.episodes),
            "--save-keyframes",
            "--exp-id",
            exp_id,
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        s = json.loads((REPO_ROOT / "logs" / exp_id / "summary.json").read_text(encoding="utf-8"))["summary"]
        rows.append((label, mode, cam, fric, s))

    out_md = REPO_ROOT / "logs" / f"ablation_{args.backend}_{args.suite}_t{args.task_id}_comparison.md"
    lines = [
        f"# Ablation Results (`{args.backend}` / `{args.suite}` task {args.task_id})",
        "",
        "| Group | Mode | Camera | Friction | Episodes | Success Rate | Avg Score | Avg Steps | Recovery Rate |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, mode, cam, fric, s in rows:
        lines.append(
            f"| {label} | `{mode}` | `{cam}` | {fric:.2f} | {s['num_episodes']} | "
            f"{s['success_rate']*100:.1f}% | {s['avg_stage_score']:.2f} | "
            f"{s['avg_steps']:.2f} | {s['recovery_success_rate']*100:.1f}% |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablation] Saved comparison table -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
