#!/usr/bin/env python3
"""Run homework ablation / stress-test groups and generate a comparison table.

Default 2 comparison experiments aligned with homework Section 3:
  1) Open-loop (no visual recovery) vs. Closed-loop (visual verification + retry)
  2) Nominal scene vs. Perturbed scene (LIBERO-Pro `_swap` or RoboTwin `demo_randomized`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 2-group homework ablation experiments.")
    parser.add_argument("--task", default="libero_pick_place")
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--provider-profile", default="deepseek_flash_openai_low_16k_v1")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pert_stress = "randomized" if args.task.startswith("robotwin") else "swap"
    pert_base = "clean" if args.task.startswith("robotwin") else "none"
    prefix = "dryrun_ablation_" if args.dry_run else "ablation_"

    groups = [
        ("G1_closed_loop_base", "closed_loop", pert_base),
        ("G2_open_loop_base", "open_loop", pert_base),
        ("G3_closed_loop_perturbed", "closed_loop", pert_stress),
    ]

    rows = []
    for label, mode, pert in groups:
        exp_id = f"{prefix}{args.task}_{label}"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "eval" / "run_15_episodes.py"),
            "--task",
            args.task,
            "--mode",
            mode,
            "--perturbation",
            pert,
            "--episodes",
            str(args.episodes),
            "--provider-profile",
            args.provider_profile,
            "--gpu",
            str(args.gpu),
            "--exp-id",
            exp_id,
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

        summary_path = REPO_ROOT / "logs" / exp_id / "summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        s = data["summary"]
        rows.append((label, mode, pert, s))

    out_md = REPO_ROOT / "logs" / f"{prefix}{args.task}_comparison.md"
    lines = [
        f"# Ablation Comparison (`{args.task}`, dry_run={args.dry_run})",
        "",
        "| Group | Mode | Perturbation | Episodes | Success Rate | Avg Score | Avg Steps | Recovery Rate |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, mode, pert, s in rows:
        lines.append(
            f"| {label} | `{mode}` | `{pert}` | {s['num_episodes']} | "
            f"{s['success_rate']*100:.1f}% | {s['avg_stage_score']:.2f} | "
            f"{s['avg_steps']:.2f} | {s['recovery_success_rate']*100:.1f}% |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablation] Saved comparison table -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
