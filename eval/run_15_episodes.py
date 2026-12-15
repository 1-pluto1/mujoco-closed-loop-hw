#!/usr/bin/env python3
"""Run 15 randomized episodes on LIBERO or RoboTwin via ORA and export logs & metrics.

Usage examples:
  # Dry-run pipeline verification on a CPU dev machine (no GPU / no API tokens):
  python3 eval/run_15_episodes.py --task libero_pick_place --dry-run

  # Real 15-episode closed-loop evaluation on a GPU machine (LIBERO / MuJoCo):
  python3 eval/run_15_episodes.py --task libero_pick_place --mode closed_loop --perturbation none --gpu 0

  # Real 15-episode RoboTwin evaluation:
  python3 eval/run_15_episodes.py --task robotwin_basket --mode closed_loop --perturbation randomized --gpu 0
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from control.ora_runner import EpisodeRunner
from control.recovery_policy import StageScorer
from env.task_specs import DEFAULT_SEEDS_15, ExperimentSpec, HOMEWORK_TASKS


def write_markdown_summary(exp: ExperimentSpec, summary: dict, episodes: list, out_md: Path, dry_run: bool) -> None:
    lines = [
        f"# Experiment Summary: `{exp.exp_id}`",
        "",
        f"- **Task**: `{exp.task_name}` | **Mode**: `{exp.mode}` | **Perturbation**: `{exp.perturbation}`",
        f"- **Provider Profile**: `{exp.provider_profile}` | **Max Turns**: `{exp.max_turns}` | **Dry Run**: `{dry_run}`",
        f"- **Generated At**: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Episodes | Success Rate | Avg Stage Score | Avg Steps | Recovery Triggers | Recovery Success Rate |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {summary['num_episodes']} | {summary['success_rate'] * 100:.1f}% | "
            f"{summary['avg_stage_score']:.2f} | {summary['avg_steps']:.2f} | "
            f"{summary['recovery_triggers']} | {summary['recovery_success_rate'] * 100:.1f}% |"
        ),
        "",
        "## Per-Episode Results",
        "",
        "| Ep | Seed | Success | Grasped | Score | Steps | Recoveries (ok/trig) | Failure Reason | Raw Log |",
        "|---:|---:|:---:|:---:|---:|---:|:---:|---|---|",
    ]
    for ep in episodes:
        lines.append(
            f"| {ep['episode_idx']:02d} | {ep['seed']} | {'Y' if ep['success'] else 'N'} | "
            f"{'Y' if ep['grasped_target'] else 'N'} | {ep['stage_score']} | {ep['steps']} | "
            f"{ep['recovery_successes']}/{ep['recovery_triggers']} | "
            f"{ep['failure_reason'] or '-'} | `{ep['raw_log_path']}` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 15 randomized homework evaluation episodes.")
    parser.add_argument("--task", default="libero_pick_place", choices=sorted(HOMEWORK_TASKS.keys()))
    parser.add_argument("--mode", default="closed_loop", choices=["closed_loop", "open_loop"])
    parser.add_argument("--perturbation", default="none", help="none | swap | object | lan | clean | randomized")
    parser.add_argument("--episodes", type=int, default=15, help="Number of episodes (homework requires 15)")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--provider-profile", default="deepseek_flash_openai_low_16k_v1")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=900, help="Per-episode timeout in seconds")
    parser.add_argument("--exp-id", default="", help="Custom experiment directory name under logs/")
    parser.add_argument("--dry-run", action="store_true", help="Simulate pipeline without GPU or API calls")
    args = parser.parse_args()

    seeds = list(DEFAULT_SEEDS_15[: args.episodes]) if args.episodes <= len(DEFAULT_SEEDS_15) else list(range(args.episodes))
    tag = "dryrun_" if args.dry_run else ""
    exp_id = args.exp_id or f"{tag}{args.task}_{args.mode}_{args.perturbation}"
    log_dir = REPO_ROOT / "logs" / exp_id

    exp = ExperimentSpec(
        exp_id=exp_id,
        task_name=args.task,
        mode=args.mode,
        perturbation=args.perturbation,
        max_turns=args.max_turns,
        max_retries_per_step=args.max_retries,
        seeds=seeds,
        provider_profile=args.provider_profile,
        gpu=args.gpu,
    )

    runner = EpisodeRunner(exp=exp, log_dir=log_dir, dry_run=args.dry_run)
    records = []

    print(f"[eval] Starting {len(seeds)} episodes -> {log_dir} (dry_run={args.dry_run})")
    for idx, seed in enumerate(seeds, start=1):
        res = runner.run_episode(episode_idx=idx, seed=seed, timeout_sec=args.timeout)
        records.append(res.to_dict())
        status = "SUCCESS" if res.success else f"FAIL({res.failure_reason})"
        print(
            f"  [Ep {idx:02d}/{len(seeds):02d} | seed={seed:02d}] {status} | "
            f"score={res.stage_score} | steps={res.steps} | rec={res.recovery_successes}/{res.recovery_triggers}"
        )

    scorer = StageScorer()
    summary = scorer.summarize_episodes(records)

    out_json = log_dir / "summary.json"
    out_md = log_dir / "summary.md"
    out_json.write_text(
        json.dumps({"experiment": exp_id, "dry_run": args.dry_run, "summary": summary, "episodes": records}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    write_markdown_summary(exp, summary, records, out_md, args.dry_run)

    print(
        f"[eval] Done! Success={summary['success_rate']*100:.1f}%, "
        f"AvgScore={summary['avg_stage_score']:.2f}, AvgSteps={summary['avg_steps']:.2f}"
    )
    print(f"[eval] Saved summary -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
