#!/usr/bin/env python3
"""Extract typical failure cases and successful missed-grasp recovery cases from logs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract failure cases & recovery demo candidates.")
    parser.add_argument("--exp-dir", required=True, help="Path to an experiment directory under logs/")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = REPO_ROOT / exp_dir

    summary_path = exp_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.json in {exp_dir}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    episodes = data.get("episodes", [])

    failures = [ep for ep in episodes if not ep.get("success")]
    recoveries = [ep for ep in episodes if ep.get("success") and ep.get("recovery_successes", 0) > 0]

    lines = [
        f"# Case Analysis Helper: `{exp_dir.name}`",
        "",
        "## 1. 演示录屏候选（包含“抓空后自动重新抓成功”的完整过程）",
        "",
    ]
    if not recoveries:
        lines.append("- 暂未检测到带恢复成功的对局。")
    else:
        for ep in recoveries[:5]:
            run_id = ep.get("ora_run_id") or "<RUN_ID>"
            lines.append(
                f"- **Ep {ep['episode_idx']:02d} (seed={ep['seed']})**: "
                f"steps={ep['steps']}, recoveries={ep['recovery_successes']}/{ep['recovery_triggers']}, "
                f"log=`{ep['raw_log_path']}`"
            )
            lines.append(f"  - 导出视频命令参考: `./scripts/ora replay {run_id}`")

    lines.extend(["", "## 2. 典型失败案例候选（报告至少深入分析 2 个）", ""])
    if not failures:
        lines.append("- 当前实验组无失败对局。")
    else:
        for ep in failures[:5]:
            run_id = ep.get("ora_run_id") or "<RUN_ID>"
            lines.append(
                f"- **Ep {ep['episode_idx']:02d} (seed={ep['seed']})**: "
                f"score={ep['stage_score']}, steps={ep['steps']}, "
                f"reason=`{ep['failure_reason']}`, log=`{ep['raw_log_path']}`"
            )
            lines.append(f"  - 复盘命令参考: `./scripts/ora watch {run_id}`")

    out_md = exp_dir / "case_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[cases] Saved case analysis helper -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
