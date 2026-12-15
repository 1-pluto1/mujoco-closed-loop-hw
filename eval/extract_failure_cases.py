#!/usr/bin/env python3
"""Extract missed-grasp recovery demo candidates and >=2 failure cases from logs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract recovery demos and failure cases from logs/.")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory under logs/")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = REPO_ROOT / exp_dir

    data = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = data.get("episodes", [])

    recoveries = [e for e in episodes if e["success"] and e["recovery_successes"] > 0]
    failures = [e for e in episodes if not e["success"]]

    lines = [f"# Case Analysis: `{exp_dir.name}`", "", "## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）", ""]
    if not recoveries:
        lines.append("- 暂无触发恢复后成功的对局。")
    for e in recoveries[:5]:
        lines.append(
            f"- **Ep {e['episode_idx']:02d} (seed={e['seed']})**: score={e['stage_score']}, "
            f"steps={e['steps']}, rec={e['recovery_successes']}/{e['recovery_triggers']}, log=`{e['raw_log_path']}`"
        )

    lines.extend(["", "## 2. 典型失败案例（报告至少分析 2 个）", ""])
    if not failures:
        lines.append("- 当前实验组无失败对局。")
    for e in failures[:5]:
        lines.append(
            f"- **Ep {e['episode_idx']:02d} (seed={e['seed']})**: score={e['stage_score']}, "
            f"steps={e['steps']}, reason=`{e['failure_reason']}`, log=`{e['raw_log_path']}`"
        )

    out_md = exp_dir / "case_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[cases] Saved -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
