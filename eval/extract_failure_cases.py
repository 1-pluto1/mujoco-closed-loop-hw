#!/usr/bin/env python3
"""Extract missed-grasp recovery demo candidates and failure cases with VLM timelines from logs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]


def _truncate(text: str, max_len: int = 120) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def resolve_episode_log(exp_dir: Path, episode: Dict[str, Any]) -> Path | None:
    raw = episode.get("raw_log_path", "")
    candidates: List[Path] = []
    if raw:
        raw_p = Path(raw)
        candidates.append(raw_p if raw_p.is_absolute() else REPO_ROOT / raw_p)
        candidates.append(exp_dir / raw_p.name)
    ep_idx = int(episode.get("episode_idx", 0))
    seed = episode.get("seed", 0)
    candidates.append(exp_dir / f"ep_{ep_idx:02d}_seed{seed}.jsonl")
    for p in candidates:
        if p.exists():
            return p
    matches = sorted(exp_dir.glob(f"ep_{ep_idx:02d}_*.jsonl"))
    return matches[0] if matches else None


def find_episode_keyframes(exp_dir: Path, episode_idx: int) -> List[Path]:
    kf_dir = exp_dir / "keyframes"
    if not kf_dir.is_dir():
        return []
    return sorted(kf_dir.glob(f"ep{episode_idx:02d}_*.png"))


def parse_jsonl_timeline(log_path: Path) -> List[str]:
    bullets: List[str] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ev = json.loads(line)
        step = ev.get("step", "?")
        stage = ev.get("stage", "event")
        verdict = ev.get("vlm_verdict") or {}

        if stage in ("visual_grounding", "plan"):
            plan = ev.get("plan") or {}
            tgt = plan.get("target_name") or plan.get("target_object") or "target"
            goal = plan.get("goal_name") or plan.get("goal_container") or "goal"
            t_xy = plan.get("target_xy_norm")
            g_xy = plan.get("goal_xy_norm")
            bullets.append(
                f"step {step} `{stage}`: target=`{tgt}` xy={t_xy}, goal=`{goal}` xy={g_xy}"
            )
        elif stage == "verify_grasp":
            att = ev.get("attempt", "?")
            status = verdict.get("status", "UNKNOWN")
            sim_lifted = ev.get("sim_lifted", ev.get("sim_grasped"))
            offset = ev.get("offset_xy")
            reason = _truncate(verdict.get("reason", ""))
            bullets.append(
                f"step {step} `verify_grasp` (attempt {att}, offset={offset}, sim_lifted={sim_lifted}): "
                f"**{status}** — {reason}"
            )
        elif stage == "recovery_action":
            att = ev.get("attempt", ev.get("cycle", "?"))
            act = ev.get("action", "RECOVERY")
            ref_xy = ev.get("refined_target_xy_norm")
            bullets.append(f"step {step} `recovery_action` (attempt {att}): `{act}` refined_xy={ref_xy}")
        elif stage == "verify_place":
            cyc = ev.get("cycle", "?")
            status = verdict.get("status", "UNKNOWN")
            reason = _truncate(verdict.get("reason", ""))
            bullets.append(f"step {step} `verify_place` (cycle {cyc}): **{status}** — {reason}")
        elif stage == "after_grasp_open_loop":
            att = ev.get("attempt", "?")
            sim_lifted = ev.get("sim_lifted", ev.get("sim_grasped"))
            offset = ev.get("offset_xy")
            bullets.append(
                f"step {step} `{stage}` (attempt {att}, offset={offset}, sim_lifted={sim_lifted})"
            )
        else:
            status = verdict.get("status") or ev.get("status") or ev.get("action") or ""
            detail = f" ({status})" if status else ""
            bullets.append(f"step {step} `{stage}`{detail}")
    return bullets


def _append_case_block(lines: List[str], exp_dir: Path, header: str, episode: Dict[str, Any]) -> None:
    lines.append(header)
    log_path = resolve_episode_log(exp_dir, episode)
    if log_path is not None:
        timeline = parse_jsonl_timeline(log_path)
        for item in timeline:
            lines.append(f"  - {item}")
    else:
        lines.append("  - *(JSONL log not found)*")
    keyframes = find_episode_keyframes(exp_dir, int(episode.get("episode_idx", 0)))
    if keyframes:
        rel_kfs = []
        for kf in keyframes:
            try:
                rel_kfs.append(f"`{kf.relative_to(REPO_ROOT)}`")
            except ValueError:
                rel_kfs.append(f"`{kf}`")
        lines.append(f"  - Keyframes: {', '.join(rel_kfs)}")


def extract_case_analysis(exp_dir: Path, max_cases: int = 5) -> Path:
    data = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = data.get("episodes", [])

    recoveries = [e for e in episodes if e.get("success") and e.get("recovery_successes", 0) > 0]
    failures = [e for e in episodes if not e.get("success")]

    lines = [f"# Case Analysis: `{exp_dir.name}`", "", "## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）", ""]
    if not recoveries:
        lines.append("- 暂无触发恢复后成功的对局。")
    for e in recoveries[:max_cases]:
        header = (
            f"- **Ep {e['episode_idx']:02d} (seed={e['seed']})**: score={e['stage_score']}, "
            f"steps={e['steps']}, rec={e['recovery_successes']}/{e['recovery_triggers']}, "
            f"log=`{e.get('raw_log_path', '')}`"
        )
        _append_case_block(lines, exp_dir, header, e)

    lines.extend(["", "## 2. 典型失败案例（报告至少分析 2 个）", ""])
    if not failures:
        lines.append("- 当前实验组无失败对局。")
    for e in failures[:max_cases]:
        header = (
            f"- **Ep {e['episode_idx']:02d} (seed={e['seed']})**: score={e['stage_score']}, "
            f"steps={e['steps']}, reason=`{e.get('failure_reason') or 'UNKNOWN'}`, "
            f"log=`{e.get('raw_log_path', '')}`"
        )
        _append_case_block(lines, exp_dir, header, e)

    out_md = exp_dir / "case_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract recovery demos and failure cases from logs/.")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory under logs/")
    parser.add_argument("--max-cases", type=int, default=5, help="Max episodes per section")
    args = parser.parse_args(argv)

    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = REPO_ROOT / exp_dir

    out_md = extract_case_analysis(exp_dir, max_cases=args.max_cases)
    print(f"[cases] Saved -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
