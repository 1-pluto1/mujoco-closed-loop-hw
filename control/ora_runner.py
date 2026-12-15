"""Wrapper around ORA's CLI (`./scripts/ora run --emit jsonl`) for automated evaluation."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from control.recovery_policy import RecoveryPolicy, StageScorer
from env.task_specs import ExperimentSpec, TaskSpec, get_task_spec


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EpisodeMetrics:
    episode_idx: int
    seed: int
    task_name: str
    ora_task: str
    backend: str
    mode: str
    perturbation: str
    success: bool
    grasped_target: bool
    stage_score: int
    steps: int
    recovery_triggers: int
    recovery_successes: int
    failure_reason: str
    duration_sec: float
    ora_run_id: Optional[str] = None
    raw_log_path: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_ora_jsonl_events(events: List[Dict[str, Any]], scorer: StageScorer) -> Dict[str, Any]:
    """Extract success, steps, grasp progress, and recovery signals from ORA JSONL events."""
    steps = 0
    grasped_target = False
    success = False
    recovery_triggers = 0
    recovery_successes = 0
    ora_run_id: Optional[str] = None
    failure_reason = ""
    had_retry_open = False

    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ora_run_id is None and ev.get("run_id"):
            ora_run_id = str(ev["run_id"])

        ev_type = str(ev.get("type", ev.get("event", ""))).lower()
        if ev_type in {"episode_start", "config", "system", "metadata"}:
            continue

        text_blob = json.dumps(ev, ensure_ascii=False).lower()

        if ev_type in {"turn", "action", "tool_call", "code_exec", "decision"} or "tool" in ev_type:
            steps += 1

        if ev_type != "episode_end" and any(k in text_blob for k in ("grasp_success", "picked", "lifted", "holding")):
            grasped_target = True
            if had_retry_open:
                recovery_successes += 1
                had_retry_open = False

        if ev_type != "episode_end" and any(k in text_blob for k in ("missed_grasp", "realign", "collision", "re-grasp", "slip")):
            recovery_triggers += 1
            had_retry_open = True

        if ev.get("success") is True or ev.get("verdict") == "success":
            success = True
            grasped_target = True
            if had_retry_open:
                recovery_successes += 1
                had_retry_open = False

        if ev.get("stop_reason") and not success:
            failure_reason = str(ev["stop_reason"])

    if not success and not failure_reason:
        failure_reason = "TASK_INCOMPLETE_OR_TIMEOUT"

    return {
        "success": success,
        "grasped_target": grasped_target,
        "stage_score": scorer.score(success=success, grasped_target=grasped_target),
        "steps": steps,
        "recovery_triggers": recovery_triggers,
        "recovery_successes": recovery_successes,
        "failure_reason": "" if success else failure_reason,
        "ora_run_id": ora_run_id,
    }


class EpisodeRunner:
    """Runs single or batched episodes via ORA CLI and writes raw JSONL logs."""

    def __init__(self, exp: ExperimentSpec, log_dir: Path, dry_run: bool = False):
        self.exp = exp
        self.task: TaskSpec = get_task_spec(exp.task_name)
        self.policy = RecoveryPolicy(
            mode=exp.mode,
            max_turns=exp.max_turns,
            max_retries_per_step=exp.max_retries_per_step,
        )
        self.scorer = StageScorer()
        self.log_dir = log_dir
        self.dry_run = dry_run
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def resolve_ora_task(self) -> str:
        return self.task.perturbation_tasks.get(self.exp.perturbation, self.task.ora_task)

    def build_ora_command(self, seed: int) -> List[str]:
        ora_bin = str(REPO_ROOT / "scripts" / "ora")
        ora_task = self.resolve_ora_task()
        cmd = [
            ora_bin,
            "run",
            "--env",
            self.task.backend,
            "--task",
            ora_task,
            "--seed",
            str(seed),
            "--provider-profile",
            self.exp.provider_profile,
            "--gpu",
            str(self.exp.gpu),
            "--confirm-launch",
            "--yes",
            "--emit",
            "jsonl",
            "--world-view",
            "off",
        ]
        if self.task.backend == "robotwin":
            cfg = "demo_clean" if self.exp.perturbation == "clean" else "demo_randomized"
            cmd.extend(["--task-config", cfg])
        return cmd

    def _run_dry_episode(self, episode_idx: int, seed: int, raw_log_path: Path) -> EpisodeMetrics:
        """Deterministic synthetic dry-run to validate pipeline & logging without GPU."""
        rng = random.Random(seed * 97 + (1 if self.exp.mode == "closed_loop" else 13))
        t0 = time.time()
        events: List[Dict[str, Any]] = [
            {
                "type": "episode_start",
                "dry_run": True,
                "run_id": f"dryrun_{self.exp.exp_id}_ep{episode_idx:02d}",
                "task": self.resolve_ora_task(),
                "seed": seed,
                "mode": self.exp.mode,
                "perturbation": self.exp.perturbation,
                "policy_hint": self.policy.recovery_prompt_hint(),
            }
        ]
        # Simulate realistic closed-loop vs open-loop behavior under perturbation
        pert_penalty = 0.25 if self.exp.perturbation != "none" else 0.0
        first_grasp_ok = rng.random() > (0.35 + pert_penalty)
        events.append({"type": "tool_call", "step": 1, "action": "locate_and_approach"})
        events.append({"type": "tool_call", "step": 2, "action": "align_wrist_and_grasp"})

        if first_grasp_ok:
            events.append({"type": "observation", "detail": "grasp_success_lifted"})
            events.append({"type": "tool_call", "step": 3, "action": "transport_and_place"})
            events.append({"type": "episode_end", "success": True, "verdict": "success"})
        elif self.exp.mode == "open_loop":
            events.append({"type": "observation", "detail": "missed_grasp_no_recovery"})
            events.append({"type": "episode_end", "success": False, "stop_reason": "MISSED_GRASP_OPEN_LOOP"})
        else:
            events.append({"type": "observation", "detail": "missed_grasp_detected_by_wrist_cam"})
            events.append({"type": "tool_call", "step": 3, "action": "retry_open_lift_realign_grasp"})
            recovered = rng.random() > (0.15 + pert_penalty * 0.5)
            if recovered:
                events.append({"type": "observation", "detail": "grasp_success_after_realign"})
                events.append({"type": "tool_call", "step": 4, "action": "transport_and_place"})
                events.append({"type": "episode_end", "success": True, "verdict": "success"})
            else:
                events.append({"type": "episode_end", "success": False, "stop_reason": "MAX_RETRIES_MISSED_GRASP"})

        with raw_log_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

        parsed = parse_ora_jsonl_events(events, self.scorer)
        return EpisodeMetrics(
            episode_idx=episode_idx,
            seed=seed,
            task_name=self.exp.task_name,
            ora_task=self.resolve_ora_task(),
            backend=self.task.backend,
            mode=self.exp.mode,
            perturbation=self.exp.perturbation,
            duration_sec=round(time.time() - t0, 3),
            raw_log_path=str(raw_log_path.relative_to(REPO_ROOT)),
            notes=["DRY_RUN_PLACEHOLDER_NOT_REAL_SIM"],
            **parsed,
        )

    def run_episode(self, episode_idx: int, seed: int, timeout_sec: int = 900) -> EpisodeMetrics:
        raw_log_path = self.log_dir / f"ep_{episode_idx:02d}_seed{seed}.jsonl"
        if self.dry_run:
            return self._run_dry_episode(episode_idx, seed, raw_log_path)

        cmd = self.build_ora_command(seed)
        env = os.environ.copy()
        env["HW_CLOSED_LOOP_MODE"] = self.exp.mode
        env["HW_MAX_TURNS"] = str(self.policy.effective_max_turns())
        env["HW_MAX_RETRIES"] = str(self.exp.max_retries_per_step)

        t0 = time.time()
        events: List[Dict[str, Any]] = []
        notes: List[str] = []

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            with raw_log_path.open("w", encoding="utf-8") as f:
                for line in proc.stdout.splitlines():
                    f.write(line + "\n")
                    line_s = line.strip()
                    if line_s.startswith("{") and line_s.endswith("}"):
                        try:
                            events.append(json.loads(line_s))
                        except json.JSONDecodeError:
                            pass
                if proc.stderr.strip():
                    err_ev = {"type": "stderr", "content": proc.stderr[-2000:]}
                    f.write(json.dumps(err_ev, ensure_ascii=False) + "\n")
                    events.append(err_ev)
            if proc.returncode != 0:
                notes.append(f"ora_exit_code={proc.returncode}")
        except subprocess.TimeoutExpired:
            notes.append(f"timeout_after_{timeout_sec}s")
            timeout_ev = {"type": "episode_end", "success": False, "stop_reason": "TIMEOUT"}
            events.append(timeout_ev)
            with raw_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(timeout_ev, ensure_ascii=False) + "\n")

        parsed = parse_ora_jsonl_events(events, self.scorer)
        return EpisodeMetrics(
            episode_idx=episode_idx,
            seed=seed,
            task_name=self.exp.task_name,
            ora_task=self.resolve_ora_task(),
            backend=self.task.backend,
            mode=self.exp.mode,
            perturbation=self.exp.perturbation,
            duration_sec=round(time.time() - t0, 2),
            raw_log_path=str(raw_log_path.relative_to(REPO_ROOT)),
            notes=notes,
            **parsed,
        )
