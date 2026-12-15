"""Closed-loop failure recovery policy and stage scoring rules.

Aligns with homework Section 2 & 3:
- Stage scores: e.g., grasp lifted = 50, placed in target = 100.
- Loop guards: max episode turns and max consecutive retries to prevent infinite loops.
- Structured failure taxonomy: MISSED_GRASP, WRONG_OBJECT, MISALIGNED, COLLISION, TIMEOUT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


FAILURE_TYPES = (
    "MISSED_GRASP",
    "WRONG_OBJECT",
    "MISALIGNED",
    "COLLISION_OR_BLOCKED",
    "DROPPED_OUTSIDE",
    "MAX_TURNS_EXCEEDED",
)


@dataclass
class RecoveryPolicy:
    """Guardrails and recovery strategy for VLM closed-loop execution."""

    mode: str = "closed_loop"  # "closed_loop" or "open_loop"
    max_turns: int = 15
    max_retries_per_step: int = 3

    def effective_max_turns(self) -> int:
        """Open-loop baseline only permits a single planning/execution round without retry."""
        if self.mode == "open_loop":
            return 1
        return max(1, self.max_turns)

    def should_abort(self, turn_idx: int, consecutive_failures: int) -> bool:
        if turn_idx >= self.effective_max_turns():
            return True
        if self.mode == "closed_loop" and consecutive_failures >= self.max_retries_per_step:
            return True
        return False

    def recovery_prompt_hint(self) -> str:
        """Instruction block describing closed-loop visual check and recovery protocol."""
        if self.mode == "open_loop":
            return (
                "Execute the full pick-and-place plan in a single pass based on the initial "
                "observation without iterative visual recovery."
            )
        return (
            "After every motion or grasp step, inspect BOTH the third-person global camera "
            "and the wrist camera. If the gripper is empty (MISSED_GRASP), holding the wrong "
            "object (WRONG_OBJECT), or misaligned (MISALIGNED), immediately open the gripper, "
            "lift to a safe clearance height, re-estimate the target 3D position, and retry. "
            f"Respect the budget limit (max {self.max_turns} turns, max {self.max_retries_per_step} "
            "consecutive retries per step)."
        )


@dataclass
class StageScorer:
    """Computes homework stage scores (0 / 50 / 100) from episode signals."""

    grasp_score: int = 50
    place_score: int = 100

    def score(self, success: bool, grasped_target: bool) -> int:
        if success:
            return self.place_score
        if grasped_target:
            return self.grasp_score
        return 0

    def summarize_episodes(self, records: List[Dict]) -> Dict[str, float]:
        n = len(records)
        if n == 0:
            return {
                "num_episodes": 0,
                "success_rate": 0.0,
                "avg_stage_score": 0.0,
                "avg_steps": 0.0,
                "recovery_triggers": 0,
                "recovery_successes": 0,
                "recovery_success_rate": 0.0,
            }
        successes = sum(1 for r in records if r.get("success"))
        avg_score = sum(float(r.get("stage_score", 0)) for r in records) / n
        avg_steps = sum(float(r.get("steps", 0)) for r in records) / n
        rec_triggers = sum(int(r.get("recovery_triggers", 0)) for r in records)
        rec_successes = sum(int(r.get("recovery_successes", 0)) for r in records)
        rec_rate = (rec_successes / rec_triggers) if rec_triggers > 0 else 0.0
        return {
            "num_episodes": n,
            "success_rate": round(successes / n, 4),
            "avg_stage_score": round(avg_score, 2),
            "avg_steps": round(avg_steps, 2),
            "recovery_triggers": rec_triggers,
            "recovery_successes": rec_successes,
            "recovery_success_rate": round(rec_rate, 4),
        }
