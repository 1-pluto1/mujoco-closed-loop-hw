"""Task and perturbation specifications for the MuJoCo Closed-Loop Control homework.

Maps homework requirements (>=3 objects, third-person + wrist cameras, >=3-step
pick-and-place with obstacle/distractor avoidance, 15 randomized initial states,
and controllable perturbations) onto ORA's LIBERO/LIBERO-Pro and RoboTwin backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


# 15 fixed randomized initial-state seeds for reproducible 15-episode evaluation.
DEFAULT_SEEDS_15: List[int] = list(range(15))


@dataclass(frozen=True)
class TaskSpec:
    """Definition of a tabletop manipulation task backed by ORA."""

    name: str
    backend: str  # "libero" or "robotwin"
    ora_task: str
    description: str
    cameras: List[str] = field(default_factory=list)
    objects_summary: str = ""
    steps_summary: str = ""
    task_config: str = "demo_randomized"  # used by RoboTwin
    # Perturbation variant mappings (e.g., LIBERO-Pro swap/object/lan or RoboTwin clean/randomized)
    perturbation_tasks: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentSpec:
    """Configuration for a benchmark or ablation run."""

    exp_id: str
    task_name: str
    mode: str = "closed_loop"  # "closed_loop" | "open_loop"
    perturbation: str = "none"  # "none" | "swap" | "object" | "lan" | "randomized" | "clean"
    max_turns: int = 15
    max_retries_per_step: int = 3
    seeds: List[int] = field(default_factory=lambda: list(DEFAULT_SEEDS_15))
    provider_profile: str = "deepseek_flash_openai_low_16k_v1"
    gpu: int = 0


HOMEWORK_TASKS: Dict[str, TaskSpec] = {
    # Pure MuJoCo (robosuite) LIBERO tabletop pick-and-place with distractors (recommended primary)
    "libero_pick_place": TaskSpec(
        name="libero_pick_place",
        backend="libero",
        ora_task="libero_object/0",
        description="LIBERO (MuJoCo) 桌面整理：在多个干扰物体中识别目标物体、绕开干扰物抓起并放入指定篮子。",
        cameras=["agentview", "robot0_eye_in_hand"],
        objects_summary=">=3 objects on tabletop (target item, distractors, target basket)",
        steps_summary="1. Locate target & distractors -> 2. Avoid obstacles & grasp -> 3. Verify grasp & place in basket",
        perturbation_tasks={
            "none": "libero_object/0",
            "swap": "libero_object_swap/0",
            "object": "libero_object_object/0",
            "lan": "libero_object_lan/0",
        },
    ),
    "libero_spatial_pick": TaskSpec(
        name="libero_spatial_pick",
        backend="libero",
        ora_task="libero_spatial/0",
        description="LIBERO-Spatial (MuJoCo) 空间关系抓取放置：根据空间方位识别目标并避障放入指定区域。",
        cameras=["agentview", "robot0_eye_in_hand"],
        objects_summary=">=3 tabletop objects with spatial distractors and target container",
        steps_summary="1. Ground spatial relation -> 2. Align & grasp target -> 3. Transport & place",
        perturbation_tasks={
            "none": "libero_spatial/0",
            "swap": "libero_spatial_swap/0",
            "object": "libero_spatial_object/0",
            "lan": "libero_spatial_lan/0",
        },
    ),
    "libero_long_tidy": TaskSpec(
        name="libero_long_tidy",
        backend="libero",
        ora_task="libero_10/0",
        description="LIBERO-10 (MuJoCo) 长程多步桌面操作任务（适合展示多阶段纠错恢复）。",
        cameras=["agentview", "robot0_eye_in_hand"],
        objects_summary="Multiple tabletop objects and containers (>=3 objects)",
        steps_summary="Multi-step pick, relocate, and place sequence with closed-loop verification",
        perturbation_tasks={
            "none": "libero_10/0",
            "swap": "libero_10_swap/0",
            "object": "libero_10_object/0",
            "lan": "libero_10_lan/0",
        },
    ),
    # RoboTwin 2.0 tabletop tasks
    "robotwin_basket": TaskSpec(
        name="robotwin_basket",
        backend="robotwin",
        ora_task="place_object_basket",
        description="RoboTwin 2.0 双臂桌面整理：识别目标物并放入指定篮子（支持 clean / randomized 扰动对比）。",
        cameras=["head_camera", "left_wrist_camera", "right_wrist_camera"],
        objects_summary="Target object, tabletop distractors, and target basket",
        steps_summary="1. Perceive scene -> 2. Plan obstacle-free grasp -> 3. Verify & place in basket",
        task_config="demo_randomized",
        perturbation_tasks={
            "none": "place_object_basket",
            "clean": "place_object_basket",
            "randomized": "place_object_basket",
        },
    ),
    "robotwin_stack_blocks": TaskSpec(
        name="robotwin_stack_blocks",
        backend="robotwin",
        ora_task="stack_blocks_three",
        description="RoboTwin 2.0 三色方块堆叠：至少 3 个彩色方块的多步顺序抓取与放置。",
        cameras=["head_camera", "left_wrist_camera", "right_wrist_camera"],
        objects_summary="3 colored blocks on tabletop",
        steps_summary="1. Identify target color block -> 2. Grasp & verify -> 3. Stack sequentially",
        task_config="demo_randomized",
        perturbation_tasks={
            "none": "stack_blocks_three",
            "clean": "stack_blocks_three",
            "randomized": "stack_blocks_three",
        },
    ),
}


def get_task_spec(name: str) -> TaskSpec:
    if name not in HOMEWORK_TASKS:
        valid = ", ".join(sorted(HOMEWORK_TASKS.keys()))
        raise KeyError(f"Unknown homework task '{name}'. Valid choices: {valid}")
    return HOMEWORK_TASKS[name]


def list_task_specs() -> List[TaskSpec]:
    return list(HOMEWORK_TASKS.values())
