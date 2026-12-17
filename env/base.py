"""Abstract tabletop environment interface shared by LIBERO and RoboTwin.

Strictly separates public sensory observations (RGB-D images, camera calibration,
and robot proprioception) from private simulator ground-truth state used only by
the benchmark evaluator (`check_stage`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class EnvConfig:
    backend: str = "libero"  # "libero" | "robotwin"
    suite: str = "libero_object"
    task_id: int = 0
    robotwin_task: str = "place_object_basket"
    robotwin_config: str = "demo_randomized"
    camera_size: int = 256
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    shuffle_objects: bool = True
    min_tabletop_objects: int = 3
    record_video: bool = False


@dataclass
class Observation:
    """Public robot & camera observation (contains NO simulator ground-truth object poses)."""

    global_rgb: np.ndarray              # (H, W, 3) uint8 upright
    global_depth_m: np.ndarray          # (H, W) float32 metric depth in meters, upright
    wrist_rgb: np.ndarray               # (H, W, 3) uint8 upright
    global_intrinsic: np.ndarray        # (3, 3) float64 camera intrinsic matrix K
    global_extrinsic: np.ndarray        # (4, 4) float64 camera-to-world matrix T_w_c
    eef_pos: np.ndarray                 # (3,) float64 robot end-effector world XYZ (proprioception)
    gripper_width: float                # robot gripper opening (proprioception)
    instruction: str = ""


class TabletopEnv(ABC):
    """Common interface for LIBERO (MuJoCo) and RoboTwin 2.0 tabletop tasks."""

    def __init__(self, config: EnvConfig):
        self.config = config
        self.recorded_frames: List[Tuple[np.ndarray, np.ndarray, str, str]] = []
        self._current_subtitle: str = ""
        self.env_step_count: int = 0

    def set_video_subtitle(self, subtitle: str) -> None:
        self._current_subtitle = subtitle

    @abstractmethod
    def reset(self, seed: int = 0) -> Observation:
        """Reset scene with randomized initial state for the given seed."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Return current public RGB-D camera observations and robot proprioception."""

    @abstractmethod
    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        """Execute one low-level OSC/IK control step."""

    @abstractmethod
    def check_stage(self) -> Tuple[bool, bool]:
        """Private benchmark evaluator: return (target_lifted, task_success)."""

    def get_private_layout_summary(self) -> Dict[str, Any]:
        """Private evaluator metadata only (never exposed in Observation)."""
        return {}

    @abstractmethod
    def close(self) -> None:
        """Release simulator resources."""

    def clear_recorded_frames(self) -> None:
        self.recorded_frames.clear()
        self._current_subtitle = ""
        self.env_step_count = 0
