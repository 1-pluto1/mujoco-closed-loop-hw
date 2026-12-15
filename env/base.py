"""Abstract tabletop environment interface shared by LIBERO and RoboTwin."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class EnvConfig:
    backend: str = "libero"  # "libero" | "robotwin"
    suite: str = "libero_object"
    task_id: int = 0
    robotwin_task: str = "place_object_basket"
    robotwin_config: str = "demo_randomized"
    camera_size: int = 256
    # Controllable perturbations for robustness & recovery evaluation
    friction_scale: float = 1.0  # e.g., 0.4 for slippery surface stress test
    mass_scale: float = 1.0      # e.g., 1.8 for heavy object stress test
    init_xy_jitter_m: float = 0.0
    record_video: bool = False


@dataclass
class Observation:
    global_rgb: np.ndarray          # (H, W, 3) uint8, right-side up
    wrist_rgb: np.ndarray           # (H, W, 3) uint8, right-side up
    eef_pos: np.ndarray             # (3,) float64 world XYZ in meters
    gripper_width: float            # approximate gripper opening
    objects_pos: Dict[str, np.ndarray] = field(default_factory=dict)
    instruction: str = ""


class TabletopEnv(ABC):
    """Common interface for LIBERO (MuJoCo) and RoboTwin 2.0 tabletop tasks."""

    def __init__(self, config: EnvConfig):
        self.config = config
        self.recorded_frames: List[Tuple[np.ndarray, np.ndarray, str]] = []

    @abstractmethod
    def reset(self, seed: int = 0) -> Observation:
        """Reset scene with randomized initial state for the given seed."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Return current dual-camera RGB images and robot/object state."""

    @abstractmethod
    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        """Execute one low-level OSC/IK control step (dpos in [-1, 1]^3, gripper -1 open / +1 close)."""

    @abstractmethod
    def check_stage(self, target_body: Optional[str] = None) -> Tuple[bool, bool]:
        """Return (grasped_target, task_success)."""

    @abstractmethod
    def close(self) -> None:
        """Release simulator resources."""

    def clear_recorded_frames(self) -> None:
        self.recorded_frames.clear()
