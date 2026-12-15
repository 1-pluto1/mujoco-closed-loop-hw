"""RoboTwin 2.0 tabletop environment adapter implementing the shared TabletopEnv interface.

Requires a GPU Linux workstation with RoboTwin 2.0 installed and ROBOTWIN_ROOT set.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .base import EnvConfig, Observation, TabletopEnv


class RoboTwinTabletopEnv(TabletopEnv):
    """Adapter for RoboTwin 2.0 tasks (e.g., place_object_basket, stack_blocks_three)."""

    def __init__(self, config: EnvConfig):
        super().__init__(config)
        robotwin_root = os.environ.get("ROBOTWIN_ROOT")
        if not robotwin_root or not Path(robotwin_root).is_dir():
            raise RuntimeError(
                "RoboTwin backend requires ROBOTWIN_ROOT=/path/to/RoboTwin on a GPU machine. "
                "For CPU or pure MuJoCo evaluation, use --backend libero."
            )
        if robotwin_root not in sys.path:
            sys.path.insert(0, robotwin_root)

        mod = importlib.import_module(f"envs.{config.robotwin_task}")
        cls = getattr(mod, config.robotwin_task)
        self._task = cls()
        self._obs_cache: Optional[Observation] = None

    def reset(self, seed: int = 0) -> Observation:
        self.clear_recorded_frames()
        self._task.setup_demo(now_ep_num=seed, seed=seed, is_test=True)
        return self.get_observation()

    def get_observation(self) -> Observation:
        raw = self._task.get_obs()
        obs_dict = raw.get("observation", raw)
        global_rgb = np.ascontiguousarray(obs_dict["head_camera"]["rgb"])
        wrist_rgb = np.ascontiguousarray(obs_dict.get("right_camera", obs_dict["head_camera"])["rgb"])
        eef = np.array(raw.get("endpose", {}).get("right_endpose", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        obs = Observation(
            global_rgb=global_rgb,
            wrist_rgb=wrist_rgb,
            eef_pos=eef,
            gripper_width=0.08,
            objects_pos={},
            instruction=f"RoboTwin task: {self.config.robotwin_task}",
        )
        self._obs_cache = obs
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), "robotwin"))
        return obs

    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        # Delegate low-level pose delta to RoboTwin's arm controller
        cur = self.get_observation().eef_pos
        target = cur + dpos * 0.03
        if hasattr(self._task, "move_to_pose"):
            self._task.move_to_pose(target, gripper=gripper)
        return self.get_observation()

    def check_stage(self, target_body: Optional[str] = None) -> Tuple[bool, bool]:
        success = bool(self._task.check_success())
        return success, success

    def close(self) -> None:
        if hasattr(self._task, "close_env"):
            self._task.close_env()
