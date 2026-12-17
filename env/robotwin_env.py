"""RoboTwin 2.0 pure RGB-D tabletop environment adapter."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .base import EnvConfig, Observation, TabletopEnv


class RoboTwinTabletopEnv(TabletopEnv):
    """Adapter for RoboTwin 2.0 tasks (GPU Linux machine with ROBOTWIN_ROOT set)."""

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

    def reset(self, seed: int = 0) -> Observation:
        self.clear_recorded_frames()
        self._task.setup_demo(now_ep_num=seed, seed=seed, is_test=True)
        return self.get_observation()

    def get_observation(self) -> Observation:
        raw = self._task.get_obs()
        obs_dict = raw.get("observation", raw)
        head = obs_dict["head_camera"]
        global_rgb = np.ascontiguousarray(head["rgb"])
        h, w = global_rgb.shape[:2]
        global_depth_m = np.ascontiguousarray(
            head.get("depth", np.ones((h, w), dtype=np.float32)), dtype=np.float32
        )
        wrist_rgb = np.ascontiguousarray(obs_dict.get("right_camera", head)["rgb"])
        K = np.array(head.get("intrinsic_cv", np.eye(3)), dtype=np.float64)
        T_w_c = np.array(head.get("cam2world_gl", np.eye(4)), dtype=np.float64)
        eef = np.array(raw.get("endpose", {}).get("right_endpose", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        obs = Observation(
            global_rgb=global_rgb,
            global_depth_m=global_depth_m,
            wrist_rgb=wrist_rgb,
            global_intrinsic=K,
            global_extrinsic=T_w_c,
            eef_pos=eef,
            gripper_width=0.08,
            instruction=f"RoboTwin task: {self.config.robotwin_task}",
        )
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), "robotwin", self._current_subtitle))
        return obs

    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        cur = self.get_observation().eef_pos
        target = cur + dpos * 0.03
        if hasattr(self._task, "move_to_pose"):
            self._task.move_to_pose(target, gripper=gripper)
            self.env_step_count += 1
        return self.get_observation()

    def check_stage(self) -> Tuple[bool, bool]:
        success = bool(self._task.check_success())
        return success, success

    def close(self) -> None:
        if hasattr(self._task, "close_env"):
            self._task.close_env()
