"""Low-level OSC_POSE / IK motion primitives for tabletop pick-and-place."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from env.base import Observation, TabletopEnv


class MotionPrimitives:
    """Reusable robot manipulation primitives built on top of TabletopEnv.step_osc."""

    def __init__(self, env: TabletopEnv, kp: float = 6.0):
        self.env = env
        self.kp = kp

    def move_to(
        self,
        target_xyz: np.ndarray,
        gripper: float = -1.0,
        max_steps: int = 80,
        tol: float = 0.012,
        label: str = "move_to",
    ) -> Observation:
        target = np.asarray(target_xyz, dtype=np.float64)
        obs = self.env.get_observation()
        for _ in range(max_steps):
            err = target - obs.eef_pos
            if float(np.linalg.norm(err)) < tol:
                break
            dpos = np.clip(err * self.kp, -1.0, 1.0)
            obs = self.env.step_osc(dpos, gripper=gripper, label=label)
        return obs

    def hold_gripper(self, gripper: float, steps: int = 18, label: str = "gripper") -> Observation:
        obs = self.env.get_observation()
        zero = np.zeros(3, dtype=np.float64)
        for _ in range(steps):
            obs = self.env.step_osc(zero, gripper=gripper, label=label)
        return obs

    def move_above_avoiding_obstacles(
        self,
        target_xy: np.ndarray,
        clearance_z: float,
        gripper: float = -1.0,
        label: str = "avoid_move",
    ) -> Observation:
        """Lift to safe clearance height before traversing horizontally over distractors."""
        obs = self.env.get_observation()
        safe_z = max(clearance_z, float(obs.eef_pos[2]))
        if obs.eef_pos[2] < safe_z - 0.015:
            obs = self.move_to(
                np.array([obs.eef_pos[0], obs.eef_pos[1], safe_z]),
                gripper=gripper,
                max_steps=50,
                label=f"{label}_lift",
            )
        obs = self.move_to(
            np.array([float(target_xy[0]), float(target_xy[1]), safe_z]),
            gripper=gripper,
            max_steps=90,
            label=f"{label}_traverse",
        )
        return obs

    def approach_grasp_and_lift(
        self,
        target_xyz: np.ndarray,
        offset_xy: Optional[np.ndarray] = None,
        clearance_z: float = 0.28,
        grasp_z_offset: float = 0.015,
        label_prefix: str = "grasp",
    ) -> Observation:
        """Approach above target, descend (with optional XY perturbation), close gripper, and lift."""
        dx, dy = (float(offset_xy[0]), float(offset_xy[1])) if offset_xy is not None else (0.0, 0.0)
        grasp_xy = np.array([float(target_xyz[0]) + dx, float(target_xyz[1]) + dy], dtype=np.float64)
        grasp_z = float(target_xyz[2]) + grasp_z_offset

        # 1. Open gripper & traverse at obstacle-clearing height
        self.hold_gripper(-1.0, steps=8, label=f"{label_prefix}_open")
        self.move_above_avoiding_obstacles(grasp_xy, clearance_z=clearance_z, gripper=-1.0, label=f"{label_prefix}_hover")

        # 2. Descend to grasp pose
        self.move_to(
            np.array([grasp_xy[0], grasp_xy[1], grasp_z]),
            gripper=-1.0,
            max_steps=80,
            tol=0.01,
            label=f"{label_prefix}_descend",
        )

        # 3. Close gripper firmly
        self.hold_gripper(1.0, steps=22, label=f"{label_prefix}_close")

        # 4. Lift to inspect grasp visually
        obs = self.move_to(
            np.array([grasp_xy[0], grasp_xy[1], clearance_z]),
            gripper=1.0,
            max_steps=70,
            tol=0.015,
            label=f"{label_prefix}_lift",
        )
        return obs

    def transport_and_place(
        self,
        goal_xyz: np.ndarray,
        clearance_z: float = 0.30,
        release_z_offset: float = 0.10,
        release_hold_steps: int = 18,
        label_prefix: str = "place",
    ) -> Observation:
        """Carry held object over distractors to goal container, descend, release, and retreat."""
        goal_xy = np.array([float(goal_xyz[0]), float(goal_xyz[1])], dtype=np.float64)
        self.move_above_avoiding_obstacles(goal_xy, clearance_z=clearance_z, gripper=1.0, label=f"{label_prefix}_carry")
        self.move_to(
            np.array([goal_xy[0], goal_xy[1], float(goal_xyz[2]) + release_z_offset]),
            gripper=1.0,
            max_steps=70,
            tol=0.015,
            label=f"{label_prefix}_lower",
        )
        self.hold_gripper(-1.0, steps=int(release_hold_steps), label=f"{label_prefix}_release")
        obs = self.move_to(
            np.array([goal_xy[0], goal_xy[1], clearance_z]),
            gripper=-1.0,
            max_steps=50,
            tol=0.02,
            label=f"{label_prefix}_retreat",
        )
        return obs

    def release_and_reset_pose(self, clearance_z: float = 0.30) -> Observation:
        """Recovery primitive: open gripper and lift cleanly above the table."""
        self.hold_gripper(-1.0, steps=12, label="recovery_open")
        obs = self.env.get_observation()
        safe_z = max(float(clearance_z), float(obs.eef_pos[2]))
        return self.move_to(
            np.array([obs.eef_pos[0], obs.eef_pos[1], safe_z]),
            gripper=-1.0,
            max_steps=50,
            tol=0.02,
            label="recovery_lift",
        )
