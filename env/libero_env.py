"""LIBERO (MuJoCo / robosuite) pure RGB-D tabletop environment adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base import EnvConfig, Observation, TabletopEnv


def _ensure_libero_on_path() -> Path:
    candidates: List[Path] = []
    if os.environ.get("LIBERO_ROOT"):
        candidates.append(Path(os.environ["LIBERO_ROOT"]))
    ora_sources = Path.home() / ".local" / "share" / "ora" / "sources"
    if ora_sources.exists():
        for p in sorted(ora_sources.glob("LIBERO-PRO-*")):
            if p.is_dir():
                candidates.append(p)
    for c in candidates:
        if (c / "libero" / "libero").is_dir():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return c
    raise RuntimeError(
        "Could not locate LIBERO source root. Set LIBERO_ROOT=/path/to/LIBERO "
        "or install LIBERO into ~/.local/share/ora/sources/LIBERO-PRO-*."
    )


class LiberoTabletopEnv(TabletopEnv):
    """Pure MuJoCo LIBERO environment exposing only public RGB-D images & robot proprioception."""

    def __init__(self, config: EnvConfig):
        super().__init__(config)
        self.libero_root = _ensure_libero_on_path()

        import torch
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
            get_real_depth_map,
        )

        self._get_K = get_camera_intrinsic_matrix
        self._get_T = get_camera_extrinsic_matrix
        self._get_real_depth = get_real_depth_map

        bdict = benchmark.get_benchmark_dict()
        if config.suite not in bdict:
            raise KeyError(f"Unknown LIBERO suite '{config.suite}'. Available: {sorted(bdict.keys())}")
        self.suite = bdict[config.suite]()
        self.task = self.suite.get_task(config.task_id)

        _orig_torch_load = torch.load
        try:
            torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})
            self.init_states = self.suite.get_task_init_states(config.task_id)
        finally:
            torch.load = _orig_torch_load

        self.instruction = str(self.task.language)
        bddl_path = (
            self.libero_root
            / "libero"
            / "libero"
            / "bddl_files"
            / self.task.problem_folder
            / self.task.bddl_file
        )
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=config.camera_size,
            camera_widths=config.camera_size,
            camera_depths=True,
            horizon=2500,
        )
        self._last_raw_obs: Optional[dict] = None
        self._done: bool = False
        self._initial_obj_z: Dict[str, float] = {}
        self._base_friction: Optional[np.ndarray] = None
        self._base_mass: Optional[np.ndarray] = None

    def _private_object_z(self) -> Dict[str, float]:
        """Private evaluator helper only (never exposed to the policy)."""
        sim = self._env.env.sim
        zmap: Dict[str, float] = {}
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i)
            if not name or not name.endswith("_main"):
                continue
            if any(skip in name for skip in ("robot", "gripper", "mount", "table", "floor", "basket")):
                continue
            zmap[name] = float(sim.data.body_xpos[i][2])
        return zmap

    def _apply_physics_perturbations(self) -> None:
        sim = self._env.env.sim
        if self._base_friction is None:
            self._base_friction = sim.model.geom_friction.copy()
        if self._base_mass is None:
            self._base_mass = sim.model.body_mass.copy()

        sim.model.geom_friction[:] = self._base_friction
        sim.model.body_mass[:] = self._base_mass

        if abs(self.config.friction_scale - 1.0) > 1e-6:
            sim.model.geom_friction[:, 0] *= float(self.config.friction_scale)

        if abs(self.config.mass_scale - 1.0) > 1e-6:
            for i in range(sim.model.nbody):
                name = sim.model.body_id2name(i) or ""
                if name.endswith("_main") and not any(k in name for k in ("robot", "table", "basket")):
                    sim.model.body_mass[i] *= float(self.config.mass_scale)

        sim.forward()

    def _wrap_obs(self, raw_obs: dict) -> Observation:
        sim = self._env.env.sim
        h = w = self.config.camera_size
        # MuJoCo OpenGL row 0 is at the bottom; vertical flip [::-1, :] matches robosuite K & T_w_c exactly.
        global_rgb = np.ascontiguousarray(raw_obs["agentview_image"][::-1, :])
        wrist_rgb = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, :])
        depth_raw = self._get_real_depth(sim, raw_obs["agentview_depth"])[:, :, 0]
        global_depth_m = np.ascontiguousarray(depth_raw[::-1, :], dtype=np.float32)

        K = np.array(self._get_K(sim, "agentview", h, w), dtype=np.float64)
        T_w_c = np.array(self._get_T(sim, "agentview"), dtype=np.float64)
        eef_pos = np.array(raw_obs["robot0_eef_pos"], dtype=np.float64)
        gq = np.array(raw_obs["robot0_gripper_qpos"], dtype=np.float64)
        gripper_width = float(np.sum(np.abs(gq)))

        return Observation(
            global_rgb=global_rgb,
            global_depth_m=global_depth_m,
            wrist_rgb=wrist_rgb,
            global_intrinsic=K,
            global_extrinsic=T_w_c,
            eef_pos=eef_pos,
            gripper_width=gripper_width,
            instruction=self.instruction,
        )

    def reset(self, seed: int = 0) -> Observation:
        self.clear_recorded_frames()
        self._done = False
        self._env.seed(seed)
        self._env.reset()
        init_idx = seed % len(self.init_states)
        raw_obs = self._env.set_init_state(self.init_states[init_idx])
        self._apply_physics_perturbations()

        noop = np.zeros(7, dtype=np.float64)
        noop[-1] = -1.0
        for _ in range(10):
            raw_obs, _, done, _ = self._env.step(noop)
            if done:
                self._done = True
                break

        self._last_raw_obs = raw_obs
        self._initial_obj_z = self._private_object_z()
        obs = self._wrap_obs(raw_obs)
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), "reset", self._current_subtitle))
        return obs

    def get_observation(self) -> Observation:
        if self._last_raw_obs is None:
            return self.reset(0)
        return self._wrap_obs(self._last_raw_obs)

    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        if self._done:
            return self.get_observation()
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(dpos, -1.0, 1.0)
        action[6] = float(np.clip(gripper, -1.0, 1.0))
        raw_obs, _, done, _ = self._env.step(action)
        self._done = bool(done)
        self._last_raw_obs = raw_obs
        obs = self._wrap_obs(raw_obs)
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), label, self._current_subtitle))
        return obs

    def check_stage(self) -> Tuple[bool, bool]:
        success = bool(self._env.check_success())
        lifted = success
        if not lifted:
            cur_z = self._private_object_z()
            for name, z0 in self._initial_obj_z.items():
                if name in cur_z and (cur_z[name] - z0) > 0.045:
                    lifted = True
                    break
        return lifted, success

    def close(self) -> None:
        self._env.close()
