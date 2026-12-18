"""LIBERO (MuJoCo / robosuite) pure RGB-D tabletop environment adapter."""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .base import EnvConfig, Observation, TabletopEnv

_NON_MOVABLE_BODY_KEYWORDS = ("robot", "gripper", "mount", "table", "floor", "basket")
_LIFT_THRESHOLD_M = 0.045
_MJNT_FREE = 0
_GOAL_PREDICATE_RE = re.compile(r"\(\s*(?:In|On)\s+([^\s()]+)\s+([^\s()]+)\s*\)")


def is_movable_object_body(name: Optional[str]) -> bool:
    """Return True if a MuJoCo body name corresponds to a movable tabletop object."""
    if not name or not name.endswith("_main"):
        return False
    return not any(skip in name for skip in _NON_MOVABLE_BODY_KEYWORDS)


def _extract_goal_block(bddl_text: str) -> str:
    """Extract the balanced `(:goal ...)` S-expression block, or '' if absent."""
    start = bddl_text.find("(:goal")
    if start < 0:
        return ""
    depth = 0
    for idx in range(start, len(bddl_text)):
        ch = bddl_text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return bddl_text[start : idx + 1]
    return bddl_text[start:]


def parse_bddl_target_objects(bddl_source: Union[str, Path]) -> List[str]:
    """Parse target `<obj>_main` body names from a LIBERO BDDL file path or text.

    Extracts `(In <target> ...)` and `(On <target> ...)` clauses inside `(:goal ...)`.
    Returns an empty list cleanly if parsing fails or no binary spatial target exists.
    """
    text = ""
    try:
        if isinstance(bddl_source, Path):
            if not bddl_source.is_file():
                return []
            text = bddl_source.read_text(encoding="utf-8")
        elif isinstance(bddl_source, str):
            if "(:goal" in bddl_source or "\n" in bddl_source:
                text = bddl_source
            else:
                p = Path(bddl_source)
                if not p.is_file():
                    return []
                text = p.read_text(encoding="utf-8")
        else:
            return []
    except OSError:
        return []

    goal_block = _extract_goal_block(text)
    if not goal_block:
        return []

    targets: List[str] = []
    seen = set()
    for match in _GOAL_PREDICATE_RE.finditer(goal_block):
        obj_name = match.group(1).strip()
        if not obj_name:
            continue
        body_name = obj_name if obj_name.endswith("_main") else f"{obj_name}_main"
        if body_name not in seen:
            seen.add(body_name)
            targets.append(body_name)
    return targets


def compose_yaw_quat(q_init: Sequence[float], yaw_rad: float) -> np.ndarray:
    """Compose a world-Z yaw rotation `[cos(yaw/2), 0, 0, sin(yaw/2)]` with `q_init` (w, x, y, z)."""
    w0, x0, y0, z0 = (float(q_init[0]), float(q_init[1]), float(q_init[2]), float(q_init[3]))
    half = 0.5 * float(yaw_rad)
    c = math.cos(half)
    s = math.sin(half)
    q = np.array(
        [
            c * w0 - s * z0,
            c * x0 - s * y0,
            c * y0 + s * x0,
            c * z0 + s * w0,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        return np.array([c, 0.0, 0.0, s], dtype=np.float64)
    return q / norm


def compute_shuffled_slots(
    slot_xys: Sequence[Tuple[float, float]],
    seed: int,
    basket_xy: Optional[Tuple[float, float]] = None,
    jitter_m: float = 0.015,
    min_pair_dist_m: float = 0.095,
    min_basket_dist_m: float = 0.14,
    max_jitter_attempts: int = 32,
) -> Tuple[List[Tuple[float, float]], List[float]]:
    """Deterministically permute tabletop XY slots with collision-free jitter and yaw angles.

    Uses `np.random.default_rng(seed + 10007)` and validates each jittered slot against
    already-placed objects, unplaced remaining base slots, and basket clearance so that
    valid input slot layouts remain guaranteed collision-free.
    """
    n = len(slot_xys)
    if n == 0:
        return [], []

    rng = np.random.default_rng(int(seed) + 10007)
    perm = rng.permutation(n)
    yaws = [float(rng.uniform(-np.pi, np.pi)) for _ in range(n)]
    placed: List[Tuple[float, float]] = []

    def _is_valid(cx: float, cy: float, idx: int) -> bool:
        if basket_xy is not None:
            if math.hypot(cx - basket_xy[0], cy - basket_xy[1]) < min_basket_dist_m:
                return False
        for j in range(idx):
            if math.hypot(cx - placed[j][0], cy - placed[j][1]) < min_pair_dist_m:
                return False
        for k in range(idx + 1, n):
            sx, sy = slot_xys[perm[k]]
            if math.hypot(cx - sx, cy - sy) < min_pair_dist_m:
                return False
        return True

    for i in range(n):
        bx = float(slot_xys[perm[i]][0])
        by = float(slot_xys[perm[i]][1])
        chosen: Optional[Tuple[float, float]] = None
        for _ in range(max_jitter_attempts):
            dx = float(rng.uniform(-jitter_m, jitter_m))
            dy = float(rng.uniform(-jitter_m, jitter_m))
            cx, cy = bx + dx, by + dy
            if _is_valid(cx, cy, i):
                chosen = (cx, cy)
                break
        if chosen is None:
            chosen = (bx, by)
        placed.append(chosen)

    return placed, yaws


def _ensure_libero_on_path() -> Path:
    """Locate LIBERO package root (explicit LIBERO_ROOT takes priority over installed packages)."""
    # 1. Explicit LIBERO_ROOT takes highest priority when set
    env_root = os.environ.get("LIBERO_ROOT")
    if env_root:
        c = Path(env_root).expanduser().resolve()
        if (c / "libero" / "libero").is_dir():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return c
        raise RuntimeError(
            f"LIBERO_ROOT={env_root!r} does not contain 'libero/libero'. "
            "Point LIBERO_ROOT to a valid LIBERO checkout or unset it to use an installed package."
        )

    # 2. Already installed in the active Python environment (e.g. `pip install -e ./LIBERO`)
    spec = importlib.util.find_spec("libero")
    if spec is not None and spec.submodule_search_locations:
        pkg_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
        for cand in (pkg_dir.parent, pkg_dir):
            if (cand / "libero" / "libero").is_dir() or (cand / "libero" / "bddl_files").is_dir():
                return cand

    # 3. Common local checkout locations
    repo_root = Path(__file__).resolve().parents[1]
    candidates: List[Path] = [
        repo_root / "third_party" / "LIBERO",
        Path.home() / "LIBERO",
    ]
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
        "Could not locate LIBERO. Install LIBERO (`pip install -e /path/to/LIBERO --no-deps`) "
        "or export LIBERO_ROOT=/path/to/LIBERO."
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
        bddl_root = self.libero_root / "libero" / "libero" / "bddl_files"
        if not bddl_root.is_dir():
            try:
                from libero.libero import get_libero_path

                bddl_root = Path(get_libero_path("bddl_files"))
            except Exception:
                pass
        bddl_path = bddl_root / self.task.problem_folder / self.task.bddl_file
        self._bddl_path = bddl_path
        self._target_bodies: List[str] = parse_bddl_target_objects(bddl_path)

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
        self._init_layout_summary: Dict[str, Any] = {}
        self._base_friction: Optional[np.ndarray] = None
        self._base_mass: Optional[np.ndarray] = None
        self._base_inertia: Optional[np.ndarray] = None
        self._perturbed_model_id: Optional[int] = None
        self._cached_K: Optional[np.ndarray] = None
        self._cached_T_w_c: Optional[np.ndarray] = None

    def _private_object_z(self) -> Dict[str, float]:
        """Private evaluator helper only (never exposed to the policy)."""
        sim = self._env.env.sim
        zmap: Dict[str, float] = {}
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i)
            if not is_movable_object_body(name):
                continue
            zmap[name] = float(sim.data.body_xpos[i][2])
        return zmap

    def _find_basket_xy(self) -> Optional[Tuple[float, float]]:
        sim = self._env.env.sim
        fallback_xy: Optional[Tuple[float, float]] = None
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i) or ""
            if "basket" not in name:
                continue
            xy = (float(sim.data.body_xpos[i][0]), float(sim.data.body_xpos[i][1]))
            if name.endswith("_main"):
                return xy
            if fallback_xy is None:
                fallback_xy = xy
        return fallback_xy

    def _collect_movable_free_joints(self) -> List[Tuple[int, str, int, int]]:
        """Return `(body_id, body_name, qpos_adr, dof_adr)` for movable tabletop bodies."""
        sim = self._env.env.sim
        movable: List[Tuple[int, str, int, int]] = []
        nq = len(sim.data.qpos)
        for body_id in range(sim.model.nbody):
            name = sim.model.body_id2name(body_id)
            if not is_movable_object_body(name):
                continue
            jnt_adr = int(sim.model.body_jntadr[body_id])
            jnt_num = int(sim.model.body_jntnum[body_id])
            if jnt_adr < 0 or jnt_num < 1:
                continue
            if int(sim.model.jnt_type[jnt_adr]) != _MJNT_FREE:
                continue
            qpos_adr = int(sim.model.jnt_qposadr[jnt_adr])
            if qpos_adr + 7 > nq:
                continue
            dof_adr = int(sim.model.jnt_dofadr[jnt_adr])
            movable.append((body_id, str(name), qpos_adr, dof_adr))
        return movable

    def _shuffle_tabletop_objects(self, seed: int) -> bool:
        """Permute movable objects across tabletop slots with safe jitter & Z-yaw."""
        if not self.config.shuffle_objects:
            return False
        sim = self._env.env.sim
        sim.forward()
        movable = self._collect_movable_free_joints()
        if len(movable) < 2:
            return False

        basket_xy = self._find_basket_xy()
        slot_xys = [
            (float(sim.data.qpos[qpos_adr]), float(sim.data.qpos[qpos_adr + 1]))
            for _, _, qpos_adr, _ in movable
        ]
        new_xys, yaws = compute_shuffled_slots(slot_xys, seed=seed, basket_xy=basket_xy)

        nvel = len(sim.data.qvel)
        for (_, _, qpos_adr, dof_adr), (nx, ny), yaw in zip(movable, new_xys, yaws):
            # Keep each object's own resting Z so tall/short objects sit cleanly on the table.
            sim.data.qpos[qpos_adr] = nx
            sim.data.qpos[qpos_adr + 1] = ny
            q_init = sim.data.qpos[qpos_adr + 3 : qpos_adr + 7]
            sim.data.qpos[qpos_adr + 3 : qpos_adr + 7] = compose_yaw_quat(q_init, yaw)
            if dof_adr >= 0 and dof_adr + 6 <= nvel:
                sim.data.qvel[dof_adr : dof_adr + 6] = 0.0

        sim.forward()
        return True

    def _validate_scene_object_count(self) -> None:
        """Enforce >=3 free-joint movable objects, a matched target, and >=1 distractor."""
        min_objs = int(getattr(self.config, "min_tabletop_objects", 3))
        if min_objs <= 0:
            return
        # Prefer exact free-joint movable bodies from MuJoCo sim so fixed fixtures never count.
        env_obj = getattr(self, "_env", None)
        sim = getattr(getattr(env_obj, "env", None), "sim", None)
        if sim is not None and hasattr(getattr(sim, "model", None), "body_jntadr"):
            movable_names = {name for _, name, _, _ in self._collect_movable_free_joints()}
        else:
            movable_names = set(self._initial_obj_z.keys())

        if len(movable_names) < min_objs:
            raise ValueError(
                f"Scene has only {len(movable_names)} movable tabletop objects "
                f"({sorted(movable_names)}), fewer than required min_tabletop_objects={min_objs}."
            )
        if not self._target_bodies:
            raise ValueError(
                "Could not resolve target object(s) from task BDDL; refusing to run rubric evaluation without a verified target."
            )
        matched_targets = movable_names & set(self._target_bodies)
        if not matched_targets:
            raise ValueError(
                f"Parsed target_bodies={self._target_bodies} do not match any movable tabletop object "
                f"in scene ({sorted(movable_names)})."
            )
        if min_objs >= 3:
            distractors = movable_names - matched_targets
            if not distractors:
                raise ValueError(
                    f"Scene has no distractor objects outside matched targets={sorted(matched_targets)}."
                )

    def _record_private_layout_summary(self, shuffled: bool) -> None:
        sim = self._env.env.sim
        movable_names = list(self._initial_obj_z.keys())
        target_body = self._target_bodies[0] if self._target_bodies else ""

        target_xy: Optional[List[float]] = None
        if target_body:
            for i in range(sim.model.nbody):
                if sim.model.body_id2name(i) == target_body:
                    target_xy = [
                        round(float(sim.data.body_xpos[i][0]), 4),
                        round(float(sim.data.body_xpos[i][1]), 4),
                    ]
                    break

        basket_xy_tuple = self._find_basket_xy()
        basket_xy = (
            [round(basket_xy_tuple[0], 4), round(basket_xy_tuple[1], 4)]
            if basket_xy_tuple is not None
            else None
        )
        matched_targets = sum(1 for t in self._target_bodies if t in self._initial_obj_z)
        self._init_layout_summary = {
            "target_body": target_body,
            "num_movable_objects": len(movable_names),
            "distractor_count": max(0, len(movable_names) - matched_targets),
            "shuffled": bool(shuffled),
            "target_init_xy": target_xy,
            "basket_init_xy": basket_xy,
        }

    def get_private_layout_summary(self) -> Dict[str, Any]:
        """Return compact private layout metadata for evaluator logging ONLY."""
        if not self._init_layout_summary:
            target_body = self._target_bodies[0] if self._target_bodies else ""
            return {
                "target_body": target_body,
                "num_movable_objects": 0,
                "distractor_count": 0,
                "shuffled": False,
                "target_init_xy": None,
                "basket_init_xy": None,
            }
        return dict(self._init_layout_summary)

    def _apply_physics_perturbations(self) -> None:
        sim = self._env.env.sim
        model_id = id(sim.model)
        if (
            self._perturbed_model_id != model_id
            or self._base_friction is None
            or self._base_friction.shape != sim.model.geom_friction.shape
            or self._base_mass is None
            or self._base_mass.shape != sim.model.body_mass.shape
        ):
            self._base_friction = sim.model.geom_friction.copy()
            self._base_mass = sim.model.body_mass.copy()
            self._base_inertia = (
                sim.model.body_inertia.copy() if hasattr(sim.model, "body_inertia") else None
            )
            self._perturbed_model_id = model_id

        sim.model.geom_friction[:] = self._base_friction
        sim.model.body_mass[:] = self._base_mass
        if self._base_inertia is not None and hasattr(sim.model, "body_inertia"):
            sim.model.body_inertia[:] = self._base_inertia

        if abs(self.config.friction_scale - 1.0) > 1e-6:
            sim.model.geom_friction[:, 0] *= float(self.config.friction_scale)

        if abs(self.config.mass_scale - 1.0) > 1e-6:
            scale = float(self.config.mass_scale)
            for i in range(sim.model.nbody):
                name = sim.model.body_id2name(i) or ""
                if is_movable_object_body(name):
                    sim.model.body_mass[i] *= scale
                    if hasattr(sim.model, "body_inertia"):
                        sim.model.body_inertia[i] *= scale

        sim.forward()

    def _refresh_camera_calibration(self) -> Tuple[np.ndarray, np.ndarray]:
        sim = self._env.env.sim
        h = w = self.config.camera_size
        self._cached_K = np.array(self._get_K(sim, "agentview", h, w), dtype=np.float64)
        self._cached_T_w_c = np.array(self._get_T(sim, "agentview"), dtype=np.float64)
        return self._cached_K, self._cached_T_w_c

    def _wrap_obs(
        self,
        raw_obs: dict,
        include_rgb: bool = True,
        include_depth: bool = True,
    ) -> Observation:
        sim = self._env.env.sim
        if self._cached_K is None or self._cached_T_w_c is None:
            K, T_w_c = self._refresh_camera_calibration()
        else:
            K, T_w_c = self._cached_K, self._cached_T_w_c

        if include_rgb:
            # MuJoCo OpenGL row 0 is at the bottom; vertical flip [::-1, :] matches robosuite K & T_w_c exactly.
            global_rgb = np.ascontiguousarray(raw_obs["agentview_image"][::-1, :])
            wrist_rgb = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, :])
        else:
            global_rgb = np.empty((0, 0, 3), dtype=np.uint8)
            wrist_rgb = np.empty((0, 0, 3), dtype=np.uint8)

        if include_depth:
            depth_raw = self._get_real_depth(sim, raw_obs["agentview_depth"])[:, :, 0]
            global_depth_m = np.ascontiguousarray(depth_raw[::-1, :], dtype=np.float32)
        else:
            global_depth_m = np.empty((0, 0), dtype=np.float32)

        eef_pos = np.array(raw_obs["robot0_eef_pos"], dtype=np.float64)
        gq = np.array(raw_obs["robot0_gripper_qpos"], dtype=np.float64)
        gripper_width = float(np.sum(np.abs(gq)))

        return Observation(
            global_rgb=global_rgb,
            global_depth_m=global_depth_m,
            wrist_rgb=wrist_rgb,
            global_intrinsic=K.copy(),
            global_extrinsic=T_w_c.copy(),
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
        shuffled = self._shuffle_tabletop_objects(seed)

        noop = np.zeros(7, dtype=np.float64)
        noop[-1] = -1.0
        for _ in range(10):
            raw_obs, _, done, _ = self._env.step(noop)
            if done:
                self._done = True
                break

        self._last_raw_obs = raw_obs
        self._refresh_camera_calibration()
        self._initial_obj_z = self._private_object_z()
        self._validate_scene_object_count()
        self._record_private_layout_summary(shuffled=shuffled)
        obs = self._wrap_obs(raw_obs, include_rgb=True, include_depth=True)
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), "reset", self._current_subtitle))
        return obs

    def get_observation(self) -> Observation:
        if self._last_raw_obs is None:
            return self.reset(0)
        return self._wrap_obs(self._last_raw_obs, include_rgb=True, include_depth=True)

    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        if self._done:
            return self.get_observation()
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(dpos, -1.0, 1.0)
        action[6] = float(np.clip(gripper, -1.0, 1.0))
        raw_obs, _, done, _ = self._env.step(action)
        self.env_step_count += 1
        self._done = bool(done)
        self._last_raw_obs = raw_obs
        # Defer expensive depth map & unnecessary RGB flips until get_observation() is called.
        need_rgb = bool(self.config.record_video)
        obs = self._wrap_obs(raw_obs, include_rgb=need_rgb, include_depth=False)
        if need_rgb:
            self.recorded_frames.append((obs.global_rgb.copy(), obs.wrist_rgb.copy(), label, self._current_subtitle))
        return obs

    def check_stage(self) -> Tuple[bool, bool]:
        success = bool(self._env.check_success())
        lifted = success
        if not lifted and self._target_bodies:
            cur_z = self._private_object_z()
            for name in self._target_bodies:
                if name in self._initial_obj_z and name in cur_z:
                    if (cur_z[name] - self._initial_obj_z[name]) > _LIFT_THRESHOLD_M:
                        lifted = True
                        break
        return lifted, success

    def close(self) -> None:
        self._env.close()
