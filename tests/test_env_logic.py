"""Lightweight CPU-only unit tests for env/base.py, env/libero_env.py, and env/robotwin_env.py.

Does NOT launch MuJoCo or LIBERO simulator rollouts.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.base import EnvConfig, Observation, TabletopEnv
from env.libero_env import (
    LiberoTabletopEnv,
    compose_yaw_quat,
    compute_shuffled_slots,
    is_movable_object_body,
    parse_bddl_target_objects,
)
from env.robotwin_env import RoboTwinTabletopEnv

# Standard 6 movable-object slot centers + basket center from LIBERO-Object BDDL tasks.
LIBERO_OBJECT_SLOTS: List[tuple[float, float]] = [
    (-0.12, -0.24),
    (0.05, -0.10),
    (-0.15, 0.06),
    (0.10, -0.20),
    (0.15, 0.03),
    (-0.20, -0.08),
]
LIBERO_BASKET_XY = (0.00, 0.26)


def _find_libero_object_bddl_dir() -> Path | None:
    import importlib.util
    import os

    candidates: List[Path] = []
    if os.environ.get("LIBERO_ROOT"):
        candidates.append(Path(os.environ["LIBERO_ROOT"]).expanduser())
    candidates.append(REPO_ROOT / "third_party" / "LIBERO")
    spec = importlib.util.find_spec("libero")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc)
            candidates.append(p.parent)
            candidates.append(p)
    ora_sources = Path.home() / ".local" / "share" / "ora" / "sources"
    if ora_sources.exists():
        candidates.extend(sorted(ora_sources.glob("LIBERO-PRO-*")))

    for root in candidates:
        for rel in (
            Path("libero") / "libero" / "bddl_files" / "libero_object",
            Path("libero") / "bddl_files" / "libero_object",
            Path("bddl_files") / "libero_object",
        ):
            bddl_dir = root / rel
            if bddl_dir.is_dir():
                return bddl_dir
    return None


class _FakeModel:
    def __init__(self, body_names: List[str], free_bodies: set[str], ngeom: int = 4):
        self._body_names = body_names
        self.nbody = len(body_names)
        self.body_jntadr = np.full(self.nbody, -1, dtype=np.int32)
        self.body_jntnum = np.zeros(self.nbody, dtype=np.int32)

        jnt_types = []
        jnt_qposadr = []
        jnt_dofadr = []
        qpos_cursor = 0
        dof_cursor = 0
        for bid, bname in enumerate(body_names):
            if bname in free_bodies:
                jidx = len(jnt_types)
                self.body_jntadr[bid] = jidx
                self.body_jntnum[bid] = 1
                jnt_types.append(0)  # mjJNT_FREE
                jnt_qposadr.append(qpos_cursor)
                jnt_dofadr.append(dof_cursor)
                qpos_cursor += 7
                dof_cursor += 6

        self.njnt = len(jnt_types)
        self.nq = qpos_cursor
        self.nv = dof_cursor
        self.jnt_type = np.array(jnt_types, dtype=np.int32)
        self.jnt_qposadr = np.array(jnt_qposadr, dtype=np.int32)
        self.jnt_dofadr = np.array(jnt_dofadr, dtype=np.int32)
        self.geom_friction = np.tile(np.array([1.0, 0.005, 0.0001], dtype=np.float64), (ngeom, 1))
        self.body_mass = np.ones(self.nbody, dtype=np.float64) * 0.5
        self.body_inertia = np.ones((self.nbody, 3), dtype=np.float64) * 0.01

    def body_id2name(self, idx: int) -> str:
        return self._body_names[idx]


class _FakeData:
    def __init__(self, model: _FakeModel):
        self.qpos = np.zeros(model.nq, dtype=np.float64)
        self.qvel = np.zeros(model.nv, dtype=np.float64)
        self.body_xpos = np.zeros((model.nbody, 3), dtype=np.float64)


class _FakeSim:
    def __init__(self, body_names: List[str], free_bodies: set[str]):
        self.model = _FakeModel(body_names, free_bodies)
        self.data = _FakeData(self.model)
        self.forward_calls = 0

    def forward(self) -> None:
        self.forward_calls += 1
        for bid in range(self.model.nbody):
            jidx = int(self.model.body_jntadr[bid])
            if jidx >= 0:
                qadr = int(self.model.jnt_qposadr[jidx])
                self.data.body_xpos[bid] = self.data.qpos[qadr : qadr + 3]


def _make_stub_libero_env(
    config: EnvConfig | None = None,
    target_bodies: List[str] | None = None,
) -> LiberoTabletopEnv:
    env = LiberoTabletopEnv.__new__(LiberoTabletopEnv)
    TabletopEnv.__init__(env, config or EnvConfig())
    env._target_bodies = list(target_bodies) if target_bodies is not None else ["alphabet_soup_1_main"]
    env._initial_obj_z = {}
    env._init_layout_summary = {}
    env._base_friction = None
    env._base_mass = None
    env._base_inertia = None
    env._perturbed_model_id = None
    env._last_raw_obs = None
    env._done = False
    return env


# ---------------------------------------------------------------------------
# 1. Base contract & zero-GT leakage
# ---------------------------------------------------------------------------


def test_env_config_defaults_and_base_interface() -> None:
    cfg = EnvConfig()
    assert cfg.task_id == 0
    assert cfg.shuffle_objects is True
    assert cfg.friction_scale == 1.0
    assert cfg.mass_scale == 1.0

    class _DummyEnv(TabletopEnv):
        def reset(self, seed: int = 0) -> Observation:
            raise NotImplementedError

        def get_observation(self) -> Observation:
            raise NotImplementedError

        def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
            raise NotImplementedError

        def check_stage(self) -> tuple[bool, bool]:
            return False, False

        def close(self) -> None:
            pass

    dummy = _DummyEnv(cfg)
    assert dummy.get_private_layout_summary() == {}
    assert issubclass(RoboTwinTabletopEnv, TabletopEnv)
    assert hasattr(RoboTwinTabletopEnv, "get_private_layout_summary")


def test_observation_has_zero_ground_truth_pose_fields() -> None:
    field_names = {f.name for f in dataclasses.fields(Observation)}
    expected = {
        "global_rgb",
        "global_depth_m",
        "wrist_rgb",
        "global_intrinsic",
        "global_extrinsic",
        "eef_pos",
        "gripper_width",
        "instruction",
    }
    assert field_names == expected
    forbidden = {"object_poses", "target_xy", "target_body", "layout", "obj_z", "basket_xy"}
    assert field_names.isdisjoint(forbidden)


# ---------------------------------------------------------------------------
# 2. BDDL target parsing
# ---------------------------------------------------------------------------


def test_parse_bddl_target_objects_all_libero_object_tasks() -> None:
    bddl_dir = _find_libero_object_bddl_dir()
    if bddl_dir is None:
        pytest.skip("LIBERO BDDL files not installed (run scripts/setup_env.sh --with-libero or set LIBERO_ROOT)")

    bddl_files = sorted(bddl_dir.glob("*.bddl"))
    assert len(bddl_files) == 10

    expected_targets = {
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl": ["alphabet_soup_1_main"],
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket.bddl": ["bbq_sauce_1_main"],
        "pick_up_the_butter_and_place_it_in_the_basket.bddl": ["butter_1_main"],
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket.bddl": ["chocolate_pudding_1_main"],
        "pick_up_the_cream_cheese_and_place_it_in_the_basket.bddl": ["cream_cheese_1_main"],
        "pick_up_the_ketchup_and_place_it_in_the_basket.bddl": ["ketchup_1_main"],
        "pick_up_the_milk_and_place_it_in_the_basket.bddl": ["milk_1_main"],
        "pick_up_the_orange_juice_and_place_it_in_the_basket.bddl": ["orange_juice_1_main"],
        "pick_up_the_salad_dressing_and_place_it_in_the_basket.bddl": ["salad_dressing_1_main"],
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket.bddl": ["tomato_sauce_1_main"],
    }
    for bddl_path in bddl_files:
        parsed = parse_bddl_target_objects(bddl_path)
        assert parsed == expected_targets[bddl_path.name], f"Mismatch for {bddl_path.name}: {parsed}"


def test_parse_bddl_target_objects_variants_and_fallbacks(tmp_path: Path) -> None:
    multi_goal = """
    (define (problem test)
      (:objects a_1 - a b_1 - b basket_1 - basket)
      (:goal (And (In a_1 basket_1_contain_region) (On b_1 plate_1)))
    )
    """
    assert parse_bddl_target_objects(multi_goal) == ["a_1_main", "b_1_main"]

    unary_goal = """
    (define (problem test)
      (:goal (And (Turnon flat_stove_1)))
    )
    """
    assert parse_bddl_target_objects(unary_goal) == []
    assert parse_bddl_target_objects("not a bddl file") == []
    assert parse_bddl_target_objects(tmp_path / "does_not_exist.bddl") == []


# ---------------------------------------------------------------------------
# 3. Shuffling determinism, collision-free spacing, and yaw quaternions
# ---------------------------------------------------------------------------


def test_compute_shuffled_slots_determinism_and_spacing() -> None:
    xys_a, yaws_a = compute_shuffled_slots(LIBERO_OBJECT_SLOTS, seed=7, basket_xy=LIBERO_BASKET_XY)
    xys_b, yaws_b = compute_shuffled_slots(LIBERO_OBJECT_SLOTS, seed=7, basket_xy=LIBERO_BASKET_XY)
    assert xys_a == xys_b
    assert yaws_a == yaws_b

    # Different seeds produce different arrangements.
    xys_other, yaws_other = compute_shuffled_slots(LIBERO_OBJECT_SLOTS, seed=8, basket_xy=LIBERO_BASKET_XY)
    assert xys_other != xys_a or yaws_other != yaws_a

    # Verify constraints across 50 seeds.
    for seed in range(50):
        xys, yaws = compute_shuffled_slots(LIBERO_OBJECT_SLOTS, seed=seed, basket_xy=LIBERO_BASKET_XY)
        assert len(xys) == len(LIBERO_OBJECT_SLOTS)
        assert len(yaws) == len(LIBERO_OBJECT_SLOTS)
        for yaw in yaws:
            assert -math.pi <= yaw <= math.pi

        # Each object sits near a distinct base slot (bijection within +/- 0.015m jitter).
        matched_slots = set()
        for cx, cy in xys:
            assert math.hypot(cx - LIBERO_BASKET_XY[0], cy - LIBERO_BASKET_XY[1]) >= 0.14 - 1e-9
            for idx, (sx, sy) in enumerate(LIBERO_OBJECT_SLOTS):
                if abs(cx - sx) <= 0.015 + 1e-9 and abs(cy - sy) <= 0.015 + 1e-9:
                    matched_slots.add(idx)
                    break
        assert len(matched_slots) == len(LIBERO_OBJECT_SLOTS)

        # Pairwise separation >= 0.095m.
        for i in range(len(xys)):
            for j in range(i + 1, len(xys)):
                dist = math.hypot(xys[i][0] - xys[j][0], xys[i][1] - xys[j][1])
                assert dist >= 0.095 - 1e-9, f"seed={seed} pair ({i},{j}) dist={dist:.4f}"


def test_compute_shuffled_slots_edge_cases() -> None:
    assert compute_shuffled_slots([], seed=0) == ([], [])
    one_xy, one_yaw = compute_shuffled_slots([(0.1, -0.1)], seed=3, basket_xy=(0.0, 0.26))
    assert len(one_xy) == 1
    assert len(one_yaw) == 1


def test_compose_yaw_quat_unit_and_composition() -> None:
    yaw = math.pi / 3.0
    q = compose_yaw_quat([1.0, 0.0, 0.0, 0.0], yaw)
    assert np.allclose(np.linalg.norm(q), 1.0)
    assert np.allclose(q, [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])

    # Composing yaw_a then yaw_b around world Z equals yaw_a + yaw_b.
    q1 = compose_yaw_quat([1.0, 0.0, 0.0, 0.0], 0.4)
    q2 = compose_yaw_quat(q1, -0.9)
    q_sum = compose_yaw_quat([1.0, 0.0, 0.0, 0.0], 0.4 - 0.9)
    assert np.allclose(q2, q_sum)


# ---------------------------------------------------------------------------
# 4. Target-only check_stage() (rejects distractor lift!)
# ---------------------------------------------------------------------------


def test_check_stage_rejects_distractor_lift_and_accepts_target_lift() -> None:
    env = _make_stub_libero_env(target_bodies=["alphabet_soup_1_main"])
    env._env = MagicMock()
    env._env.check_success.return_value = False
    env._initial_obj_z = {
        "alphabet_soup_1_main": 0.020,
        "milk_1_main": 0.030,
        "butter_1_main": 0.015,
    }

    # Distractor lifted by +0.15m while target stays flat -> MUST be False!
    cur_z: Dict[str, float] = {
        "alphabet_soup_1_main": 0.022,
        "milk_1_main": 0.180,
        "butter_1_main": 0.015,
    }
    env._private_object_z = lambda: cur_z
    assert env.check_stage() == (False, False)

    # Target lifted by exactly 0.044m (below 0.045m threshold) -> False.
    cur_z["alphabet_soup_1_main"] = 0.064
    assert env.check_stage() == (False, False)

    # Target lifted by 0.050m (> 0.045m threshold) -> (True, False).
    cur_z["alphabet_soup_1_main"] = 0.070
    assert env.check_stage() == (True, False)

    # Task success -> (True, True) regardless of lift delta.
    cur_z["alphabet_soup_1_main"] = 0.020
    env._env.check_success.return_value = True
    assert env.check_stage() == (True, True)


def test_check_stage_denies_credit_when_no_target_parsed() -> None:
    env = _make_stub_libero_env(target_bodies=[])
    env._env = MagicMock()
    env._env.check_success.return_value = False
    env._initial_obj_z = {"milk_1_main": 0.02}
    env._private_object_z = lambda: {"milk_1_main": 0.08}
    # Never award 50-pt lift credit to an unverified object when target parsing returned [].
    assert env.check_stage() == (False, False)
    env._env.check_success.return_value = True
    assert env.check_stage() == (True, True)


def test_validate_scene_object_count_enforces_rubric() -> None:
    # 1. <3 movable objects rejected
    env = _make_stub_libero_env(target_bodies=["tomato_sauce_1_main"])
    env._initial_obj_z = {"tomato_sauce_1_main": 0.02, "milk_1_main": 0.02}
    with pytest.raises(ValueError, match="fewer than required min_tabletop_objects=3"):
        env._validate_scene_object_count()

    # 2. Empty target_bodies rejected
    env_empty = _make_stub_libero_env(target_bodies=[])
    env_empty._initial_obj_z = {"a_main": 0.02, "b_main": 0.02, "c_main": 0.02}
    with pytest.raises(ValueError, match="Could not resolve target object"):
        env_empty._validate_scene_object_count()

    # 3. Unmatched target_bodies rejected
    env_unmatched = _make_stub_libero_env(target_bodies=["missing_can_1_main"])
    env_unmatched._initial_obj_z = {"a_main": 0.02, "b_main": 0.02, "c_main": 0.02}
    with pytest.raises(ValueError, match="do not match any movable tabletop object"):
        env_unmatched._validate_scene_object_count()

    # 4. All-target (zero distractor) scene rejected
    env_no_dist = _make_stub_libero_env(target_bodies=["a_main", "b_main", "c_main"])
    env_no_dist._initial_obj_z = {"a_main": 0.02, "b_main": 0.02, "c_main": 0.02}
    with pytest.raises(ValueError, match="no distractor objects"):
        env_no_dist._validate_scene_object_count()

    # 5. Fixed fixture (no free joint) does NOT count toward movable objects when sim is present
    body_names = ["world", "cabinet_1_main", "tomato_sauce_1_main", "milk_1_main"]
    sim = _FakeSim(body_names, free_bodies={"tomato_sauce_1_main", "milk_1_main"})
    env_fix = _make_stub_libero_env(target_bodies=["tomato_sauce_1_main"])
    env_fix._env = SimpleNamespace(env=SimpleNamespace(sim=sim))
    env_fix._initial_obj_z = {"cabinet_1_main": 0.5, "tomato_sauce_1_main": 0.02, "milk_1_main": 0.02}
    with pytest.raises(ValueError, match="fewer than required min_tabletop_objects=3"):
        env_fix._validate_scene_object_count()

    # 6. >=3 free-joint movable objects with matched target + distractors passes cleanly
    env._initial_obj_z = {
        "tomato_sauce_1_main": 0.02,
        "milk_1_main": 0.02,
        "butter_1_main": 0.02,
    }
    env._validate_scene_object_count()


# ---------------------------------------------------------------------------
# 5. Mocked MuJoCo integration: shuffle qpos, physics perturbations, metadata
# ---------------------------------------------------------------------------


def test_libero_shuffle_qpos_preserves_z_and_records_layout() -> None:
    body_names = [
        "world",
        "table",
        "robot0_base",
        "basket_1_main",
        "alphabet_soup_1_main",
        "milk_1_main",
        "butter_1_main",
        "cream_cheese_1_main",
        "ketchup_1_main",
        "tomato_sauce_1_main",
    ]
    movable_names = [n for n in body_names if is_movable_object_body(n)]
    assert len(movable_names) == 6
    free_bodies = set(movable_names) | {"basket_1_main"}

    sim = _FakeSim(body_names, free_bodies)
    # Place basket and objects at realistic initial positions & distinct resting Z heights.
    initial_z = {name: 0.02 + 0.01 * idx for idx, name in enumerate(movable_names)}
    for bid, name in enumerate(body_names):
        jidx = int(sim.model.body_jntadr[bid])
        if jidx < 0:
            continue
        qadr = int(sim.model.jnt_qposadr[jidx])
        if name == "basket_1_main":
            sim.data.qpos[qadr : qadr + 7] = [LIBERO_BASKET_XY[0], LIBERO_BASKET_XY[1], 0.01, 1, 0, 0, 0]
        else:
            slot_idx = movable_names.index(name)
            sx, sy = LIBERO_OBJECT_SLOTS[slot_idx]
            sim.data.qpos[qadr : qadr + 7] = [sx, sy, initial_z[name], 1, 0, 0, 0]
        dadr = int(sim.model.jnt_dofadr[jidx])
        sim.data.qvel[dadr : dadr + 6] = 0.5  # non-zero before shuffle

    env = _make_stub_libero_env(EnvConfig(shuffle_objects=True), target_bodies=["alphabet_soup_1_main"])
    env._env = MagicMock()
    env._env.env.sim = sim

    shuffled = env._shuffle_tabletop_objects(seed=12)
    assert shuffled is True
    assert sim.forward_calls >= 2

    env._initial_obj_z = env._private_object_z()
    env._record_private_layout_summary(shuffled=shuffled)
    summary = env.get_private_layout_summary()

    assert summary["target_body"] == "alphabet_soup_1_main"
    assert summary["num_movable_objects"] == 6
    assert summary["distractor_count"] == 5
    assert summary["shuffled"] is True
    assert len(summary["target_init_xy"]) == 2
    assert summary["basket_init_xy"] == [0.0, 0.26]
    json.dumps(summary)  # must be JSON-serializable

    # Verify resting Z heights preserved, qvel zeroed, and pairwise spacing honored.
    final_xys = []
    for bid, name in enumerate(body_names):
        if name not in initial_z:
            continue
        qadr = int(sim.model.jnt_qposadr[int(sim.model.body_jntadr[bid])])
        dadr = int(sim.model.jnt_dofadr[int(sim.model.body_jntadr[bid])])
        assert math.isclose(sim.data.qpos[qadr + 2], initial_z[name], abs_tol=1e-9)
        assert np.allclose(sim.data.qvel[dadr : dadr + 6], 0.0)
        assert math.isclose(float(np.linalg.norm(sim.data.qpos[qadr + 3 : qadr + 7])), 1.0, abs_tol=1e-9)
        final_xys.append((float(sim.data.qpos[qadr]), float(sim.data.qpos[qadr + 1])))

    for i in range(len(final_xys)):
        assert math.hypot(final_xys[i][0] - LIBERO_BASKET_XY[0], final_xys[i][1] - LIBERO_BASKET_XY[1]) >= 0.14 - 1e-9
        for j in range(i + 1, len(final_xys)):
            assert math.hypot(final_xys[i][0] - final_xys[j][0], final_xys[i][1] - final_xys[j][1]) >= 0.095 - 1e-9


def test_libero_shuffle_disabled_leaves_qpos_untouched() -> None:
    body_names = ["world", "basket_1_main", "alphabet_soup_1_main", "milk_1_main"]
    sim = _FakeSim(body_names, {"basket_1_main", "alphabet_soup_1_main", "milk_1_main"})
    sim.data.qpos[7:14] = [-0.12, -0.24, 0.02, 1, 0, 0, 0]
    sim.data.qpos[14:21] = [0.05, -0.10, 0.03, 1, 0, 0, 0]
    qpos_before = sim.data.qpos.copy()

    env = _make_stub_libero_env(EnvConfig(shuffle_objects=False), target_bodies=["alphabet_soup_1_main"])
    env._env = MagicMock()
    env._env.env.sim = sim

    assert env._shuffle_tabletop_objects(seed=3) is False
    assert np.allclose(sim.data.qpos, qpos_before)


def test_physics_perturbations_apply_and_reset_cleanly() -> None:
    body_names = ["world", "robot0_arm_main", "table_main", "basket_1_main", "alphabet_soup_1_main", "milk_1_main"]
    sim = _FakeSim(body_names, {"alphabet_soup_1_main", "milk_1_main"})
    base_fric = sim.model.geom_friction.copy()
    base_mass = sim.model.body_mass.copy()
    base_inertia = sim.model.body_inertia.copy()

    env = _make_stub_libero_env(EnvConfig(friction_scale=0.35, mass_scale=2.0))
    env._env = MagicMock()
    env._env.env.sim = sim

    # Apply once, then apply a second time (must NOT compound!).
    env._apply_physics_perturbations()
    env._apply_physics_perturbations()

    assert np.allclose(sim.model.geom_friction[:, 0], base_fric[:, 0] * 0.35)
    assert np.allclose(sim.model.geom_friction[:, 1:], base_fric[:, 1:])

    # Movable objects scaled; robot/table/basket untouched.
    for idx, name in enumerate(body_names):
        expected_scale = 2.0 if name in {"alphabet_soup_1_main", "milk_1_main"} else 1.0
        assert math.isclose(sim.model.body_mass[idx], base_mass[idx] * expected_scale)
        assert np.allclose(sim.model.body_inertia[idx], base_inertia[idx] * expected_scale)

    # Reset back to nominal 1.0 scales restores exact baseline.
    env.config.friction_scale = 1.0
    env.config.mass_scale = 1.0
    env._apply_physics_perturbations()
    assert np.allclose(sim.model.geom_friction, base_fric)
    assert np.allclose(sim.model.body_mass, base_mass)
    assert np.allclose(sim.model.body_inertia, base_inertia)
