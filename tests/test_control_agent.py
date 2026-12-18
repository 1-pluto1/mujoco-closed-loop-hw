"""Lightweight CPU unit tests for control module (no MuJoCo/LIBERO simulator required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from control.closed_loop_agent import (
    AgentConfig,
    ClosedLoopAgent,
    EpisodeResult,
    export_dual_camera_video,
    render_hud_frame,
)
from control.motion_primitives import MotionPrimitives
from control.vision_estimator import unproject_norm_xy_to_world
from control.vlm_client import VLMConfig, _extract_json
from env.base import EnvConfig, Observation, TabletopEnv


class DummyEnv(TabletopEnv):
    """Lightweight deterministic mock TabletopEnv for CPU unit tests."""

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        has_layout_summary: bool = True,
        camera_size: int = 256,
    ):
        super().__init__(config or EnvConfig(backend="libero", camera_size=camera_size))
        self.has_layout_summary = has_layout_summary
        self.eef_pos = np.array([0.0, 0.0, 0.30], dtype=np.float64)
        self.gripper = -1.0
        self.lifted = False
        self.success = False
        self.reset_calls = 0
        self.grasp_offsets_seen: List[np.ndarray] = []
        self.place_release_z_seen: List[float] = []
        self.osc_labels: List[str] = []
        self.min_traverse_z: float = 999.0
        # Scripted stage results per grasp/place call if needed
        self.grasp_outcomes: List[bool] = []
        self.place_outcomes: List[bool] = []
        self._grasp_call_idx = 0
        self._place_call_idx = 0

    def get_private_layout_summary(self) -> Dict[str, Any]:
        if not self.has_layout_summary:
            raise AttributeError("not implemented")
        return {
            "target_body": "bbq_sauce_1_main",
            "num_movable_objects": 4,
            "distractor_count": 3,
            "shuffled": True,
        }

    def _make_obs(self) -> Observation:
        sz = self.config.camera_size
        global_rgb = np.full((sz, sz, 3), 64, dtype=np.uint8)
        global_rgb[sz // 3 : 2 * sz // 3, sz // 4 : sz // 2] = [180, 60, 50]
        wrist_rgb = np.full((sz, sz, 3), 48, dtype=np.uint8)
        wrist_rgb[sz // 3 : 2 * sz // 3, sz // 3 : 2 * sz // 3] = [60, 170, 90]
        depth = np.full((sz, sz), 1.0, dtype=np.float32)
        K = np.array(
            [
                [float(sz), 0.0, sz / 2.0],
                [0.0, float(sz), sz / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        T_w_c = np.eye(4, dtype=np.float64)
        T_w_c[2, 3] = 1.05
        T_w_c[1, 1] = -1.0
        T_w_c[2, 2] = -1.0
        return Observation(
            global_rgb=global_rgb,
            global_depth_m=depth,
            wrist_rgb=wrist_rgb,
            global_intrinsic=K,
            global_extrinsic=T_w_c,
            eef_pos=self.eef_pos.copy(),
            gripper_width=0.04 if self.gripper < 0 else 0.01,
            instruction="pick up the bbq sauce and place it in the basket",
        )

    def reset(self, seed: int = 0) -> Observation:
        self.reset_calls += 1
        self.eef_pos = np.array([0.0, 0.0, 0.30], dtype=np.float64)
        self.gripper = -1.0
        self.lifted = False
        self.success = False
        self.clear_recorded_frames()
        return self._make_obs()

    def get_observation(self) -> Observation:
        return self._make_obs()

    def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
        self.eef_pos = self.eef_pos + np.asarray(dpos, dtype=np.float64) * 0.05
        self.gripper = float(gripper)
        self.osc_labels.append(label)
        if "traverse" in label or "carry" in label:
            self.min_traverse_z = min(self.min_traverse_z, float(self.eef_pos[2]))

        # Simulate grasp lift & place completion deterministically from scripted lists or gripper state
        if label.endswith("_lift") and label.startswith("grasp_") and not label.endswith("_hover_lift"):
            # Only trigger once per grasp label
            pass

        obs = self._make_obs()
        if self.config.record_video:
            self.recorded_frames.append((obs.global_rgb, obs.wrist_rgb, label, self._current_subtitle))
        return obs

    def check_stage(self) -> Tuple[bool, bool]:
        return (self.lifted or self.success, self.success)

    def close(self) -> None:
        pass


class DummyVLM:
    """Mock VLMClient recording every call and returning scripted responses."""

    def __init__(
        self,
        camera_mode: str = "both",
        ground_responses: Optional[List[Dict[str, Any]]] = None,
        verify_grasp_responses: Optional[List[Dict[str, Any]]] = None,
        verify_place_responses: Optional[List[Dict[str, Any]]] = None,
        wrist_align_responses: Optional[List[Dict[str, Any]]] = None,
    ):
        self.config = VLMConfig(api_key="test-key", model="mock-vlm", camera_mode=camera_mode)
        self.ground_responses = list(ground_responses or [])
        self.verify_grasp_responses = list(verify_grasp_responses or [])
        self.verify_place_responses = list(verify_place_responses or [])
        self.wrist_align_responses = list(wrist_align_responses or [])
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def reset_stats(self) -> None:
        self.calls.clear()

    def get_stats_summary(self) -> Dict[str, Any]:
        n = len(self.calls)
        return {
            "vlm_calls": n,
            "vlm_time_sec": 0.05 * n,
            "vlm_latency_mean_s": 0.05 if n else 0.0,
            "vlm_latency_p50_s": 0.05 if n else 0.0,
            "vlm_latency_p95_s": 0.05 if n else 0.0,
            "vlm_latency_max_s": 0.05 if n else 0.0,
            "prompt_tokens": 100 * n,
            "completion_tokens": 20 * n,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 120 * n,
            "image_upload_kb": 12.0 * n,
        }

    def ground_scene(
        self,
        instruction: str,
        global_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        feedback: str = "",
    ) -> Dict[str, Any]:
        resp = (
            self.ground_responses.pop(0)
            if self.ground_responses
            else {
                "target_name": "bbq sauce",
                "target_xy_norm": [35.0, 50.0],
                "goal_name": "basket",
                "goal_xy_norm": [70.0, 50.0],
                "steps": ["locate", "grasp", "place"],
            }
        )
        self.calls.append(("ground_scene", {"resp": resp, "feedback": feedback}))
        return resp

    def wrist_align(self, instruction: str, target_name: str, wrist_rgb: np.ndarray) -> Dict[str, Any]:
        resp = (
            self.wrist_align_responses.pop(0)
            if self.wrist_align_responses
            else {
                "visible": True,
                "target_wrist_xy_norm": [50.0, 50.0],
                "aligned": True,
                "reason": "centered",
            }
        )
        self.calls.append(("wrist_align", resp))
        return resp

    def verify_state(
        self,
        instruction: str,
        stage: str,
        global_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        target_name: str,
        goal_name: str,
        attempt: int,
        gripper_width: Optional[float] = None,
    ) -> Dict[str, Any]:
        if stage == "after_grasp":
            resp = (
                self.verify_grasp_responses.pop(0)
                if self.verify_grasp_responses
                else {
                    "observation": "target lifted",
                    "status": "GRASPED",
                    "needs_recovery": False,
                    "recovery_action": "NONE",
                    "refined_target_xy_norm": None,
                    "reason": "held firmly",
                }
            )
        else:
            resp = (
                self.verify_place_responses.pop(0)
                if self.verify_place_responses
                else {
                    "observation": "target in basket",
                    "status": "PLACED_SUCCESS",
                    "needs_recovery": False,
                    "recovery_action": "NONE",
                    "refined_target_xy_norm": None,
                    "reason": "placed inside",
                }
            )
        self.calls.append((f"verify_{stage}", resp))
        return resp


def _patch_fast_motion(agent: ClosedLoopAgent, env: DummyEnv) -> Dict[str, List[Any]]:
    """Replace multi-step OSC loops with instant deterministic state updates on DummyEnv."""
    trace: Dict[str, List[Any]] = {
        "grasp_offsets": [],
        "grasp_targets": [],
        "place_calls": [],
        "reset_calls": [],
        "hover_targets": [],
    }

    def fake_hover(target_xy, clearance_z, gripper=-1.0, label="avoid_move"):
        trace["hover_targets"].append((np.asarray(target_xy).copy(), float(clearance_z), label))
        env.eef_pos = np.array([float(target_xy[0]), float(target_xy[1]), float(clearance_z)], dtype=np.float64)
        return env.get_observation()

    def fake_grasp(target_xyz, offset_xy=None, clearance_z=0.30, grasp_z_offset=0.0, label_prefix="grasp"):
        off = np.zeros(2, dtype=np.float64) if offset_xy is None else np.asarray(offset_xy, dtype=np.float64).copy()
        trace["grasp_offsets"].append(off)
        trace["grasp_targets"].append(np.asarray(target_xyz, dtype=np.float64).copy())
        idx = env._grasp_call_idx
        env._grasp_call_idx += 1
        env.lifted = env.grasp_outcomes[idx] if idx < len(env.grasp_outcomes) else True
        env.eef_pos = np.array([float(target_xyz[0]) + off[0], float(target_xyz[1]) + off[1], clearance_z])
        obs = env.get_observation()
        if env.config.record_video:
            env.recorded_frames.append((obs.global_rgb, obs.wrist_rgb, f"{label_prefix}_lift", env._current_subtitle))
        return obs

    def fake_place(
        goal_xyz,
        clearance_z=0.30,
        release_z_offset=0.10,
        release_hold_steps=18,
        label_prefix="place",
        slip_min_width=0.0,
    ):
        trace["place_calls"].append(
            {
                "goal_xyz": np.asarray(goal_xyz, dtype=np.float64).copy(),
                "clearance_z": clearance_z,
                "release_z_offset": release_z_offset,
                "release_hold_steps": release_hold_steps,
                "label_prefix": label_prefix,
                "slip_min_width": slip_min_width,
            }
        )
        idx = env._place_call_idx
        env._place_call_idx += 1
        env.success = env.place_outcomes[idx] if idx < len(env.place_outcomes) else True
        if env.success:
            env.lifted = True
        env.eef_pos = np.array([float(goal_xyz[0]), float(goal_xyz[1]), clearance_z])
        obs = env.get_observation()
        if env.config.record_video:
            env.recorded_frames.append((obs.global_rgb, obs.wrist_rgb, f"{label_prefix}_release", env._current_subtitle))
        return obs

    def fake_reset(clearance_z=0.30):
        trace["reset_calls"].append(float(clearance_z))
        env.lifted = False
        env.eef_pos = np.array([0.0, 0.0, float(clearance_z)])
        obs = env.get_observation()
        if env.config.record_video:
            env.recorded_frames.append((obs.global_rgb, obs.wrist_rgb, "recovery_lift", env._current_subtitle))
        return obs

    agent.motion.move_above_avoiding_obstacles = fake_hover  # type: ignore[method-assign]
    agent.motion.approach_grasp_and_lift = fake_grasp  # type: ignore[method-assign]
    agent.motion.transport_and_place = fake_place  # type: ignore[method-assign]
    agent.motion.release_and_reset_pose = fake_reset  # type: ignore[method-assign]
    return trace


def test_import_and_dataclass_sanity() -> None:
    cfg = AgentConfig()
    assert cfg.grasp_noise_std_m == 0.0

    # Regression test for P0 TypeError: non-default argument 'duration_sec' follows default argument
    res = EpisodeResult(
        episode_idx=1,
        seed=0,
        backend="libero",
        task_name="t0",
        instruction="pick up bbq sauce",
        mode="closed_loop",
        camera_mode="both",
        friction_scale=1.0,
        first_grasp_offset_xy=[0.0, 0.0],
        success=True,
        grasped_target=True,
        stage_score=100,
        steps=2,
        vlm_calls=3,
        recovery_triggers=0,
        recovery_successes=0,
    )
    assert res.duration_sec == 0.0
    assert res.mass_scale == 1.0
    assert res.shuffle_objects is True
    assert res.grasp_noise_std_m == 0.0
    assert res.wrist_servo is False
    assert res.init_layout == {}

    summary = res.to_summary_dict()
    assert "events" not in summary
    assert summary["mass_scale"] == 1.0

    # unproject backward-compat with and without deprecated is_upright_rotated_180
    depth = np.full((64, 64), 1.0, dtype=np.float32)
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = 1.15
    T[1, 1] = -1.0
    T[2, 2] = -1.0
    p1 = unproject_norm_xy_to_world(50.0, 50.0, depth, K, T)
    p2 = unproject_norm_xy_to_world(50.0, 50.0, depth, K, T, is_upright_rotated_180=False)
    np.testing.assert_allclose(p1, p2)

    # JSON extraction helper handles markdown blocks with nested braces
    parsed = _extract_json('```json\n{"a": {"b": 1}, "ok": true}\n```')
    assert parsed == {"a": {"b": 1}, "ok": True}


def test_open_loop_no_verification_or_recovery(tmp_path: Path) -> None:
    env = DummyEnv(EnvConfig(backend="libero", friction_scale=0.5, mass_scale=1.5))
    env.grasp_outcomes = [False]
    env.place_outcomes = [False]
    vlm = DummyVLM()
    agent = ClosedLoopAgent(
        env=env,
        vlm=vlm,
        config=AgentConfig(mode="open_loop", first_grasp_offset_xy=(0.055, 0.0)),
    )
    _patch_fast_motion(agent, env)

    res = agent.run_episode(1, seed=0, task_name="libero_object_t0", log_path=tmp_path / "ol.jsonl")
    assert res.success is False
    assert res.stage_score == 0
    assert res.failure_reason == "MISSED_GRASP_OPEN_LOOP"
    assert res.vlm_calls == 1  # Only initial ground_scene
    assert res.recovery_triggers == 0
    assert res.recovery_successes == 0
    assert res.mass_scale == 1.5
    assert res.init_layout["target_body"] == "bbq_sauce_1_main"


def test_missed_grasp_recovery(tmp_path: Path) -> None:
    env = DummyEnv()
    env.grasp_outcomes = [False, True]
    env.place_outcomes = [True]
    vlm = DummyVLM(
        ground_responses=[
            {"target_name": "bbq sauce", "target_xy_norm": [30.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0]},
            {"target_name": "bbq sauce", "target_xy_norm": [34.0, 52.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0]},
        ],
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY"},
            {"status": "GRASPED", "needs_recovery": False, "recovery_action": "NONE"},
        ],
        verify_place_responses=[
            {"status": "PLACED_SUCCESS", "needs_recovery": False, "recovery_action": "NONE"},
        ],
    )
    agent = ClosedLoopAgent(
        env=env,
        vlm=vlm,
        config=AgentConfig(mode="closed_loop", first_grasp_offset_xy=(0.055, 0.0)),
    )
    trace = _patch_fast_motion(agent, env)

    res = agent.run_episode(1, seed=3, task_name="t0", log_path=tmp_path / "mg.jsonl")
    assert res.success is True
    assert res.stage_score == 100
    assert res.grasped_target is True
    assert res.recovery_triggers == 1
    assert res.recovery_successes == 1
    assert len(trace["reset_calls"]) == 1
    assert len(trace["grasp_offsets"]) == 2
    assert np.allclose(trace["grasp_offsets"][0], [0.055, 0.0])
    assert np.allclose(trace["grasp_offsets"][1], [0.0, 0.0])


def test_wrong_object_recovery(tmp_path: Path) -> None:
    env = DummyEnv()
    # Even if distractor was lifted in mock, WRONG_OBJECT triggers recovery; real env check_stage returns False for distractor
    env.grasp_outcomes = [False, True]
    env.place_outcomes = [True]
    vlm = DummyVLM(
        verify_grasp_responses=[
            {"status": "WRONG_OBJECT", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY"},
            {"status": "GRASPED", "needs_recovery": False, "recovery_action": "NONE"},
        ],
    )
    agent = ClosedLoopAgent(env=env, vlm=vlm, config=AgentConfig(mode="closed_loop"))
    trace = _patch_fast_motion(agent, env)

    res = agent.run_episode(1, seed=4, task_name="t0", log_path=tmp_path / "wo.jsonl")
    assert res.success is True
    assert res.recovery_triggers == 1
    assert res.recovery_successes == 1
    assert len(trace["reset_calls"]) == 1
    rec_events = [ev for ev in res.events if ev["stage"] == "recovery_action"]
    assert len(rec_events) == 1
    assert rec_events[0]["phase"] == "grasp_recovery"


def test_dropped_outside_standalone_reground_recovery(tmp_path: Path) -> None:
    env = DummyEnv()
    env.grasp_outcomes = [True, True]
    env.place_outcomes = [False, True]

    # Notice verify_place returns a BOGUS stitched refined_target_xy_norm [99, 99] which MUST be ignored
    # in favor of standalone gridded ground_scene() [42.0, 61.0] & goal [80.0, 48.0]!
    vlm = DummyVLM(
        ground_responses=[
            {"target_name": "bbq sauce", "target_xy_norm": [30.0, 50.0], "goal_name": "basket", "goal_xy_norm": [70.0, 50.0]},
            {"target_name": "bbq sauce", "target_xy_norm": [42.0, 61.0], "goal_name": "basket", "goal_xy_norm": [80.0, 48.0]},
        ],
        verify_grasp_responses=[
            {"status": "GRASPED", "needs_recovery": False},
            {"status": "GRASPED", "needs_recovery": False},
        ],
        verify_place_responses=[
            {
                "status": "DROPPED_OUTSIDE",
                "needs_recovery": True,
                "recovery_action": "REGRASP_AND_REPLACE",
                "refined_target_xy_norm": [99.0, 99.0],
            },
            {"status": "PLACED_SUCCESS", "needs_recovery": False},
        ],
    )
    agent = ClosedLoopAgent(env=env, vlm=vlm, config=AgentConfig(mode="closed_loop", max_place_retries=1))
    trace = _patch_fast_motion(agent, env)

    res = agent.run_episode(1, seed=5, task_name="t0", log_path=tmp_path / "drop.jsonl")
    assert res.success is True
    assert res.stage_score == 100
    assert res.recovery_triggers == 1
    assert res.recovery_successes == 1
    assert len(trace["reset_calls"]) == 1
    assert trace["reset_calls"][0] == pytest.approx(0.30)

    rec_events = [ev for ev in res.events if ev["stage"] == "recovery_action"]
    assert len(rec_events) == 1
    assert rec_events[0]["phase"] == "place_dropped_outside"
    assert rec_events[0]["refined_target_xy_norm"] == [42.0, 61.0]
    assert rec_events[0]["refined_goal_xy_norm"] == [80.0, 48.0]
    # Confirm second grasp targeted the updated standalone unprojection, NOT [99, 99]
    assert not np.allclose(trace["grasp_targets"][0], trace["grasp_targets"][1])


def test_still_holding_direct_retry_and_fallback(tmp_path: Path) -> None:
    # Case A: direct recovery place retry succeeds without dropping on table
    env_a = DummyEnv()
    env_a.grasp_outcomes = [True]
    env_a.place_outcomes = [False, True]
    vlm_a = DummyVLM(
        ground_responses=[
            {"target_name": "bbq sauce", "target_xy_norm": [30.0, 50.0], "goal_name": "basket", "goal_xy_norm": [70.0, 50.0]},
            {"target_name": "bbq sauce", "target_xy_norm": [30.0, 50.0], "goal_name": "basket", "goal_xy_norm": [74.0, 52.0]},
        ],
        verify_place_responses=[
            {"status": "STILL_HOLDING", "needs_recovery": True, "recovery_action": "REGRASP_AND_REPLACE"},
            {"status": "PLACED_SUCCESS", "needs_recovery": False},
        ],
    )
    agent_a = ClosedLoopAgent(env=env_a, vlm=vlm_a, config=AgentConfig(mode="closed_loop", max_place_retries=1))
    trace_a = _patch_fast_motion(agent_a, env_a)

    res_a = agent_a.run_episode(1, seed=6, task_name="t0", log_path=tmp_path / "sh_a.jsonl")
    assert res_a.success is True
    assert res_a.recovery_triggers == 1
    assert res_a.recovery_successes == 1
    assert len(trace_a["reset_calls"]) == 0  # Direct retry did NOT drop on table
    assert len(trace_a["place_calls"]) == 2
    assert trace_a["place_calls"][1]["release_z_offset"] < trace_a["place_calls"][0]["release_z_offset"]
    assert trace_a["place_calls"][1]["release_hold_steps"] > 18

    # Case B: direct retry still fails -> falls back to release_and_reset_pose + standalone reground + cycle 2
    env_b = DummyEnv()
    env_b.grasp_outcomes = [True, True]
    env_b.place_outcomes = [False, False, True]
    vlm_b = DummyVLM(
        verify_place_responses=[
            {"status": "STILL_HOLDING", "needs_recovery": True},
            {"status": "STILL_HOLDING", "needs_recovery": True},
            {"status": "PLACED_SUCCESS", "needs_recovery": False},
        ],
    )
    agent_b = ClosedLoopAgent(env=env_b, vlm=vlm_b, config=AgentConfig(mode="closed_loop", max_place_retries=1))
    trace_b = _patch_fast_motion(agent_b, env_b)

    res_b = agent_b.run_episode(1, seed=7, task_name="t0", log_path=tmp_path / "sh_b.jsonl")
    assert res_b.success is True
    assert res_b.recovery_triggers == 1
    assert res_b.recovery_successes == 1
    assert res_b.recovery_successes <= res_b.recovery_triggers
    assert len(trace_b["reset_calls"]) == 1
    assert len(trace_b["grasp_targets"]) == 2

    # Case C: env already terminated (_done=True) on first release -> no-op retry must NOT count as physical recovery
    env_c = DummyEnv()
    env_c.grasp_outcomes = [True]
    env_c.place_outcomes = [True, True]
    env_c._done = True
    vlm_c = DummyVLM(
        verify_place_responses=[
            {"status": "STILL_HOLDING", "needs_recovery": True},
            {"status": "PLACED_SUCCESS", "needs_recovery": False},
        ],
    )
    agent_c = ClosedLoopAgent(env=env_c, vlm=vlm_c, config=AgentConfig(mode="closed_loop", max_place_retries=1))
    _patch_fast_motion(agent_c, env_c)
    res_c = agent_c.run_episode(1, seed=8, task_name="t0", log_path=tmp_path / "sh_c.jsonl")
    assert res_c.success is True
    assert res_c.recovery_triggers == 0
    assert res_c.recovery_successes == 0
    assert any(ev.get("retry_noop_env_done") is True for ev in res_c.events)

    # Open-loop reset frame default caption should never claim closed-loop active
    from control.closed_loop_agent import _parse_badge_and_body
    tag_ol, body_ol = _parse_badge_and_body("", "reset", "open_loop")
    assert tag_ol == "OPEN-LOOP" and "closed-loop" not in body_ol.lower()


def test_retry_and_step_caps(tmp_path: Path) -> None:
    # Retry cap test
    env1 = DummyEnv()
    env1.grasp_outcomes = [False, False, False]
    vlm1 = DummyVLM(
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True},
            {"status": "MISSED_GRASP", "needs_recovery": True},
            {"status": "MISSED_GRASP", "needs_recovery": True},
        ]
    )
    agent1 = ClosedLoopAgent(env=env1, vlm=vlm1, config=AgentConfig(mode="closed_loop", max_grasp_retries=2, max_total_steps=15))
    trace1 = _patch_fast_motion(agent1, env1)
    res1 = agent1.run_episode(1, seed=8, task_name="t0", log_path=tmp_path / "cap1.jsonl")
    assert res1.success is False
    assert len(trace1["grasp_targets"]) == 3  # 1 initial + 2 retries
    assert res1.recovery_triggers == 2
    assert res1.recovery_successes == 0
    assert res1.failure_reason == "MISSED_GRASP"

    # Step cap test
    env2 = DummyEnv()
    env2.grasp_outcomes = [False, False, False]
    vlm2 = DummyVLM(
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True},
            {"status": "MISSED_GRASP", "needs_recovery": True},
        ]
    )
    agent2 = ClosedLoopAgent(env=env2, vlm=vlm2, config=AgentConfig(mode="closed_loop", max_grasp_retries=5, max_total_steps=2))
    _patch_fast_motion(agent2, env2)
    res2 = agent2.run_episode(1, seed=9, task_name="t0", log_path=tmp_path / "cap2.jsonl")
    assert res2.success is False
    assert res2.steps <= 2
    assert res2.failure_reason == "MAX_STEPS_EXCEEDED"


def test_wrist_servo_refinement_and_offset_guard(tmp_path: Path) -> None:
    env = DummyEnv()
    env.grasp_outcomes = [False, True]
    env.place_outcomes = [True]
    vlm = DummyVLM(
        camera_mode="both",
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True},
            {"status": "GRASPED", "needs_recovery": False},
        ],
        wrist_align_responses=[
            {"visible": True, "target_wrist_xy_norm": [65.0, 40.0], "aligned": False, "reason": "shifted"},
        ],
    )
    # Deliberate first_grasp_offset_xy skips wrist_servo on attempt 1, then runs it on attempt 2!
    agent = ClosedLoopAgent(
        env=env,
        vlm=vlm,
        config=AgentConfig(mode="closed_loop", wrist_servo=True, first_grasp_offset_xy=(0.055, 0.0)),
    )
    trace = _patch_fast_motion(agent, env)

    res = agent.run_episode(1, seed=10, task_name="t0", log_path=tmp_path / "servo.jsonl")
    assert res.success is True
    assert res.wrist_servo is True
    assert res.wrist_servo_adjustments == 1
    servo_events = [ev for ev in res.events if ev["stage"] == "wrist_visual_servo"]
    assert len(servo_events) == 1
    # du = +0.15 -> dy_w = -0.024; dv = -0.10 -> dx_w = +0.016
    assert servo_events[0]["delta_world_xy"] == pytest.approx([0.016, -0.024], abs=1e-4)
    assert len(trace["hover_targets"]) == 1


def test_seeded_grasp_noise_deterministic(tmp_path: Path) -> None:
    def run_with_seed(seed: int) -> List[np.ndarray]:
        env = DummyEnv()
        env.grasp_outcomes = [False, True]
        env.place_outcomes = [True]
        vlm = DummyVLM(
            verify_grasp_responses=[
                {"status": "MISSED_GRASP", "needs_recovery": True},
                {"status": "GRASPED", "needs_recovery": False},
            ]
        )
        agent = ClosedLoopAgent(
            env=env,
            vlm=vlm,
            config=AgentConfig(mode="closed_loop", grasp_noise_std_m=0.015),
        )
        trace = _patch_fast_motion(agent, env)
        res = agent.run_episode(1, seed=seed, task_name="t0", log_path=tmp_path / f"noise_{seed}.jsonl")
        assert res.grasp_noise_std_m == 0.015
        return trace["grasp_offsets"]

    off_s1_a = run_with_seed(42)
    off_s1_b = run_with_seed(42)
    off_s2 = run_with_seed(43)

    assert len(off_s1_a) == 2
    np.testing.assert_allclose(off_s1_a[0], off_s1_b[0])
    np.testing.assert_allclose(off_s1_a[1], off_s1_b[1])
    assert not np.allclose(off_s1_a[0], off_s1_a[1])
    assert not np.allclose(off_s1_a[0], off_s2[0])


def test_motion_primitives_clearance_and_reset() -> None:
    env = DummyEnv(EnvConfig(backend="libero", record_video=False))
    env.eef_pos = np.array([0.0, 0.0, 0.08], dtype=np.float64)
    mp = MotionPrimitives(env, kp=10.0)
    mp.move_above_avoiding_obstacles(np.array([0.2, -0.1]), clearance_z=0.30, label="avoid")
    assert env.min_traverse_z >= 0.285
    obs = mp.release_and_reset_pose(clearance_z=0.32)
    assert obs.eef_pos[2] >= 0.30


def test_export_dual_camera_video_and_hud_overlay(tmp_path: Path) -> None:
    w, h = 256, 256
    g = np.zeros((h, w, 3), dtype=np.uint8)
    g[:, :, 0] = 50
    g[70:180, 70:180] = [200, 90, 60]
    wr = np.zeros((h, w, 3), dtype=np.uint8)
    wr[:, :, 2] = 60
    wr[90:160, 90:160] = [70, 200, 120]

    frames = [
        (g, wr, "plan", "[PLAN] Grounding target & goal from gridded 0-100 RGB-D view..."),
        (g, wr, "grasp_c1_a1_descend", "[GRASP] Attempt #1 on bbq sauce -> (0.05, -0.12, 0.04)"),
        (g, wr, "recovery_lift", "[RECOVERY] VLM detected MISSED_GRASP -> Resetting arm & re-grounding bbq sauce"),
        (g, wr, "servo_hover_a2", "[WRIST SERVO] Fine-aligning eye-in-hand crosshair above bbq sauce..."),
        (g, wr, "place_c1_release", "[PLACE] Carrying bbq sauce over obstacles to basket"),
        (g, wr, "done", "[SUCCESS] VLM verified PLACED_SUCCESS -> bbq sauce placed in basket!"),
    ]

    # 1. Backward compatibility with meta=None
    out_compat = tmp_path / "compat.mp4"
    ret1 = export_dual_camera_video(frames[:2], out_compat, fps=20)
    assert ret1 == str(out_compat)
    assert out_compat.exists() and out_compat.stat().st_size > 1000

    # 2. Full HUD export with meta
    out_hud = tmp_path / "hud.mp4"
    meta = {
        "task": "libero_object_t0",
        "instruction": "pick up the bbq sauce and place it in the basket",
        "mode": "closed_loop",
        "episode_idx": 1,
        "seed": 0,
        "friction_scale": 1.0,
        "mass_scale": 1.0,
    }
    ret2 = export_dual_camera_video(frames, out_hud, fps=20, meta=meta)
    assert ret2 == str(out_hud)
    assert out_hud.exists() and out_hud.stat().st_size > 2000

    reader = imageio.get_reader(str(out_hud))
    vid_meta = reader.get_meta_data()
    read_frames = [fr for fr in reader]
    reader.close()

    assert len(read_frames) == len(frames)
    assert read_frames[0].shape == (256 + 44 + 68, 512, 3)
    assert "yuv420p" in str(vid_meta.get("pix_fmt", "yuv420p"))

    # Verify HUD rendering adds crisp visible pixels in header and caption bars
    rendered = render_hud_frame(g, wr, "recovery_lift", frames[2][3], 2, len(frames), meta=meta)
    assert rendered.shape == (368, 512, 3)
    assert rendered[:44].max() > 150  # bright header text
    assert rendered[44 + 256 :].max() > 150  # bright badge & subtitle text


def test_agent_config_validates_wrist_servo_and_noise_params() -> None:
    with pytest.raises(ValueError, match="wrist_servo_scale_m"):
        AgentConfig(wrist_servo_scale_m=0.0)
    with pytest.raises(ValueError, match="wrist_servo_max_delta_m"):
        AgentConfig(wrist_servo_max_delta_m=-0.01)
    with pytest.raises(ValueError, match="wrist_servo_axis_map"):
        AgentConfig(wrist_servo_axis_map=(1.0, float("nan")))
    with pytest.raises(ValueError, match="grasp_noise_std_m"):
        AgentConfig(grasp_noise_std_m=-0.1)


def test_grid_capping_and_clean_verify_views() -> None:
    from control.vision_estimator import draw_coordinate_grid
    from control.vlm_client import stitch_views

    rgb_384 = np.zeros((384, 384, 3), dtype=np.uint8)
    grid_img = draw_coordinate_grid(rgb_384, scale=2, max_dim=512)
    assert grid_img.size == (512, 512)

    verify_img = stitch_views(rgb_384, rgb_384, camera_mode="both", with_grid=False, max_dim=512)
    assert verify_img.size == (768, 384 + 28)


def test_motion_stall_early_exit_and_slip_detection() -> None:
    class StuckEnv(DummyEnv):
        def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
            self.env_step_count += 1
            return self.get_observation()

    env_stuck = StuckEnv()
    mp = MotionPrimitives(env_stuck)
    mp.move_to(np.array([0.5, 0.5, 0.3]), max_steps=80, stall_window=10, stall_tol=0.002)
    assert mp.last_move_stalled is True
    assert env_stuck.env_step_count == 10

    class SlippingEnv(DummyEnv):
        def __init__(self):
            super().__init__()
            self._grip_w = 0.05

        def get_observation(self) -> Observation:
            obs = super().get_observation()
            obs.gripper_width = self._grip_w
            return obs

        def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
            self.env_step_count += 1
            self.eef_pos = self.eef_pos + dpos * 0.005
            if self.env_step_count >= 3:
                self._grip_w = 0.002  # dropped object -> fingers closed
            return self.get_observation()

    env_slip = SlippingEnv()
    mp_slip = MotionPrimitives(env_slip)
    mp_slip.transport_and_place(
        goal_xyz=np.array([0.4, 0.4, 0.05]),
        clearance_z=0.30,
        slip_min_width=0.006,
    )
    assert mp_slip.last_transport_slipped is True
    assert env_slip.env_step_count < 20


def test_failure_feedback_and_anti_stuck_exploration(tmp_path: Path) -> None:
    env = DummyEnv()
    env.grasp_outcomes = [False, False, True]
    env.place_outcomes = [True]
    vlm = DummyVLM(
        ground_responses=[
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
        ],
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY", "reason": "slightly left"},
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY", "reason": "still missed"},
            {"status": "GRASPED", "needs_recovery": False, "recovery_action": "NONE", "reason": "held"},
        ],
    )
    agent = ClosedLoopAgent(env, vlm, AgentConfig(mode="closed_loop", max_grasp_retries=3))
    trace = _patch_fast_motion(agent, env)
    res = agent.run_episode(1, 0, "t5", tmp_path / "ep.jsonl")
    assert res.success is True
    # Second and third ground_scene calls received non-empty failure feedback
    ground_calls = [payload for name, payload in vlm.calls if name == "ground_scene"]
    assert len(ground_calls) == 3
    assert "MISSED_GRASP" in ground_calls[1]["feedback"]
    # Anti-stuck exploration nudged attempt #2 target away from identical repeated failed point
    assert not np.allclose(trace["grasp_targets"][0][:2], trace["grasp_targets"][1][:2])


def test_vlm_client_keepalive_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from control.vlm_client import VLMClient

    calls = {"requests": 0, "conns": 0}

    class FakeResp:
        def __init__(self, status: int, body: str, will_close: bool = False):
            self.status = status
            self._body = body.encode("utf-8")
            self.will_close = will_close

        def read(self) -> bytes:
            return self._body

    class FakeConn:
        def __init__(self, host, port, timeout=60, context=None):
            calls["conns"] += 1
            self.closed = False

        def request(self, method, path, body=None, headers=None):
            calls["requests"] += 1
            if calls["requests"] == 2:
                raise http.client.RemoteDisconnected("closed idle")

        def getresponse(self):
            return FakeResp(200, '{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}')

        def close(self):
            self.closed = True

    monkeypatch.setattr(http.client, "HTTPSConnection", FakeConn)
    client = VLMClient(VLMConfig(api_key="sk-test", base_url="https://api.example.com"))
    st1, _ = client._post_json(b"{}")
    assert st1 == 200 and calls["conns"] == 1
    # Second call hits RemoteDisconnected on stale socket and transparently reconnects once
    st2, _ = client._post_json(b"{}")
    assert st2 == 200 and calls["conns"] == 2
    assert client.call_count == 3  # 1 initial + 1 broken reused + 1 reconnected physical POST
    client.close()

    # Query string in base_url is preserved cleanly after /v1/chat/completions
    q_client = VLMClient(VLMConfig(api_key="sk-test", base_url="https://api.example.com/proxy?api-version=2025"))
    assert q_client._path == "/proxy/v1/chat/completions?api-version=2025"

    # Reset during resp.read() after headers arrived must NOT retry/double-POST and must close socket
    class ResetOnReadResp:
        status = 200
        will_close = False

        def read(self):
            raise ConnectionResetError("reset mid-body")

    class ResetOnReadConn:
        def __init__(self, *a, **kw):
            pass

        def request(self, *a, **kw):
            pass

        def getresponse(self):
            return ResetOnReadResp()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", ResetOnReadConn)
    rc_client = VLMClient(VLMConfig(api_key="sk-test", base_url="https://api.example.com"))
    rc_client._conn = ResetOnReadConn()  # simulate reused socket
    from PIL import Image

    with pytest.raises(RuntimeError, match="after response headers"):
        rc_client._chat_json("sys", "user", Image.new("RGB", (16, 16)))
    assert rc_client.call_count == 1
    assert rc_client._conn is None

    # Slowly advancing arm (0.5mm over 10 steps) must NOT false-trigger stall early-exit
    class SlowAdvanceEnv(DummyEnv):
        def step_osc(self, dpos: np.ndarray, gripper: float, label: str = "") -> Observation:
            self.env_step_count += 1
            self.eef_pos = self.eef_pos + np.array([0.00005, 0.0, 0.0])
            return self.get_observation()

    slow_env = SlowAdvanceEnv()
    mp_slow = MotionPrimitives(slow_env)
    mp_slow.move_to(np.array([0.5, 0.0, 0.3]), max_steps=15, stall_window=10, stall_tol=0.002)
    assert mp_slow.last_move_stalled is False
    assert slow_env.env_step_count == 15


def test_stale_slip_flag_does_not_skip_subsequent_hover_and_z_clamp(tmp_path: Path) -> None:
    # P1.4: Even if last_transport_slipped was True, a non-slip hover must complete horizontal traversal
    env = DummyEnv()
    env.eef_pos = np.array([0.0, 0.0, 0.05], dtype=np.float64)
    mp = MotionPrimitives(env)
    mp.last_transport_slipped = True
    mp.move_above_avoiding_obstacles(np.array([0.25, -0.15]), clearance_z=0.30, gripper=-1.0)
    assert np.allclose(env.eef_pos[:2], [0.25, -0.15], atol=0.02)

    # P1.5 + P2.2: Intentional offset feedback does not blame grid coord, and anti-stuck Z stays >= 0.015m
    env2 = DummyEnv()
    env2.grasp_outcomes = [False, False, False, True]
    env2.place_outcomes = [True]
    vlm = DummyVLM(
        ground_responses=[
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
            {"target_name": "can", "target_xy_norm": [40.0, 50.0], "goal_name": "basket", "goal_xy_norm": [75.0, 50.0], "steps": ["a", "b", "c"]},
        ],
        verify_grasp_responses=[
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY", "reason": "miss 1"},
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY", "reason": "miss 2"},
            {"status": "MISSED_GRASP", "needs_recovery": True, "recovery_action": "OPEN_LIFT_REALIGN_RETRY", "reason": "miss 3"},
            {"status": "GRASPED", "needs_recovery": False, "recovery_action": "NONE", "reason": "ok"},
        ],
    )
    agent = ClosedLoopAgent(env2, vlm, AgentConfig(mode="closed_loop", first_grasp_offset_xy=(0.055, 0.0), max_grasp_retries=3))
    # Force unproject to return lower Z bound 0.015m so negative Z nudge would violate clamp if unchecked
    agent._unproject = lambda obs, xy, surface_offset_m: np.array([0.05, -0.10, 0.015], dtype=np.float64)  # type: ignore[method-assign]
    recorded_z: List[float] = []
    trace = _patch_fast_motion(agent, env2)
    orig_grasp = agent.motion.approach_grasp_and_lift

    def wrapped_grasp(target_xyz, offset_xy=None, clearance_z=0.30, grasp_z_offset=0.0, label_prefix="grasp"):
        recorded_z.append(float(target_xyz[2]) + float(grasp_z_offset))
        return orig_grasp(target_xyz, offset_xy, clearance_z, grasp_z_offset, label_prefix)

    agent.motion.approach_grasp_and_lift = wrapped_grasp  # type: ignore[method-assign]
    res = agent.run_episode(1, 0, "t5", tmp_path / "ep_z.jsonl")
    assert res.success is True
    assert all(z >= 0.015 - 1e-9 for z in recorded_z)
    ground_calls = [payload for name, payload in vlm.calls if name == "ground_scene"]
    assert "intentional XY perturbation" in ground_calls[1]["feedback"]


def test_vlm_config_provider_endpoint_binding_and_placeholder_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from control.vlm_client import VLMClient, is_placeholder_api_key

    env_keys = (
        "VLM_API_KEY",
        "VLM_BASE_URL",
        "VLM_MODEL",
        "DEEPSEEK_LOW_API_KEY",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
    )
    for k in env_keys:
        monkeypatch.delenv(k, raising=False)

    # 1. OPENAI_API_KEY alone MUST route to OpenAI, NEVER api.deepseek.com!
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-synthetic-123")
    cfg_oa = VLMConfig.from_env()
    assert cfg_oa.api_key == "sk-openai-synthetic-123"
    assert cfg_oa.base_url == "https://api.openai.com/v1"
    assert cfg_oa.model == "gpt-4o-mini"
    client_oa = VLMClient(cfg_oa)
    assert client_oa._host == "api.openai.com"
    assert client_oa._path == "/v1/chat/completions"

    # 2. Custom VLM_BASE_URL must NEVER forward OPENAI_API_KEY or DEEPSEEK_LOW_API_KEY silently
    monkeypatch.setenv("VLM_BASE_URL", "https://custom-gateway.example.org/v1")
    cfg_custom_no_key = VLMConfig.from_env()
    assert cfg_custom_no_key.api_key == ""
    assert cfg_custom_no_key.base_url == "https://custom-gateway.example.org/v1"
    with pytest.raises(RuntimeError, match="Missing VLM API key"):
        VLMClient(cfg_custom_no_key)

    # 2b. Alternate subdomains, non-HTTPS schemes, nonstandard ports, empty userinfo, extra slashes, or custom paths MUST NOT inherit provider keys
    monkeypatch.setenv("DEEPSEEK_LOW_API_KEY", "sk-deepseek-synthetic-456")
    for non_canonical in (
        "https://gateway.openai.com/v2",
        "http://api.openai.com:8080/custom",
        "http://api.openai.com/v1",
        "https://api.openai.com:8443/v1",
        "https://api.openai.com/v2",
        "https://@api.openai.com",
        "https://api.openai.com/v1//",
        "https://gateway.deepseek.com/v2",
        "http://api.deepseek.com:8080/custom",
        "http://api.deepseek.com",
        "https://api.deepseek.com:8443",
        "https://api.deepseek.com/custom",
        "https://@api.deepseek.com",
        "https://api.deepseek.com/v1//",
    ):
        monkeypatch.setenv("VLM_BASE_URL", non_canonical)
        cfg_bad = VLMConfig.from_env()
        assert cfg_bad.api_key == "", f"Leaked provider key to non-canonical VLM_BASE_URL={non_canonical}"
        with pytest.raises(RuntimeError, match="Missing VLM API key"):
            VLMClient(cfg_bad)

    # Canonical HTTPS default-port origins still inherit their own provider key
    monkeypatch.setenv("VLM_BASE_URL", "https://api.openai.com/v1")
    assert VLMConfig.from_env().api_key == "sk-openai-synthetic-123"
    monkeypatch.setenv("VLM_BASE_URL", "https://api.deepseek.com")
    assert VLMConfig.from_env().api_key == "sk-deepseek-synthetic-456"

    # Non-canonical DEEPSEEK_BASE_URL / OPENAI_BASE_URL also MUST NOT forward provider keys
    monkeypatch.delenv("VLM_BASE_URL")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://api.deepseek.com:8080/custom")
    assert VLMConfig.from_env().api_key == ""
    monkeypatch.delenv("DEEPSEEK_BASE_URL")
    monkeypatch.delenv("DEEPSEEK_LOW_API_KEY")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://api.openai.com:8080/custom")
    assert VLMConfig.from_env().api_key == ""
    monkeypatch.delenv("OPENAI_BASE_URL")

    # Explicit VLM_API_KEY unlocks custom VLM_BASE_URL
    monkeypatch.setenv("VLM_BASE_URL", "https://custom-gateway.example.org/v1")
    monkeypatch.setenv("VLM_API_KEY", "sk-custom-789")
    cfg_custom_ok = VLMConfig.from_env()
    assert cfg_custom_ok.api_key == "sk-custom-789"
    assert VLMClient(cfg_custom_ok)._full_url == "https://custom-gateway.example.org/v1/chat/completions"

    # 3. DEEPSEEK_BASE_URL without a DeepSeek/VLM key must NOT borrow OPENAI_API_KEY
    monkeypatch.delenv("VLM_BASE_URL")
    monkeypatch.delenv("VLM_API_KEY")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    assert VLMConfig.from_env().api_key == ""

    # 4. Placeholder DeepSeek keys (including sk-placeholder) must NOT shadow a real OPENAI_API_KEY
    monkeypatch.delenv("DEEPSEEK_BASE_URL")
    for placeholder_val in ("sk-your-api-key-here", "sk-placeholder"):
        monkeypatch.setenv("DEEPSEEK_LOW_API_KEY", placeholder_val)
        cfg_oa_over_placeholder = VLMConfig.from_env()
        assert cfg_oa_over_placeholder.api_key == "sk-openai-synthetic-123"
        assert cfg_oa_over_placeholder.base_url == "https://api.openai.com/v1"

    # 5. Real DeepSeek key takes priority over OPENAI_API_KEY and binds to DeepSeek endpoint
    monkeypatch.setenv("DEEPSEEK_LOW_API_KEY", "sk-deepseek-synthetic-456")
    cfg_ds = VLMConfig.from_env()
    assert cfg_ds.api_key == "sk-deepseek-synthetic-456"
    assert cfg_ds.base_url == "https://api.deepseek.com"
    assert cfg_ds.model == "deepseek-flash"

    # 6. Placeholder keys are rejected before any HTTP call
    assert is_placeholder_api_key("sk-your-api-key-here") is True
    assert is_placeholder_api_key("sk-placeholder") is True
    assert is_placeholder_api_key("sk-real-key-987654") is False
    with pytest.raises(RuntimeError, match="Placeholder VLM API key"):
        VLMClient(VLMConfig(api_key="sk-placeholder", base_url="https://api.deepseek.com"))
