"""Offline CPU unit tests for evaluation scripts and demo video compiler."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import build_demo_video, extract_failure_cases, run_15_episodes, run_ablation


def test_run_15_episodes_cli_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = run_15_episodes.build_parser()
    defaults = parser.parse_args([])
    assert defaults.task_id == 5
    assert defaults.shuffle_objects is True
    assert defaults.grasp_noise_std == 0.0
    assert defaults.mass_scale == 1.0
    assert defaults.wrist_servo is False

    parsed = parser.parse_args(
        [
            "--no-shuffle-objects",
            "--grasp-noise-std",
            "0.012",
            "--mass-scale",
            "2.0",
            "--friction-scale",
            "0.35",
            "--wrist-servo",
            "--first-grasp-offset",
            "0.055",
            "0.0",
            "--episodes",
            "2",
            "--camera-size",
            "256",
            "--record-first-n",
            "1",
        ]
    )
    assert parsed.shuffle_objects is False
    assert parsed.grasp_noise_std == pytest.approx(0.012)
    assert parsed.mass_scale == pytest.approx(2.0)
    assert parsed.wrist_servo is True
    assert parsed.record_first_n == 1

    captured = {}

    class DummyEnv:
        def __init__(self, cfg):
            self.config = cfg
            captured["env_cfg"] = cfg

        def close(self):
            captured["closed"] = True

    class DummyRes:
        def __init__(self, idx, seed):
            self.episode_idx = idx
            self.seed = seed
            self.success = True
            self.failure_reason = ""
            self.stage_score = 100
            self.steps = 4
            self.vlm_calls = 5
            self.recovery_triggers = 1
            self.recovery_successes = 1
            self.duration_sec = 12.5
            self.video_path = ""

        def to_summary_dict(self):
            return {
                "episode_idx": self.episode_idx,
                "seed": self.seed,
                "success": True,
                "grasped_target": True,
                "stage_score": 100,
                "steps": 4,
                "sim_steps": 320,
                "vlm_calls": 5,
                "duration_sec": 12.5,
                "vlm_time_sec": 4.0,
                "sim_time_sec": 8.5,
                "total_tokens": 1200,
                "cached_tokens": 200,
                "recovery_triggers": 1,
                "recovery_successes": 1,
                "wrist_servo_adjustments": 2,
                "failure_reason": "",
                "mass_scale": 2.0,
                "shuffle_objects": False,
                "grasp_noise_std_m": 0.012,
                "wrist_servo": True,
                "init_layout": {"shuffled": False},
            }

    class DummyAgent:
        def __init__(self, env, vlm, config):
            captured["agent_cfg"] = config

        def run_episode(self, episode_idx, seed, task_name, log_path, video_path, save_keyframes_dir):
            log_path.write_text('{"step": 0, "stage": "visual_grounding"}\n', encoding="utf-8")
            return DummyRes(episode_idx, seed)

    monkeypatch.setattr(run_15_episodes, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_15_episodes, "make_env", lambda cfg: DummyEnv(cfg))
    monkeypatch.setattr(run_15_episodes, "VLMClient", lambda cfg: object())
    monkeypatch.setattr(run_15_episodes, "ClosedLoopAgent", DummyAgent)

    rc = run_15_episodes.main(
        [
            "--episodes",
            "2",
            "--no-shuffle-objects",
            "--grasp-noise-std",
            "0.012",
            "--mass-scale",
            "2.0",
            "--wrist-servo",
            "--exp-id",
            "unit_test_exp",
        ]
    )
    assert rc == 0
    assert captured["closed"] is True
    assert captured["env_cfg"].shuffle_objects is False
    assert captured["env_cfg"].mass_scale == pytest.approx(2.0)
    assert captured["agent_cfg"].grasp_noise_std_m == pytest.approx(0.012)
    assert captured["agent_cfg"].wrist_servo is True

    sum_json = json.loads((tmp_path / "logs" / "unit_test_exp" / "summary.json").read_text(encoding="utf-8"))
    assert sum_json["metadata"]["shuffle_objects"] is False
    assert sum_json["metadata"]["mass_scale"] == pytest.approx(2.0)
    assert sum_json["metadata"]["grasp_noise_std"] == pytest.approx(0.012)
    assert sum_json["metadata"]["wrist_servo"] is True
    assert sum_json["summary"]["avg_wrist_servo_adjustments"] == pytest.approx(2.0)
    assert sum_json["summary"]["avg_sim_steps"] == pytest.approx(320.0)
    assert "repo_git_rev" in sum_json["metadata"]

    sum_md = (tmp_path / "logs" / "unit_test_exp" / "summary.md").read_text(encoding="utf-8")
    assert "Avg Steps (HL / Sim)" in sum_md
    assert "Shuffle Objects" in sum_md
    assert "Mass Scale" in sum_md
    assert "Grasp Noise Std" in sum_md
    assert "Wrist Servo" in sum_md


def test_run_ablation_groups_filtering_and_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = run_ablation.build_parser()
    args_all = parser.parse_args(["--include-wrist-servo"])
    groups_all = run_ablation.define_groups(args_all)
    assert [g.label for g in groups_all] == [
        "G1_closed_loop_dual_cam",
        "G2_open_loop_no_recovery",
        "G3_closed_loop_global_only",
        "G4_closed_loop_physics_stress",
        "G5_closed_loop_wrist_servo",
    ]
    assert groups_all[3].friction_scale == pytest.approx(0.35)
    assert groups_all[3].mass_scale == pytest.approx(2.0)
    assert groups_all[4].wrist_servo is True

    args_g3 = parser.parse_args(["--groups", "G3", "--no-shuffle-objects", "--grasp-noise-std", "0.01"])
    groups_g3 = run_ablation.define_groups(args_g3)
    assert [g.label for g in groups_g3] == ["G3_closed_loop_global_only"]
    cmd = run_ablation.build_group_command(args_g3, groups_g3[0], "exp_g3")
    assert "--no-shuffle-objects" in cmd
    assert "--grasp-noise-std" in cmd and "0.01" in cmd

    # Mock subprocess calls in run_ablation.main
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run_ablation, "REPO_ROOT", tmp_path)
    calls = []

    def fake_run(cmd, cwd, check):
        calls.append(cmd)
        if "run_15_episodes.py" in cmd[1]:
            exp_id = cmd[cmd.index("--exp-id") + 1]
            ed = tmp_path / "logs" / exp_id
            ed.mkdir(parents=True, exist_ok=True)
            (ed / "summary.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "num_episodes": 5,
                            "success_rate": 0.8,
                            "avg_stage_score": 90.0,
                            "avg_steps": 4.2,
                            "recovery_success_rate": 0.75,
                            "avg_duration_sec": 30.0,
                            "avg_tokens_per_episode": 4500.0,
                        },
                        "episodes": [],
                    }
                ),
                encoding="utf-8",
            )

    monkeypatch.setattr(run_ablation.subprocess, "run", fake_run)
    rc = run_ablation.main(["--episodes", "5", "--groups", "G1", "G4", "--record-first-n", "2"])
    assert rc == 0
    assert any("run_15_episodes.py" in c[1] for c in calls)
    assert sum(1 for c in calls if "extract_failure_cases.py" in c[1]) == 2

    comp_md = (tmp_path / "logs" / "ablation_libero_libero_object_t5_comparison.md").read_text(encoding="utf-8")
    for col in ("Mode", "Camera", "Friction", "Mass", "Shuffle", "Success Rate", "Avg Stage Score", "Avg Steps", "Recovery Rate", "Avg Time", "Avg Tokens"):
        assert col in comp_md
    assert "G1_closed_loop_dual_cam" in comp_md
    assert "G4_closed_loop_physics_stress" in comp_md


def test_extract_failure_cases_timeline_and_keyframes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract_failure_cases, "REPO_ROOT", tmp_path)
    exp_dir = tmp_path / "logs" / "exp_demo"
    kf_dir = exp_dir / "keyframes"
    kf_dir.mkdir(parents=True)
    (kf_dir / "ep01_c1_grasp_a1.png").write_bytes(b"png")
    (kf_dir / "ep02_c1_grasp_a1.png").write_bytes(b"png")

    (exp_dir / "ep_01_seed0.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 0, "stage": "visual_grounding", "plan": {"target_name": "soup can", "target_xy_norm": [40, 60], "goal_name": "basket", "goal_xy_norm": [80, 50]}}),
                json.dumps({"step": 1, "stage": "verify_grasp", "attempt": 1, "offset_xy": [0.055, 0.0], "sim_lifted": False, "vlm_verdict": {"status": "MISSED_GRASP", "reason": "Empty gripper"}}),
                json.dumps({"step": 2, "stage": "recovery_action", "attempt": 1, "action": "OPEN_LIFT_REALIGN_RETRY", "refined_target_xy_norm": [41, 61]}),
                json.dumps({"step": 3, "stage": "verify_grasp", "attempt": 2, "offset_xy": [0.0, 0.0], "sim_lifted": True, "vlm_verdict": {"status": "GRASPED", "reason": "Held firmly"}}),
                json.dumps({"step": 4, "stage": "verify_place", "cycle": 1, "vlm_verdict": {"status": "PLACED_SUCCESS", "reason": "Inside basket"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (exp_dir / "ep_02_seed1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 0, "stage": "visual_grounding", "plan": {"target_name": "soup can", "target_xy_norm": [42, 58], "goal_name": "basket", "goal_xy_norm": [80, 50]}}),
                json.dumps({"step": 1, "stage": "verify_grasp", "attempt": 1, "offset_xy": [0.055, 0.0], "sim_lifted": False, "vlm_verdict": {"status": "MISSED_GRASP", "reason": "Missed target"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (exp_dir / "summary.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_idx": 1,
                        "seed": 0,
                        "success": True,
                        "stage_score": 100,
                        "steps": 4,
                        "recovery_successes": 1,
                        "recovery_triggers": 1,
                        "raw_log_path": "logs/exp_demo/ep_01_seed0.jsonl",
                    },
                    {
                        "episode_idx": 2,
                        "seed": 1,
                        "success": False,
                        "stage_score": 0,
                        "steps": 12,
                        "recovery_successes": 0,
                        "recovery_triggers": 3,
                        "failure_reason": "MISSED_GRASP",
                        "raw_log_path": "logs/exp_demo/ep_02_seed1.jsonl",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    out_md = extract_failure_cases.extract_case_analysis(exp_dir)
    text = out_md.read_text(encoding="utf-8")
    assert "MISSED_GRASP" in text
    assert "OPEN_LIFT_REALIGN_RETRY" in text
    assert "PLACED_SUCCESS" in text
    assert "ep01_c1_grasp_a1.png" in text
    assert "ep02_c1_grasp_a1.png" in text


def test_build_demo_video_cards_and_manifest_compile(tmp_path: Path) -> None:
    # Create synthetic source MP4 + JSONL + summary.json
    src_vid = tmp_path / "exp_ep01_seed0.mp4"
    writer = imageio.get_writer(str(src_vid), fps=10, codec="libx264", macro_block_size=1)
    for i in range(20):
        frame = np.full((240, 480, 3), (30 + i * 3, 60, 120), dtype=np.uint8)
        writer.append_data(frame)
    writer.close()

    log_p = tmp_path / "ep_01_seed0.jsonl"
    log_p.write_text(
        "\n".join(
            [
                json.dumps({"step": 0, "stage": "visual_grounding", "plan": {"target_name": "tomato sauce can", "goal_name": "basket"}}),
                json.dumps({"step": 1, "stage": "verify_grasp", "attempt": 1, "offset_xy": [0.055, 0.0], "vlm_verdict": {"status": "MISSED_GRASP", "reason": "Gripper empty"}}),
                json.dumps({"step": 2, "stage": "recovery_action", "attempt": 1, "action": "OPEN_LIFT_REALIGN_RETRY"}),
                json.dumps({"step": 3, "stage": "verify_place", "cycle": 1, "vlm_verdict": {"status": "PLACED_SUCCESS", "reason": "In basket"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sum_dir = tmp_path / "summary_run"
    sum_dir.mkdir()
    (sum_dir / "summary.json").write_text(
        json.dumps(
            {
                "metadata": {"mode": "closed_loop", "friction_scale": 1.0, "mass_scale": 1.0},
                "summary": {"num_episodes": 15, "success_rate": 0.9333, "avg_stage_score": 96.67, "avg_steps": 4.93, "recovery_success_rate": 0.6522},
            }
        ),
        encoding="utf-8",
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "title": "Test Demo Compilation",
                "clips": [
                    {
                        "video": str(src_vid),
                        "log": str(log_p),
                        "title": "Recovery Clip",
                        "chapter_badge": "CH 01 | RECOVERY",
                    }
                ],
                "results_dirs": [str(sum_dir)],
            }
        ),
        encoding="utf-8",
    )

    # Test card renderers directly
    title_img = build_demo_video.render_title_card()
    assert title_img.size == (1280, 720)
    res_img = build_demo_video.render_results_card([("closed_15ep", json.loads((sum_dir / "summary.json").read_text()))])
    assert res_img.size == (1280, 720)

    out_mp4 = tmp_path / "compiled.mp4"
    prev_dir = tmp_path / "previews"
    rc = build_demo_video.main(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(out_mp4),
            "--fps",
            "10",
            "--target-duration",
            "12",
            "--save-preview-dir",
            str(prev_dir),
        ]
    )
    assert rc == 0
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert (prev_dir / "title_card_preview.png").exists()
    assert (prev_dir / "annotated_clip_preview.png").exists()

    reader = imageio.get_reader(str(out_mp4))
    assert reader.count_frames() >= 50
    meta = reader.get_meta_data()
    assert meta.get("size") == (1280, 720)
    reader.close()

    # --strict-duration rejects videos outside [min_duration, max_duration]
    with pytest.raises(ValueError, match="outside the required"):
        build_demo_video.main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / "strict_fail.mp4"),
                "--fps",
                "10",
                "--strict-duration",
                "--min-duration",
                "120",
                "--max-duration",
                "180",
            ]
        )


def test_build_demo_video_strict_emitted_frames_and_exact_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reproduce Codex's exact P1-B & P1-C cases with fast in-memory mock writer & frames:
    # 924 frames @ 20fps with 3 recovery freezes under default auto-pacing + strict_duration=True
    dummy_frames = [np.zeros((16, 32, 3), dtype=np.uint8)] * 924
    monkeypatch.setattr(build_demo_video, "_read_video_frames", lambda p: (dummy_frames, 20.0))
    monkeypatch.setattr(build_demo_video, "render_title_card", lambda **kw: np.zeros((16, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(build_demo_video, "render_chapter_card", lambda *a, **kw: np.zeros((16, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(build_demo_video, "render_annotated_frame", lambda **kw: np.zeros((16, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(build_demo_video, "render_results_card", lambda *a, **kw: np.zeros((16, 32, 3), dtype=np.uint8))

    emitted = {"count": 0}

    class FakeWriter:
        def append_data(self, _arr):
            emitted["count"] += 1

        def close(self):
            pass

    monkeypatch.setattr(build_demo_video.imageio, "get_writer", lambda *a, **kw: FakeWriter())

    events = [
        {"step": 0, "stage": "visual_grounding", "plan": {"target_name": "can", "goal_name": "basket"}},
        {"step": 1, "stage": "verify_grasp", "attempt": 1, "vlm_verdict": {"status": "MISSED_GRASP", "reason": "miss"}},
        {"step": 2, "stage": "recovery_action", "attempt": 1, "action": "OPEN_LIFT_REALIGN_RETRY"},
        {"step": 3, "stage": "verify_grasp", "attempt": 2, "vlm_verdict": {"status": "WRONG_OBJECT", "reason": "wrong"}},
        {"step": 4, "stage": "recovery_action", "attempt": 2, "action": "OPEN_LIFT_REALIGN_RETRY"},
        {"step": 5, "stage": "verify_grasp", "attempt": 3, "vlm_verdict": {"status": "GRASPED", "reason": "ok"}},
        {"step": 6, "stage": "verify_place", "cycle": 1, "vlm_verdict": {"status": "PLACED_SUCCESS", "reason": "done"}},
    ]
    clip = build_demo_video.ClipEntry(
        video_path=tmp_path / "fake.mp4",
        title="P1-C Probe",
        chapter_badge="CH 01",
        events=events,
        episode_meta={"episode_idx": 1, "seed": 0, "stage_score": 100},
    )
    stats = build_demo_video.compile_demo_video(
        clips=[clip],
        results=[],
        out_mp4=tmp_path / "out.mp4",
        fps=20,
        target_duration=150.0,
        min_duration=120.0,
        max_duration=180.0,
        strict_duration=True,
    )
    assert stats["total_frames"] == emitted["count"]
    assert 120.0 <= emitted["count"] / 20.0 <= 180.0
