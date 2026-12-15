"""RUA-inspired Closed-Loop VLM Control & Failure Recovery Agent."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from control.motion_primitives import MotionPrimitives
from control.vlm_client import VLMClient, VLMConfig, stitch_views
from env.base import TabletopEnv


@dataclass
class AgentConfig:
    mode: str = "closed_loop"           # "closed_loop" | "open_loop"
    max_grasp_retries: int = 3
    max_total_steps: int = 12
    # Controllable first-grasp XY offset perturbation (meters) to test missed-grasp recovery
    first_grasp_offset_xy: tuple[float, float] = (0.0, 0.0)
    # Optional Gaussian perception noise (meters) on subsequent attempts
    perception_noise_std_m: float = 0.004


@dataclass
class EpisodeResult:
    episode_idx: int
    seed: int
    backend: str
    task_name: str
    instruction: str
    mode: str
    camera_mode: str
    friction_scale: float
    first_grasp_offset_xy: List[float]
    success: bool
    grasped_target: bool
    stage_score: int
    steps: int
    vlm_calls: int
    recovery_triggers: int
    recovery_successes: int
    failure_reason: str
    duration_sec: float
    raw_log_path: str = ""
    video_path: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("events", None)
        return d


def export_dual_camera_video(frames: list, out_mp4: Path, fps: int = 20) -> str:
    """Save recorded (global_rgb, wrist_rgb, label) frames to a side-by-side H.264 MP4."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    total = len(frames)
    for idx, (g_rgb, w_rgb, label) in enumerate(frames):
        im0 = Image.fromarray(g_rgb).convert("RGB")
        im1 = Image.fromarray(w_rgb).convert("RGB")
        if im1.size != im0.size:
            im1 = im1.resize(im0.size)
        w, h = im0.size
        canvas = Image.new("RGB", (w * 2, h + 30), (20, 20, 24))
        canvas.paste(im0, (0, 30))
        canvas.paste(im1, (w, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 7), f"Global (agentview) | {idx+1}/{total}", fill=(235, 235, 235))
        draw.text((w + 8, 7), f"Wrist (eye_in_hand) | stage: {label}", fill=(120, 235, 160))
        writer.append_data(np.array(canvas))
    writer.close()
    return str(out_mp4)


class ClosedLoopAgent:
    """High-level VLM planner & visual verifier coupled with low-level OSC motion primitives."""

    def __init__(self, env: TabletopEnv, vlm: VLMClient, config: AgentConfig):
        self.env = env
        self.vlm = vlm
        self.config = config
        self.motion = MotionPrimitives(env)

    def _resolve_body_name(self, proposed: str, available: List[str], fallback_keywords: tuple[str, ...]) -> str:
        if proposed in available:
            return proposed
        low = proposed.lower()
        for name in available:
            if low in name.lower() or name.lower() in low:
                return name
        for kw in fallback_keywords:
            for name in available:
                if kw in name.lower():
                    return name
        return available[0]

    def run_episode(
        self,
        episode_idx: int,
        seed: int,
        task_name: str,
        log_path: Path,
        video_path: Optional[Path] = None,
        save_keyframes_dir: Optional[Path] = None,
    ) -> EpisodeResult:
        t0 = time.time()
        rng = np.random.default_rng(seed + 1000)
        start_vlm_calls = self.vlm.call_count
        events: List[Dict[str, Any]] = []

        obs = self.env.reset(seed=seed)
        available_objs = sorted(obs.objects_pos.keys())

        # Step 1: High-level VLM task decomposition
        plan = self.vlm.decompose_task(obs.instruction, obs.global_rgb, obs.wrist_rgb, available_objs)
        target_body = self._resolve_body_name(
            str(plan.get("target_object", "")), available_objs, ("soup", "butter", "milk", "bowl", "block")
        )
        goal_body = self._resolve_body_name(
            str(plan.get("goal_container", "")), available_objs, ("basket", "plate", "box", "drawer")
        )
        events.append({
            "step": 0,
            "stage": "plan",
            "plan": plan,
            "resolved_target": target_body,
            "resolved_goal": goal_body,
        })

        steps = 0
        recovery_triggers = 0
        recovery_successes = 0
        grasped_ever = False
        failure_reason = ""

        # Step 2: Grasp loop with closed-loop visual verification & recovery
        max_attempts = 1 if self.config.mode == "open_loop" else (1 + self.config.max_grasp_retries)
        grasp_confirmed = False
        had_recovery_attempt = False

        for attempt in range(1, max_attempts + 1):
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            obs = self.env.get_observation()
            target_xyz = obs.objects_pos[target_body].copy()

            # Apply controllable XY offset on attempt 1 (or small perception noise on retries)
            if attempt == 1:
                offset_xy = np.array(self.config.first_grasp_offset_xy, dtype=np.float64)
            else:
                offset_xy = rng.normal(0.0, self.config.perception_noise_std_m, size=2)

            steps += 1
            obs = self.motion.approach_grasp_and_lift(
                target_xyz=target_xyz,
                offset_xy=offset_xy,
                clearance_z=0.30,
                grasp_z_offset=0.015,
                label_prefix=f"grasp_a{attempt}",
            )
            sim_grasped, _ = self.env.check_stage(target_body=target_body)
            if sim_grasped:
                grasped_ever = True

            if save_keyframes_dir is not None:
                save_keyframes_dir.mkdir(parents=True, exist_ok=True)
                stitch_views(obs.global_rgb, obs.wrist_rgb, self.vlm.config.camera_mode).save(
                    save_keyframes_dir / f"ep{episode_idx:02d}_after_grasp_a{attempt}.png"
                )

            if self.config.mode == "open_loop":
                events.append({
                    "step": steps,
                    "stage": "after_grasp_open_loop",
                    "attempt": attempt,
                    "offset_xy": offset_xy.tolist(),
                    "sim_grasped": sim_grasped,
                })
                grasp_confirmed = True  # open-loop proceeds blindly without checking
                break

            # Closed-loop VLM visual inspection
            verdict = self.vlm.verify_state(
                instruction=obs.instruction,
                stage="after_grasp",
                global_rgb=obs.global_rgb,
                wrist_rgb=obs.wrist_rgb,
                target_name=target_body,
                goal_name=goal_body,
                attempt=attempt,
            )
            needs_rec = bool(verdict.get("needs_recovery")) or str(verdict.get("status", "")).upper() != "GRASPED"
            events.append({
                "step": steps,
                "stage": "verify_grasp",
                "attempt": attempt,
                "offset_xy": offset_xy.tolist(),
                "sim_grasped": sim_grasped,
                "vlm_verdict": verdict,
                "needs_recovery": needs_rec,
            })

            if not needs_rec:
                grasp_confirmed = True
                if had_recovery_attempt and sim_grasped:
                    recovery_successes += 1
                break

            # Trigger explicit recovery action
            recovery_triggers += 1
            had_recovery_attempt = True
            steps += 1
            self.motion.release_and_reset_pose(clearance_z=0.30)
            events.append({
                "step": steps,
                "stage": "recovery_action",
                "attempt": attempt,
                "action": verdict.get("recovery_action", "OPEN_LIFT_REALIGN_RETRY"),
            })
            if attempt == max_attempts:
                failure_reason = str(verdict.get("status") or "MAX_GRASP_RETRIES_EXCEEDED")

        # Step 3: Transport & Place (if grasp confirmed or open-loop)
        if grasp_confirmed and steps < self.config.max_total_steps:
            obs = self.env.get_observation()
            goal_xyz = obs.objects_pos[goal_body].copy()
            steps += 1
            obs = self.motion.transport_and_place(
                goal_xyz=goal_xyz,
                clearance_z=0.32,
                release_z_offset=0.11,
                label_prefix="place",
            )
            if save_keyframes_dir is not None:
                save_keyframes_dir.mkdir(parents=True, exist_ok=True)
                stitch_views(obs.global_rgb, obs.wrist_rgb, self.vlm.config.camera_mode).save(
                    save_keyframes_dir / f"ep{episode_idx:02d}_after_place.png"
                )
            if self.config.mode == "closed_loop":
                place_verdict = self.vlm.verify_state(
                    instruction=obs.instruction,
                    stage="after_place",
                    global_rgb=obs.global_rgb,
                    wrist_rgb=obs.wrist_rgb,
                    target_name=target_body,
                    goal_name=goal_body,
                    attempt=1,
                )
                events.append({"step": steps, "stage": "verify_place", "vlm_verdict": place_verdict})

        sim_grasped_final, success = self.env.check_stage(target_body=target_body)
        grasped_ever = grasped_ever or sim_grasped_final
        stage_score = 100 if success else (50 if grasped_ever else 0)
        if not success and not failure_reason:
            failure_reason = "MISSED_GRASP_OPEN_LOOP" if (self.config.mode == "open_loop" and not grasped_ever) else "PLACE_OR_SLIP_FAILURE"

        # Save raw episode JSONL log
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

        saved_video = ""
        if video_path is not None and self.env.recorded_frames:
            saved_video = export_dual_camera_video(self.env.recorded_frames, video_path, fps=20)

        return EpisodeResult(
            episode_idx=episode_idx,
            seed=seed,
            backend=self.env.config.backend,
            task_name=task_name,
            instruction=obs.instruction,
            mode=self.config.mode,
            camera_mode=self.vlm.config.camera_mode,
            friction_scale=self.env.config.friction_scale,
            first_grasp_offset_xy=list(self.config.first_grasp_offset_xy),
            success=success,
            grasped_target=grasped_ever,
            stage_score=stage_score,
            steps=steps,
            vlm_calls=self.vlm.call_count - start_vlm_calls,
            recovery_triggers=recovery_triggers,
            recovery_successes=recovery_successes,
            failure_reason="" if success else failure_reason,
            duration_sec=round(time.time() - t0, 2),
            raw_log_path=str(log_path),
            video_path=saved_video,
            events=events,
        )
