"""Pure RGB-D Visual Closed-Loop Control & Failure Recovery Agent (zero ground-truth coordinates)."""

from __future__ import annotations

import json
import os
import resource
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from control.motion_primitives import MotionPrimitives
from control.vision_estimator import unproject_norm_xy_to_world
from control.vlm_client import VLMClient, stitch_views
from env.base import Observation, TabletopEnv


@dataclass
class AgentConfig:
    mode: str = "closed_loop"  # "closed_loop" | "open_loop"
    wrist_servo: bool = False  # Enable pre-grasp wrist-camera fine XY alignment
    max_grasp_retries: int = 3
    max_place_retries: int = 1
    max_total_steps: int = 15
    # Controllable first-grasp XY offset perturbation (meters) for stress testing
    first_grasp_offset_xy: tuple[float, float] = (0.0, 0.0)
    surface_depth_offset_m: float = 0.025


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
    wrist_servo_adjustments: int = 0
    failure_reason: str = ""
    duration_sec: float
    # Extended telemetry (speed, tokens, hardware provenance)
    vlm_time_sec: float = 0.0
    sim_time_sec: float = 0.0
    vlm_latency_mean_s: float = 0.0
    vlm_latency_p50_s: float = 0.0
    vlm_latency_p95_s: float = 0.0
    vlm_latency_max_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    image_upload_kb: float = 0.0
    sim_frames_recorded: int = 0
    peak_rss_mb: float = 0.0
    model_name: str = ""
    render_backend: str = ""
    hostname: str = ""
    raw_log_path: str = ""
    video_path: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("events", None)
        return d


def export_dual_camera_video(frames: list, out_mp4: Path, fps: int = 20) -> str:
    """Save recorded (global_rgb, wrist_rgb, label, subtitle) frames to an H.264 MP4 with live VLM caption bar."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    total = len(frames)
    for idx, frame in enumerate(frames):
        g_rgb, w_rgb, label = frame[0], frame[1], frame[2]
        subtitle = frame[3] if len(frame) > 3 else ""
        im0 = Image.fromarray(g_rgb).convert("RGB")
        im1 = Image.fromarray(w_rgb).convert("RGB")
        if im1.size != im0.size:
            im1 = im1.resize(im0.size)
        w, h = im0.size
        top_h, bot_h = 28, 34
        canvas = Image.new("RGB", (w * 2, h + top_h + bot_h), (20, 20, 24))
        canvas.paste(im0, (0, top_h))
        canvas.paste(im1, (w, top_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), f"Global (RGB-D) | {idx+1}/{total}", fill=(235, 235, 235))
        draw.text((w + 8, 6), f"Wrist (eye_in_hand) | {label}", fill=(120, 235, 160))
        sub_text = (subtitle or "VLM closed-loop active")[:92]
        sub_color = (255, 185, 95) if ("MISSED" in sub_text or "RECOVERY" in sub_text or "DROPPED" in sub_text) else (190, 230, 255)
        draw.text((8, top_h + h + 9), sub_text, fill=sub_color)
        writer.append_data(np.array(canvas))
    writer.close()
    return str(out_mp4)


class ClosedLoopAgent:
    """Zero-cheat RGB-D VLM planner, visual verifier, and recovery state machine."""

    def __init__(self, env: TabletopEnv, vlm: VLMClient, config: AgentConfig):
        self.env = env
        self.vlm = vlm
        self.config = config
        self.motion = MotionPrimitives(env)

    def _unproject(self, obs: Observation, xy_norm: List[float], surface_offset_m: float) -> np.ndarray:
        is_rot180 = self.env.config.backend == "libero"
        return unproject_norm_xy_to_world(
            x_norm=float(xy_norm[0]),
            y_norm=float(xy_norm[1]),
            depth_up_m=obs.global_depth_m,
            K=obs.global_intrinsic,
            T_w_c=obs.global_extrinsic,
            surface_offset_m=surface_offset_m,
            is_upright_rotated_180=is_rot180,
        )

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
        self.vlm.reset_stats()
        events: List[Dict[str, Any]] = []

        obs = self.env.reset(seed=seed)
        self.env.set_video_subtitle("VLM: Grounding target & goal from gridded RGB-D image...")

        # Step 1: Pure visual grounding from RGB + Depth (ZERO simulator object poses!)
        plan = self.vlm.ground_scene(obs.instruction, obs.global_rgb, obs.wrist_rgb)
        target_name = str(plan.get("target_name") or "target object")
        goal_name = str(plan.get("goal_name") or "goal container")
        target_xy_norm = plan.get("target_xy_norm") or [50.0, 50.0]
        goal_xy_norm = plan.get("goal_xy_norm") or [50.0, 50.0]

        target_xyz = self._unproject(obs, target_xy_norm, surface_offset_m=self.config.surface_depth_offset_m)
        goal_xyz = self._unproject(obs, goal_xy_norm, surface_offset_m=0.04)

        events.append({
            "step": 0,
            "stage": "visual_grounding",
            "plan": plan,
            "est_target_xyz": [round(float(v), 4) for v in target_xyz],
            "est_goal_xyz": [round(float(v), 4) for v in goal_xyz],
        })

        steps = 0
        recovery_triggers = 0
        recovery_successes = 0
        wrist_servo_adjustments = 0
        grasped_ever = False
        failure_reason = ""

        max_place_cycles = 1 if self.config.mode == "open_loop" else (1 + self.config.max_place_retries)

        for place_cycle in range(1, max_place_cycles + 1):
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            # Step 2: Grasp loop with pure visual verification & RGB-D re-grounding recovery
            max_grasp_attempts = 1 if self.config.mode == "open_loop" else (1 + self.config.max_grasp_retries)
            grasp_confirmed = False
            had_grasp_recovery = False

            for attempt in range(1, max_grasp_attempts + 1):
                if steps >= self.config.max_total_steps:
                    failure_reason = "MAX_STEPS_EXCEEDED"
                    break

                offset_xy = (
                    np.array(self.config.first_grasp_offset_xy, dtype=np.float64)
                    if (place_cycle == 1 and attempt == 1)
                    else np.zeros(2, dtype=np.float64)
                )

                # Optional Wrist Visual Servoing: hover above target, refine XY from wrist crosshair before grasping
                if (
                    self.config.wrist_servo
                    and self.config.mode == "closed_loop"
                    and self.vlm.config.camera_mode == "both"
                    and not (place_cycle == 1 and attempt == 1 and float(np.linalg.norm(offset_xy)) > 1e-4)
                ):
                    self.env.set_video_subtitle(f"Wrist Servo: Fine-aligning above {target_name}...")
                    self.motion.move_above_avoiding_obstacles(
                        target_xyz[:2], clearance_z=0.24, gripper=-1.0, label=f"servo_hover_a{attempt}"
                    )
                    obs_w = self.env.get_observation()
                    servo = self.vlm.wrist_align(obs_w.instruction, target_name, obs_w.wrist_rgb)
                    wxy = servo.get("target_wrist_xy_norm")
                    if servo.get("visible") and not servo.get("aligned") and isinstance(wxy, list) and len(wxy) == 2:
                        # Calibrated robot0_eye_in_hand axes: +u (right) = -Y_world, +v (down) = -X_world
                        du = (float(wxy[0]) - 50.0) / 100.0
                        dv = (float(wxy[1]) - 50.0) / 100.0
                        dx_w = float(np.clip(-dv * 0.16, -0.045, 0.045))
                        dy_w = float(np.clip(-du * 0.16, -0.045, 0.045))
                        target_xyz[0] += dx_w
                        target_xyz[1] += dy_w
                        wrist_servo_adjustments += 1
                        events.append({
                            "step": steps,
                            "stage": "wrist_visual_servo",
                            "attempt": attempt,
                            "servo": servo,
                            "delta_world_xy": [round(dx_w, 4), round(dy_w, 4)],
                            "refined_target_xyz": [round(float(v), 4) for v in target_xyz],
                        })

                self.env.set_video_subtitle(
                    f"Action: Grasp attempt #{attempt} -> est ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f})"
                )
                steps += 1
                obs = self.motion.approach_grasp_and_lift(
                    target_xyz=target_xyz,
                    offset_xy=offset_xy,
                    clearance_z=0.30,
                    grasp_z_offset=0.0,
                    label_prefix=f"grasp_c{place_cycle}_a{attempt}",
                )
                sim_lifted, _ = self.env.check_stage()
                if sim_lifted:
                    grasped_ever = True

                if save_keyframes_dir is not None:
                    save_keyframes_dir.mkdir(parents=True, exist_ok=True)
                    stitch_views(obs.global_rgb, obs.wrist_rgb, self.vlm.config.camera_mode, with_grid=True).save(
                        save_keyframes_dir / f"ep{episode_idx:02d}_c{place_cycle}_grasp_a{attempt}.png"
                    )

                if self.config.mode == "open_loop":
                    events.append({
                        "step": steps,
                        "stage": "after_grasp_open_loop",
                        "attempt": attempt,
                        "est_target_xyz": [round(float(v), 4) for v in target_xyz],
                        "offset_xy": offset_xy.tolist(),
                        "sim_lifted": sim_lifted,
                    })
                    grasp_confirmed = True
                    break

                verdict = self.vlm.verify_state(
                    instruction=obs.instruction,
                    stage="after_grasp",
                    global_rgb=obs.global_rgb,
                    wrist_rgb=obs.wrist_rgb,
                    target_name=target_name,
                    goal_name=goal_name,
                    attempt=attempt,
                )
                status_str = str(verdict.get("status", "")).upper()
                needs_rec = bool(verdict.get("needs_recovery")) or status_str != "GRASPED"
                events.append({
                    "step": steps,
                    "stage": "verify_grasp",
                    "attempt": attempt,
                    "est_target_xyz": [round(float(v), 4) for v in target_xyz],
                    "offset_xy": offset_xy.tolist(),
                    "sim_lifted": sim_lifted,
                    "vlm_verdict": verdict,
                    "needs_recovery": needs_rec,
                })

                if not needs_rec:
                    self.env.set_video_subtitle(f"VLM: {status_str} -> Proceeding to place in {goal_name}")
                    grasp_confirmed = True
                    if had_grasp_recovery and sim_lifted:
                        recovery_successes += 1
                    break

                # Trigger explicit visual recovery
                recovery_triggers += 1
                had_grasp_recovery = True
                rec_act = str(verdict.get("recovery_action") or "OPEN_LIFT_REALIGN_RETRY")
                self.env.set_video_subtitle(f"VLM: {status_str} -> RECOVERY ({rec_act})")
                steps += 1
                obs = self.motion.release_and_reset_pose(clearance_z=0.30)

                # Re-ground on standalone gridded Global View after resetting arm so X=0..100 is never halved
                reground = self.vlm.ground_scene(obs.instruction, obs.global_rgb, obs.wrist_rgb)
                refined_xy = reground.get("target_xy_norm")
                if isinstance(refined_xy, list) and len(refined_xy) == 2:
                    target_xyz = self._unproject(obs, refined_xy, surface_offset_m=self.config.surface_depth_offset_m)
                events.append({
                    "step": steps,
                    "stage": "recovery_action",
                    "attempt": attempt,
                    "action": rec_act,
                    "refined_target_xy_norm": refined_xy,
                    "updated_est_target_xyz": [round(float(v), 4) for v in target_xyz],
                })
                if attempt == max_grasp_attempts:
                    failure_reason = status_str or "MAX_GRASP_RETRIES_EXCEEDED"

            if not grasp_confirmed:
                break

            # Step 3: Transport & Place
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            steps += 1
            self.env.set_video_subtitle(f"Action: Carrying & placing into {goal_name}")
            obs = self.motion.transport_and_place(
                goal_xyz=goal_xyz,
                clearance_z=0.32,
                release_z_offset=0.11,
                label_prefix=f"place_c{place_cycle}",
            )
            if save_keyframes_dir is not None:
                save_keyframes_dir.mkdir(parents=True, exist_ok=True)
                stitch_views(obs.global_rgb, obs.wrist_rgb, self.vlm.config.camera_mode, with_grid=True).save(
                    save_keyframes_dir / f"ep{episode_idx:02d}_c{place_cycle}_after_place.png"
                )

            if self.config.mode == "open_loop":
                break

            place_verdict = self.vlm.verify_state(
                instruction=obs.instruction,
                stage="after_place",
                global_rgb=obs.global_rgb,
                wrist_rgb=obs.wrist_rgb,
                target_name=target_name,
                goal_name=goal_name,
                attempt=place_cycle,
            )
            p_status = str(place_verdict.get("status", "")).upper()
            p_needs_rec = bool(place_verdict.get("needs_recovery")) or p_status != "PLACED_SUCCESS"
            events.append({
                "step": steps,
                "stage": "verify_place",
                "cycle": place_cycle,
                "vlm_verdict": place_verdict,
                "needs_recovery": p_needs_rec,
            })

            if not p_needs_rec:
                self.env.set_video_subtitle(f"VLM: {p_status} -> Task complete!")
                break

            # Place failure recovery: re-ground target from latest RGB-D and retry cycle
            if place_cycle < max_place_cycles and steps < self.config.max_total_steps:
                recovery_triggers += 1
                self.env.set_video_subtitle(f"VLM: {p_status} -> RECOVERY (re-grasp & re-place)")
                refined_xy = place_verdict.get("refined_target_xy_norm")
                if isinstance(refined_xy, list) and len(refined_xy) == 2:
                    target_xyz = self._unproject(obs, refined_xy, surface_offset_m=self.config.surface_depth_offset_m)
            else:
                failure_reason = p_status or "PLACE_FAILURE"

        sim_lifted_final, success = self.env.check_stage()
        grasped_ever = grasped_ever or sim_lifted_final
        stage_score = 100 if success else (50 if grasped_ever else 0)
        if not success and not failure_reason:
            failure_reason = "MISSED_GRASP_OPEN_LOOP" if (self.config.mode == "open_loop" and not grasped_ever) else "TASK_INCOMPLETE"

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

        saved_video = ""
        if video_path is not None and self.env.recorded_frames:
            saved_video = export_dual_camera_video(self.env.recorded_frames, video_path, fps=20)

        total_dur = round(time.time() - t0, 3)
        vstats = self.vlm.get_stats_summary()
        sim_dur = round(max(0.0, total_dur - vstats["vlm_time_sec"]), 3)
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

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
            vlm_calls=vstats["vlm_calls"],
            recovery_triggers=recovery_triggers,
            recovery_successes=recovery_successes,
            wrist_servo_adjustments=wrist_servo_adjustments,
            failure_reason="" if success else failure_reason,
            duration_sec=total_dur,
            vlm_time_sec=vstats["vlm_time_sec"],
            sim_time_sec=sim_dur,
            vlm_latency_mean_s=vstats["vlm_latency_mean_s"],
            vlm_latency_p50_s=vstats["vlm_latency_p50_s"],
            vlm_latency_p95_s=vstats["vlm_latency_p95_s"],
            vlm_latency_max_s=vstats["vlm_latency_max_s"],
            prompt_tokens=vstats["prompt_tokens"],
            completion_tokens=vstats["completion_tokens"],
            cached_tokens=vstats["cached_tokens"],
            reasoning_tokens=vstats["reasoning_tokens"],
            total_tokens=vstats["total_tokens"],
            image_upload_kb=vstats["image_upload_kb"],
            sim_frames_recorded=len(self.env.recorded_frames),
            peak_rss_mb=peak_rss_mb,
            model_name=self.vlm.config.model,
            render_backend=os.environ.get("MUJOCO_GL", "default"),
            hostname=socket.gethostname(),
            raw_log_path=str(log_path),
            video_path=saved_video,
            events=events,
        )
