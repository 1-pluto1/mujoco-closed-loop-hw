"""Pure RGB-D Visual Closed-Loop Control & Failure Recovery Agent (zero ground-truth coordinates)."""

from __future__ import annotations

import json
import math
import os
import re
try:
    import resource
except ImportError:  # Non-Unix platforms (e.g. Windows)
    resource = None  # type: ignore[assignment]
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    # Controllable seeded Gaussian XY perturbation (meters) on IK grasp execution
    grasp_noise_std_m: float = 0.0
    surface_depth_offset_m: float = 0.025
    # Calibrated wrist-camera visual servoing parameters (default: LIBERO robot0_eye_in_hand).
    # `wrist_servo_axis_map` holds (dx_from_dv_multiplier, dy_from_du_multiplier) on fixed dv->X, du->Y mapping.
    wrist_servo_scale_m: float = 0.16
    wrist_servo_max_delta_m: float = 0.045
    wrist_servo_axis_map: tuple[float, float] = (-1.0, -1.0)
    wrist_servo_calibrated_backends: tuple[str, ...] = ("libero",)
    # Closed-loop robustness enhancements (zero privileged state; purely proprioception & retry memory)
    enable_slip_detection: bool = True
    enable_anti_stuck_exploration: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.grasp_noise_std_m) or self.grasp_noise_std_m < 0.0:
            raise ValueError(f"grasp_noise_std_m must be finite and >= 0, got {self.grasp_noise_std_m!r}")
        if not math.isfinite(self.wrist_servo_scale_m) or self.wrist_servo_scale_m <= 0.0:
            raise ValueError(f"wrist_servo_scale_m must be finite and > 0, got {self.wrist_servo_scale_m!r}")
        if not math.isfinite(self.wrist_servo_max_delta_m) or self.wrist_servo_max_delta_m < 0.0:
            raise ValueError(
                f"wrist_servo_max_delta_m must be finite and >= 0, got {self.wrist_servo_max_delta_m!r}"
            )
        if len(self.wrist_servo_axis_map) != 2 or not all(
            isinstance(v, (int, float)) and math.isfinite(float(v)) for v in self.wrist_servo_axis_map
        ):
            raise ValueError(
                f"wrist_servo_axis_map must be a 2-tuple of finite numbers, got {self.wrist_servo_axis_map!r}"
            )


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
    sim_steps: int = 0
    failure_reason: str = ""
    duration_sec: float = 0.0
    mass_scale: float = 1.0
    shuffle_objects: bool = True
    grasp_noise_std_m: float = 0.0
    wrist_servo: bool = False
    init_layout: Dict[str, Any] = field(default_factory=dict)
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


_BADGE_STYLES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = {
    "PLAN": ((24, 58, 98), (56, 189, 248), (210, 240, 255)),
    "GRASP": ((30, 58, 138), (96, 165, 250), (224, 238, 255)),
    "WRIST SERVO": ((19, 78, 74), (45, 212, 191), (204, 251, 241)),
    "RECOVERY": ((124, 45, 18), (251, 146, 60), (255, 232, 205)),
    "PLACE": ((49, 46, 129), (129, 140, 248), (224, 231, 255)),
    "SUCCESS": ((20, 83, 45), (74, 222, 128), (220, 252, 231)),
    "OPEN-LOOP": ((76, 29, 149), (167, 139, 250), (237, 233, 254)),
}


def _load_hud_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _parse_badge_and_body(subtitle: str, label: str, mode: str) -> Tuple[str, str]:
    text = (subtitle or "").strip()
    m = re.match(r"^\[([A-Z0-9 _-]+)\]\s*(.*)$", text)
    if m:
        raw_tag = m.group(1).strip().upper()
        body = m.group(2).strip()
        if raw_tag in _BADGE_STYLES:
            return raw_tag, body or text

    upper_sub = text.upper()
    upper_lbl = (label or "").upper()
    if any(k in upper_sub for k in ("RECOVERY", "MISSED", "DROPPED", "STILL_HOLDING", "WRONG_OBJECT", "MISALIGNED")):
        tag = "RECOVERY"
    elif "WRIST SERVO" in upper_sub or "SERVO" in upper_lbl:
        tag = "WRIST SERVO"
    elif "PLACED_SUCCESS" in upper_sub or "COMPLETE" in upper_sub or "SUCCESS" in upper_sub:
        tag = "SUCCESS"
    elif str(mode).lower() == "open_loop" or "OPEN-LOOP" in upper_sub:
        tag = "OPEN-LOOP"
    elif "GROUNDING" in upper_sub or "TARGET:" in upper_sub or "PLAN" in upper_sub:
        tag = "PLAN"
    elif "CARRY" in upper_sub or "PLAC" in upper_sub or "PLACE" in upper_lbl:
        tag = "PLACE"
    elif "GRASP" in upper_sub or "GRASP" in upper_lbl:
        tag = "GRASP"
    else:
        tag = "OPEN-LOOP" if str(mode).lower() == "open_loop" else "PLAN"
    default_body = "Open-loop rollout initialized" if str(mode).lower() == "open_loop" else "VLM closed-loop control active"
    return tag, text or default_body


def _wrap_text_to_width(draw: Any, text: str, font: Any, max_width: int, max_lines: int = 2) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = words[0]
    for word in words[1:]:
        cand = f"{cur} {word}"
        if draw.textlength(cand, font=font) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = word
            if len(lines) >= max_lines:
                break
    if len(lines) < max_lines:
        lines.append(cur)
    elif words:
        # Ensure final line fits cleanly with ellipsis if truncated
        last = lines[-1]
        if draw.textlength(last + "...", font=font) <= max_width:
            lines[-1] = last + "..."
        else:
            while len(last) > 3 and draw.textlength(last + "...", font=font) > max_width:
                last = last[:-1]
            lines[-1] = last.rstrip() + "..."
    for i, ln in enumerate(lines):
        if draw.textlength(ln, font=font) > max_width:
            trimmed = ln
            while len(trimmed) > 3 and draw.textlength(trimmed + "...", font=font) > max_width:
                trimmed = trimmed[:-1]
            lines[i] = trimmed.rstrip() + "..."
    return lines[:max_lines]


def render_hud_frame(
    g_rgb: np.ndarray,
    w_rgb: np.ndarray,
    label: str,
    subtitle: str,
    idx: int,
    total: int,
    meta: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render one dual-camera frame with crisp header bar, progress pill, badge, and 2-line caption."""
    from PIL import Image, ImageDraw

    im0 = Image.fromarray(g_rgb).convert("RGB")
    im1 = Image.fromarray(w_rgb).convert("RGB")
    if im1.size != im0.size:
        im1 = im1.resize(im0.size, Image.Resampling.BILINEAR)
    w, h = im0.size
    canvas_w = w * 2
    top_h = 44
    bot_h = 68 if h % 2 == 0 else 69  # Keep total height even for H.264 yuv420p
    canvas_h = top_h + h + bot_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
    canvas.paste(im0, (0, top_h))
    canvas.paste(im1, (w, top_h))
    draw = ImageDraw.Draw(canvas)

    compact = canvas_w < 640
    font_hdr = _load_hud_font(12 if compact else 14)
    font_pill = _load_hud_font(10 if compact else 12)
    font_badge = _load_hud_font(11 if compact else 12)
    font_sub = _load_hud_font(12 if compact else 13)
    font_tiny = _load_hud_font(10 if compact else 11)

    # Top header bar (44px)
    draw.rectangle([(0, 0), (canvas_w - 1, top_h - 1)], fill=(18, 22, 30))
    draw.line([(0, top_h - 1), (canvas_w - 1, top_h - 1)], fill=(52, 62, 80), width=1)
    draw.line([(w, 4), (w, 21)], fill=(64, 76, 98), width=1)
    draw.line([(w, top_h), (w, top_h + h - 1)], fill=(52, 62, 80), width=1)

    draw.text((10, 4), "Global RGB-D (Third-Person)", fill=(235, 240, 248), font=font_hdr)
    draw.text((w + 10, 4), "Wrist Camera (Eye-in-Hand)", fill=(130, 235, 165), font=font_hdr)

    m = meta or {}
    ep_idx = int(m.get("episode_idx", 1))
    seed = int(m.get("seed", 0))
    mode_raw = str(m.get("mode", "closed_loop"))
    mode_str = "OPEN-LOOP" if mode_raw == "open_loop" else "CLOSED-LOOP"
    pill_text = f"Ep{ep_idx:02d} | Seed {seed} | {mode_str} | {idx + 1}/{max(total, 1)}"
    pill_w = int(math.ceil(draw.textlength(pill_text, font=font_pill))) + 14
    pill_x2 = canvas_w - 8
    pill_x1 = max(8, pill_x2 - pill_w)
    draw.rounded_rectangle([(pill_x1, 22), (pill_x2, 40)], radius=6, fill=(32, 41, 58), outline=(76, 96, 128), width=1)
    draw.text((pill_x1 + 7, 25), pill_text, fill=(212, 226, 248), font=font_pill)

    task_str = str(m.get("task") or "tabletop_pick_place")
    fric = float(m.get("friction_scale", 1.0))
    mass = float(m.get("mass_scale", 1.0))
    left_info = f"{task_str} | fric={fric:.2f} mass={mass:.2f}"
    avail_info_w = max(40, pill_x1 - 18)
    while len(left_info) > 6 and draw.textlength(left_info, font=font_pill) > avail_info_w:
        left_info = left_info[:-4] + "..."
    draw.text((10, 25), left_info, fill=(156, 172, 196), font=font_pill)

    # Bottom caption bar (~68px)
    bot_y0 = top_h + h
    draw.rectangle([(0, bot_y0), (canvas_w - 1, canvas_h - 1)], fill=(18, 22, 30))
    draw.line([(0, bot_y0), (canvas_w - 1, bot_y0)], fill=(52, 62, 80), width=1)

    tag, body = _parse_badge_and_body(subtitle, label, mode_raw)
    bg_col, border_col, txt_col = _BADGE_STYLES.get(tag, _BADGE_STYLES["PLAN"])
    badge_text = f"[{tag}]"
    badge_w = max(78 if compact else 92, int(math.ceil(draw.textlength(badge_text, font=font_badge))) + 14)
    badge_x1 = 10
    badge_x2 = badge_x1 + badge_w
    draw.rounded_rectangle(
        [(badge_x1, bot_y0 + 10), (badge_x2, bot_y0 + 34)],
        radius=6,
        fill=bg_col,
        outline=border_col,
        width=1,
    )
    tb = draw.textbbox((0, 0), badge_text, font=font_badge)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    draw.text(
        (badge_x1 + (badge_w - tw) / 2.0, bot_y0 + 10 + (24 - th) / 2.0 - tb[1]),
        badge_text,
        fill=txt_col,
        font=font_badge,
    )

    step_lbl = (label or "idle")[:16]
    draw.text((badge_x1 + 2, bot_y0 + 42), step_lbl, fill=(140, 154, 176), font=font_tiny)

    text_x = badge_x2 + 12
    avail_sub_w = max(120, canvas_w - text_x - 10)
    wrapped = _wrap_text_to_width(draw, body, font_sub, avail_sub_w, max_lines=2)
    sub_color = (255, 208, 150) if tag == "RECOVERY" else ((185, 245, 205) if tag == "SUCCESS" else (228, 238, 250))
    for line_i, line_txt in enumerate(wrapped):
        draw.text((text_x, bot_y0 + 10 + line_i * 23), line_txt, fill=sub_color, font=font_sub)

    return np.array(canvas)


def export_dual_camera_video(
    frames: list,
    out_mp4: Path,
    fps: int = 20,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Save recorded (global_rgb, wrist_rgb, label, subtitle) frames to an H.264 MP4 with live HUD overlays."""
    import imageio.v2 as imageio

    if not frames:
        return ""

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=1,
    )
    total = len(frames)
    try:
        for idx, frame in enumerate(frames):
            g_rgb, w_rgb, label = frame[0], frame[1], frame[2]
            subtitle = frame[3] if len(frame) > 3 else ""
            hud_frame = render_hud_frame(g_rgb, w_rgb, str(label), str(subtitle), idx, total, meta=meta)
            writer.append_data(hud_frame)
    finally:
        writer.close()
    return str(out_mp4)


class ClosedLoopAgent:
    """Zero-cheat RGB-D VLM planner, visual verifier, and recovery state machine."""

    def __init__(self, env: TabletopEnv, vlm: VLMClient, config: AgentConfig):
        self.env = env
        self.vlm = vlm
        self.config = config
        self.motion = MotionPrimitives(env)

    @staticmethod
    def _parse_xy_norm(val: Any) -> Optional[List[float]]:
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            return None
        try:
            x, y = float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return [x, y]

    def _unproject(self, obs: Observation, xy_norm: List[float], surface_offset_m: float) -> np.ndarray:
        return unproject_norm_xy_to_world(
            x_norm=float(xy_norm[0]),
            y_norm=float(xy_norm[1]),
            depth_up_m=obs.global_depth_m,
            K=obs.global_intrinsic,
            T_w_c=obs.global_extrinsic,
            surface_offset_m=surface_offset_m,
        )

    def _sample_grasp_offset_xy(self, seed: int, place_cycle: int, attempt: int) -> np.ndarray:
        offset_xy = (
            np.array(self.config.first_grasp_offset_xy, dtype=np.float64)
            if (place_cycle == 1 and attempt == 1)
            else np.zeros(2, dtype=np.float64)
        )
        if self.config.grasp_noise_std_m > 0.0:
            ss = np.random.SeedSequence([abs(int(seed)), int(place_cycle), int(attempt), 1 if int(seed) < 0 else 0])
            rng = np.random.default_rng(ss)
            offset_xy = offset_xy + rng.normal(0.0, float(self.config.grasp_noise_std_m), size=2)
        return offset_xy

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
        init_layout: Dict[str, Any] = {}
        if hasattr(self.env, "get_private_layout_summary"):
            try:
                init_layout = dict(self.env.get_private_layout_summary() or {})
            except Exception:
                init_layout = {}

        self.env.set_video_subtitle("[PLAN] Grounding target & goal from gridded 0-100 RGB-D view...")

        # Step 1: Pure visual grounding from RGB + Depth (ZERO simulator object poses!)
        plan = self.vlm.ground_scene(obs.instruction, obs.global_rgb, obs.wrist_rgb)
        target_name = str(plan.get("target_name") or "target object")
        goal_name = str(plan.get("goal_name") or "goal container")
        target_xy_norm = self._parse_xy_norm(plan.get("target_xy_norm")) or [50.0, 50.0]
        goal_xy_norm = self._parse_xy_norm(plan.get("goal_xy_norm")) or [50.0, 50.0]

        target_xyz = self._unproject(obs, target_xy_norm, surface_offset_m=self.config.surface_depth_offset_m)
        goal_xyz = self._unproject(obs, goal_xy_norm, surface_offset_m=0.04)

        self.env.set_video_subtitle(
            f"[PLAN] Grounded {target_name} at ({target_xy_norm[0]:.0f},{target_xy_norm[1]:.0f}) -> {goal_name}"
        )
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
        had_place_recovery = False

        max_place_cycles = 1 if self.config.mode == "open_loop" else (1 + self.config.max_place_retries)
        has_intentional_first_offset = float(np.linalg.norm(self.config.first_grasp_offset_xy)) > 1e-4

        for place_cycle in range(1, max_place_cycles + 1):
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            # Step 2: Grasp loop with pure visual verification & RGB-D re-grounding recovery
            max_grasp_attempts = 1 if self.config.mode == "open_loop" else (1 + self.config.max_grasp_retries)
            grasp_confirmed = False
            had_grasp_recovery = False
            failed_grasp_xys: List[np.ndarray] = []
            last_target_xy_norm = list(target_xy_norm)
            anti_stuck_step = 0
            anti_stuck_offsets = (
                (0.012, 0.0, -0.008),
                (-0.012, 0.0, -0.008),
                (0.0, 0.012, 0.006),
                (0.0, -0.012, 0.006),
            )
            grasp_z_nudge = 0.0

            for attempt in range(1, max_grasp_attempts + 1):
                if steps >= self.config.max_total_steps:
                    failure_reason = "MAX_STEPS_EXCEEDED"
                    break

                offset_xy = self._sample_grasp_offset_xy(seed, place_cycle, attempt)

                # Optional Wrist Visual Servoing: hover above target, refine XY from wrist crosshair before grasping
                backend_name = str(getattr(self.env.config, "backend", "libero")).lower()
                if (
                    self.config.wrist_servo
                    and self.config.mode == "closed_loop"
                    and self.vlm.config.camera_mode == "both"
                    and backend_name in self.config.wrist_servo_calibrated_backends
                    and not (place_cycle == 1 and attempt == 1 and has_intentional_first_offset)
                ):
                    self.env.set_video_subtitle(
                        f"[WRIST SERVO] Fine-aligning eye-in-hand crosshair above {target_name}..."
                    )
                    self.motion.move_above_avoiding_obstacles(
                        target_xyz[:2], clearance_z=0.24, gripper=-1.0, label=f"servo_hover_a{attempt}"
                    )
                    obs_w = self.env.get_observation()
                    servo = self.vlm.wrist_align(obs_w.instruction, target_name, obs_w.wrist_rgb)
                    wxy = self._parse_xy_norm(servo.get("target_wrist_xy_norm"))
                    if servo.get("visible") and not servo.get("aligned") and wxy is not None:
                        # Configurable wrist-camera pixel->world XY mapping (LIBERO default: +u=-Y, +v=-X)
                        du = (wxy[0] - 50.0) / 100.0
                        dv = (wxy[1] - 50.0) / 100.0
                        ax_x, ax_y = self.config.wrist_servo_axis_map
                        scale = float(self.config.wrist_servo_scale_m)
                        max_d = float(self.config.wrist_servo_max_delta_m)
                        dx_w = float(np.clip(ax_x * dv * scale, -max_d, max_d))
                        dy_w = float(np.clip(ax_y * du * scale, -max_d, max_d))
                        target_xyz[0] += dx_w
                        target_xyz[1] += dy_w
                        wrist_servo_adjustments += 1
                        events.append({
                            "step": steps,
                            "stage": "wrist_visual_servo",
                            "attempt": attempt,
                            "servo": servo,
                            "calibration": {
                                "backend": backend_name,
                                "scale_m": scale,
                                "max_delta_m": max_d,
                                "axis_map": [ax_x, ax_y],
                            },
                            "delta_world_xy": [round(dx_w, 4), round(dy_w, 4)],
                            "refined_target_xyz": [round(float(v), 4) for v in target_xyz],
                        })

                if self.config.mode == "open_loop":
                    self.env.set_video_subtitle(
                        f"[OPEN-LOOP] Blind grasp attempt #{attempt} -> ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f})"
                    )
                else:
                    self.env.set_video_subtitle(
                        f"[GRASP] Attempt #{attempt} on {target_name} -> ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f})"
                    )
                steps += 1
                obs = self.motion.approach_grasp_and_lift(
                    target_xyz=target_xyz,
                    offset_xy=offset_xy,
                    clearance_z=0.30,
                    grasp_z_offset=grasp_z_nudge,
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
                    gripper_width=obs.gripper_width,
                )
                status_str = str(verdict.get("status", "")).upper()
                needs_rec = bool(verdict.get("needs_recovery")) or status_str != "GRASPED"
                events.append({
                    "step": steps,
                    "stage": "verify_grasp",
                    "attempt": attempt,
                    "est_target_xyz": [round(float(v), 4) for v in target_xyz],
                    "offset_xy": offset_xy.tolist(),
                    "gripper_width": round(float(obs.gripper_width), 4),
                    "sim_lifted": sim_lifted,
                    "vlm_verdict": verdict,
                    "needs_recovery": needs_rec,
                })

                if not needs_rec:
                    self.env.set_video_subtitle(
                        f"[GRASP] VLM verified {status_str} -> Carrying {target_name} to {goal_name}"
                    )
                    grasp_confirmed = True
                    if had_grasp_recovery and sim_lifted:
                        recovery_successes += 1
                    break

                if attempt >= max_grasp_attempts:
                    failure_reason = status_str or "MAX_GRASP_RETRIES_EXCEEDED"
                    break
                if steps >= self.config.max_total_steps:
                    failure_reason = "MAX_STEPS_EXCEEDED"
                    break

                # Record failed target coordinates for anti-stuck detection (skip intentionally offset attempt #1)
                was_intentional_offset = bool(place_cycle == 1 and attempt == 1 and has_intentional_first_offset)
                if not was_intentional_offset:
                    failed_grasp_xys.append(target_xyz[:2].copy())

                # Trigger explicit visual grasp recovery
                recovery_triggers += 1
                had_grasp_recovery = True
                rec_act = str(verdict.get("recovery_action") or "OPEN_LIFT_REALIGN_RETRY")
                vlm_reason = str(verdict.get("reason") or "")
                self.env.set_video_subtitle(
                    f"[RECOVERY] VLM detected {status_str} -> Resetting arm & re-grounding {target_name}"
                )
                steps += 1
                obs = self.motion.release_and_reset_pose(clearance_z=0.30)

                # Re-ground on standalone gridded Global View with accurate failure-memory feedback
                if was_intentional_offset:
                    fb_msg = (
                        f"Attempt #{attempt} missed due to an intentional XY perturbation offset ({status_str}); "
                        "re-verify the exact visual center of the target object on the current table."
                    )
                else:
                    fb_msg = (
                        f"Attempt #{attempt} resulted in {status_str} near grid "
                        f"[{last_target_xy_norm[0]:.1f}, {last_target_xy_norm[1]:.1f}]"
                        + (f" ({vlm_reason[:120]})" if vlm_reason else "")
                    )
                reground = self.vlm.ground_scene(obs.instruction, obs.global_rgb, obs.wrist_rgb, feedback=fb_msg)
                refined_xy = self._parse_xy_norm(reground.get("target_xy_norm"))
                if refined_xy is not None:
                    last_target_xy_norm = list(refined_xy)
                    target_xyz = self._unproject(obs, refined_xy, surface_offset_m=self.config.surface_depth_offset_m)

                # Anti-stuck exploration: if re-grounding repeats a previously failed point, apply bounded exploration nudge
                anti_stuck_applied = None
                grasp_z_nudge = 0.0
                if self.config.enable_anti_stuck_exploration and failed_grasp_xys:
                    if any(float(np.linalg.norm(target_xyz[:2] - prev_xy)) < 0.015 for prev_xy in failed_grasp_xys):
                        dx_e, dy_e, dz_e = anti_stuck_offsets[anti_stuck_step % len(anti_stuck_offsets)]
                        anti_stuck_step += 1
                        target_xyz[0] = float(np.clip(target_xyz[0] + dx_e, -0.45, 0.45))
                        target_xyz[1] = float(np.clip(target_xyz[1] + dy_e, -0.45, 0.45))
                        clamped_z = float(np.clip(target_xyz[2] + dz_e, 0.015, 0.25))
                        grasp_z_nudge = clamped_z - float(target_xyz[2])
                        anti_stuck_applied = [round(dx_e, 4), round(dy_e, 4), round(grasp_z_nudge, 4)]

                events.append({
                    "step": steps,
                    "stage": "recovery_action",
                    "cycle": place_cycle,
                    "attempt": attempt,
                    "phase": "grasp_recovery",
                    "action": rec_act,
                    "feedback": fb_msg,
                    "refined_target_xy_norm": refined_xy,
                    "anti_stuck_exploration": anti_stuck_applied,
                    "updated_est_target_xyz": [round(float(v), 4) for v in target_xyz],
                })

            if not grasp_confirmed:
                break

            # Step 3: Transport & Place
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            steps += 1
            if self.config.mode == "open_loop":
                self.env.set_video_subtitle(f"[OPEN-LOOP] Transporting & releasing into est {goal_name}")
            else:
                self.env.set_video_subtitle(f"[PLACE] Carrying {target_name} over obstacles to {goal_name}")
            slip_thresh = (
                0.006
                if (self.config.mode == "closed_loop" and self.config.enable_slip_detection and obs.gripper_width > 0.015)
                else 0.0
            )
            obs = self.motion.transport_and_place(
                goal_xyz=goal_xyz,
                clearance_z=0.32,
                release_z_offset=0.11,
                label_prefix=f"place_c{place_cycle}",
                slip_min_width=slip_thresh,
            )
            slipped_mid_carry = bool(getattr(self.motion, "last_transport_slipped", False))
            if slipped_mid_carry:
                self.env.set_video_subtitle(
                    f"[RECOVERY] Proprioception detected slip during carry -> inspecting scene"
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
                gripper_width=obs.gripper_width,
            )
            p_status = str(place_verdict.get("status", "")).upper()
            p_needs_rec = bool(place_verdict.get("needs_recovery")) or p_status != "PLACED_SUCCESS"
            events.append({
                "step": steps,
                "stage": "verify_place",
                "cycle": place_cycle,
                "slipped_during_carry": slipped_mid_carry,
                "vlm_verdict": place_verdict,
                "needs_recovery": p_needs_rec,
            })

            if not p_needs_rec:
                self.env.set_video_subtitle(
                    f"[SUCCESS] VLM verified {p_status} -> {target_name} placed in {goal_name}!"
                )
                _, sim_success_now = self.env.check_stage()
                if had_place_recovery and sim_success_now:
                    recovery_successes += 1
                    had_place_recovery = False
                break

            if place_cycle >= max_place_cycles:
                failure_reason = p_status or "PLACE_FAILURE"
                break
            if steps >= self.config.max_total_steps:
                failure_reason = "MAX_STEPS_EXCEEDED"
                break

            # Place failure recovery
            recovery_triggers += 1
            had_place_recovery = True

            if p_status == "STILL_HOLDING":
                self.env.set_video_subtitle(
                    f"[RECOVERY] VLM detected STILL_HOLDING -> Re-grounding {goal_name} & lower release retry"
                )
                reground = self.vlm.ground_scene(
                    obs.instruction,
                    obs.global_rgb,
                    obs.wrist_rgb,
                    feedback=f"Placement cycle #{place_cycle} reported STILL_HOLDING; verify exact basket center.",
                )
                refined_goal_xy = self._parse_xy_norm(reground.get("goal_xy_norm"))
                if refined_goal_xy is not None:
                    goal_xyz = self._unproject(obs, refined_goal_xy, surface_offset_m=0.04)
                events.append({
                    "step": steps,
                    "stage": "recovery_action",
                    "cycle": place_cycle,
                    "phase": "place_still_holding",
                    "action": str(place_verdict.get("recovery_action") or "RE_TRANSPORT_AND_LOWER_RELEASE"),
                    "refined_goal_xy_norm": refined_goal_xy,
                    "updated_est_goal_xyz": [round(float(v), 4) for v in goal_xyz],
                })

                # Direct recovery place retry (lower release & longer open without dropping on the table)
                steps += 1
                self.env.set_video_subtitle(
                    f"[PLACE] Recovery retry: lowering & opening gripper longer in {goal_name}"
                )
                retry_slip_thresh = (
                    0.006
                    if (self.config.enable_slip_detection and obs.gripper_width > 0.015)
                    else 0.0
                )
                env_done_before_retry = bool(getattr(self.env, "_done", False))
                sim_steps_before_retry = int(getattr(self.env, "env_step_count", 0))
                obs = self.motion.transport_and_place(
                    goal_xyz=goal_xyz,
                    clearance_z=0.32,
                    release_z_offset=0.075,
                    release_hold_steps=28,
                    label_prefix=f"place_rec_c{place_cycle}",
                    slip_min_width=retry_slip_thresh,
                )
                sim_steps_after_retry = int(getattr(self.env, "env_step_count", 0))
                retry_was_noop = env_done_before_retry and (sim_steps_after_retry == sim_steps_before_retry)
                place_retry_verdict = self.vlm.verify_state(
                    instruction=obs.instruction,
                    stage="after_place",
                    global_rgb=obs.global_rgb,
                    wrist_rgb=obs.wrist_rgb,
                    target_name=target_name,
                    goal_name=goal_name,
                    attempt=place_cycle,
                )
                pr_status = str(place_retry_verdict.get("status", "")).upper()
                pr_needs_rec = bool(place_retry_verdict.get("needs_recovery")) or pr_status != "PLACED_SUCCESS"
                events.append({
                    "step": steps,
                    "stage": "verify_place",
                    "cycle": place_cycle,
                    "retry_place": True,
                    "sim_steps_before": sim_steps_before_retry,
                    "sim_steps_after": sim_steps_after_retry,
                    "retry_noop_env_done": retry_was_noop,
                    "vlm_verdict": place_retry_verdict,
                    "needs_recovery": pr_needs_rec,
                })
                if retry_was_noop:
                    # Simulator had already terminated before retry; do not count a no-op step as a physical recovery.
                    recovery_triggers = max(0, recovery_triggers - 1)
                    had_place_recovery = False
                    break
                if not pr_needs_rec:
                    self.env.set_video_subtitle(
                        f"[SUCCESS] VLM verified {pr_status} -> Recovery placement complete!"
                    )
                    _, sim_success_now = self.env.check_stage()
                    if had_place_recovery and sim_success_now:
                        recovery_successes += 1
                        had_place_recovery = False
                    break

                # Still not placed: fall back to release + reset + standalone re-ground + next grasp-place cycle
                if steps >= self.config.max_total_steps:
                    failure_reason = "MAX_STEPS_EXCEEDED"
                    break
                self.env.set_video_subtitle(
                    f"[RECOVERY] VLM detected {pr_status} -> Resetting arm & re-grounding for re-grasp"
                )
                steps += 1
                obs = self.motion.release_and_reset_pose(clearance_z=0.30)
                reground_fb = self.vlm.ground_scene(
                    obs.instruction,
                    obs.global_rgb,
                    obs.wrist_rgb,
                    feedback=f"Placement retry failed ({pr_status}); locate both target object and basket cleanly.",
                )
                refined_target_xy = self._parse_xy_norm(reground_fb.get("target_xy_norm"))
                refined_goal_xy2 = self._parse_xy_norm(reground_fb.get("goal_xy_norm"))
                if refined_target_xy is not None:
                    target_xy_norm = list(refined_target_xy)
                    target_xyz = self._unproject(obs, refined_target_xy, surface_offset_m=self.config.surface_depth_offset_m)
                if refined_goal_xy2 is not None:
                    goal_xyz = self._unproject(obs, refined_goal_xy2, surface_offset_m=0.04)
                events.append({
                    "step": steps,
                    "stage": "recovery_action",
                    "cycle": place_cycle,
                    "phase": "place_still_holding_fallback",
                    "action": "RELEASE_RESET_AND_REGROUND",
                    "refined_target_xy_norm": refined_target_xy,
                    "refined_goal_xy_norm": refined_goal_xy2,
                    "updated_est_target_xyz": [round(float(v), 4) for v in target_xyz],
                    "updated_est_goal_xyz": [round(float(v), 4) for v in goal_xyz],
                })
            else:
                # DROPPED_OUTSIDE or other place failure: release & reset arm, then standalone gridded re-grounding
                self.env.set_video_subtitle(
                    f"[RECOVERY] VLM detected {p_status} -> Resetting arm & standalone re-grounding"
                )
                steps += 1
                obs = self.motion.release_and_reset_pose(clearance_z=0.30)
                reground = self.vlm.ground_scene(
                    obs.instruction,
                    obs.global_rgb,
                    obs.wrist_rgb,
                    feedback=f"Target dropped outside basket ({p_status}); locate its new resting position on the table.",
                )
                refined_target_xy = self._parse_xy_norm(reground.get("target_xy_norm"))
                refined_goal_xy = self._parse_xy_norm(reground.get("goal_xy_norm"))
                if refined_target_xy is not None:
                    target_xy_norm = list(refined_target_xy)
                    target_xyz = self._unproject(obs, refined_target_xy, surface_offset_m=self.config.surface_depth_offset_m)
                if refined_goal_xy is not None:
                    goal_xyz = self._unproject(obs, refined_goal_xy, surface_offset_m=0.04)
                events.append({
                    "step": steps,
                    "stage": "recovery_action",
                    "cycle": place_cycle,
                    "phase": "place_dropped_outside",
                    "action": str(place_verdict.get("recovery_action") or "REGRASP_AND_REPLACE"),
                    "refined_target_xy_norm": refined_target_xy,
                    "refined_goal_xy_norm": refined_goal_xy,
                    "updated_est_target_xyz": [round(float(v), 4) for v in target_xyz],
                    "updated_est_goal_xyz": [round(float(v), 4) for v in goal_xyz],
                })

        recovery_successes = min(recovery_successes, recovery_triggers)
        sim_lifted_final, success = self.env.check_stage()
        grasped_ever = grasped_ever or sim_lifted_final
        stage_score = 100 if success else (50 if grasped_ever else 0)
        if not success and not failure_reason:
            failure_reason = (
                "MISSED_GRASP_OPEN_LOOP"
                if (self.config.mode == "open_loop" and not grasped_ever)
                else "TASK_INCOMPLETE"
            )

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

        mass_scale = float(getattr(self.env.config, "mass_scale", 1.0))
        shuffle_objects = bool(getattr(self.env.config, "shuffle_objects", True))

        saved_video = ""
        if video_path is not None and self.env.recorded_frames:
            video_meta = {
                "task": task_name,
                "instruction": obs.instruction,
                "mode": self.config.mode,
                "camera_mode": self.vlm.config.camera_mode,
                "episode_idx": episode_idx,
                "seed": seed,
                "friction_scale": float(getattr(self.env.config, "friction_scale", 1.0)),
                "mass_scale": mass_scale,
                "offset_xy": list(self.config.first_grasp_offset_xy),
                "grasp_noise_std_m": float(self.config.grasp_noise_std_m),
                "wrist_servo": bool(self.config.wrist_servo),
            }
            saved_video = export_dual_camera_video(self.env.recorded_frames, video_path, fps=20, meta=video_meta)

        total_dur = round(time.time() - t0, 3)
        vstats = self.vlm.get_stats_summary()
        sim_dur = round(max(0.0, total_dur - vstats["vlm_time_sec"]), 3)
        peak_rss_mb = (
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
            if resource is not None
            else 0.0
        )

        return EpisodeResult(
            episode_idx=episode_idx,
            seed=seed,
            backend=self.env.config.backend,
            task_name=task_name,
            instruction=obs.instruction,
            mode=self.config.mode,
            camera_mode=self.vlm.config.camera_mode,
            friction_scale=float(getattr(self.env.config, "friction_scale", 1.0)),
            first_grasp_offset_xy=list(self.config.first_grasp_offset_xy),
            success=success,
            grasped_target=grasped_ever,
            stage_score=stage_score,
            steps=steps,
            vlm_calls=vstats["vlm_calls"],
            recovery_triggers=recovery_triggers,
            recovery_successes=recovery_successes,
            wrist_servo_adjustments=wrist_servo_adjustments,
            sim_steps=int(getattr(self.env, "env_step_count", 0)),
            failure_reason="" if success else failure_reason,
            duration_sec=total_dur,
            mass_scale=mass_scale,
            shuffle_objects=shuffle_objects,
            grasp_noise_std_m=float(self.config.grasp_noise_std_m),
            wrist_servo=bool(self.config.wrist_servo),
            init_layout=init_layout,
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
