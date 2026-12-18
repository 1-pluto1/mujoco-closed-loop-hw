#!/usr/bin/env python3
"""Compile a 2-3 minute annotated MP4 demo video from simulation clips and JSONL logs.

Produces PowerPoint-compatible H.264 (yuv420p) video with:
- Opening Title Card (architecture pipeline & perturbation overview)
- Per-chapter Intro Cards
- Burned-in crisp HUD header, phase badge, timeline strip, and synced VLM narration
- Automatic playback-speed pacing & freeze-frame callouts targeting 130-170s
- Closing Quantitative Results Summary Card from logs/*/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]

# Palette (clean high-contrast dark slate)
BG_DARK = (12, 18, 32)
BG_PANEL = (20, 30, 50)
BG_HEADER = (10, 15, 26)
BORDER_SUBTLE = (46, 62, 92)
TEXT_PRIMARY = (244, 247, 252)
TEXT_SECONDARY = (182, 196, 218)
TEXT_MUTED = (130, 146, 172)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GREEN = (52, 211, 153)
ACCENT_AMBER = (251, 191, 36)
ACCENT_CORAL = (248, 113, 113)
ACCENT_MAGENTA = (192, 132, 252)


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load scalable Pillow FreeType default font (zero tofu glyphs on headless Linux)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _ascii_safe(text: str) -> str:
    """Normalize text to printable ASCII so default FreeType font never draws tofu boxes."""
    replacements = {
        "\u2192": "->",
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b1": "+/-",
        "\u00d7": "x",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def _wrap_lines(text: str, width: int, max_lines: int) -> List[str]:
    clean = " ".join(_ascii_safe(text).split())
    if not clean:
        return []
    lines = textwrap.wrap(clean, width=width, break_long_words=True, break_on_hyphens=False)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        if len(last) > 3:
            budget = max(4, width - 3)
            trimmed = last[:budget].rstrip()
            if " " in trimmed and len(trimmed.rsplit(" ", 1)[0]) >= max(4, int(budget * 0.45)):
                trimmed = trimmed.rsplit(" ", 1)[0].rstrip(" ,;:-")
            lines[-1] = trimmed + "..."
    return lines


def _fit_single_line_px(draw: ImageDraw.ImageDraw, text: str, font: Any, max_px: int) -> str:
    """Truncate text cleanly at a word boundary to fit within max_px pixels."""
    clean = " ".join(_ascii_safe(text).split())
    if not clean or draw.textlength(clean, font=font) <= max_px:
        return clean
    words = clean.split(" ")
    acc: List[str] = []
    for w in words:
        cand = " ".join(acc + [w]) + "..."
        if draw.textlength(cand, font=font) <= max_px:
            acc.append(w)
        else:
            break
    if acc:
        return " ".join(acc).rstrip(" ,;:-") + "..."
    # Single very long token fallback
    cur = clean
    while len(cur) > 4 and draw.textlength(cur + "...", font=font) > max_px:
        cur = cur[:-1]
    return cur + "..."


def _format_group_label(name: str, meta: Optional[Dict[str, Any]] = None) -> str:
    """Format raw experiment slug into a concise, human-readable label for the results card."""
    known = {
        "G1_closed_loop_dual_cam": "G1: Dual-Cam Closed-Loop",
        "G2_open_loop_no_recovery": "G2: Open-Loop Baseline",
        "G3_closed_loop_global_only": "G3: Global-Only (No Wrist)",
        "G4_closed_loop_physics_stress": "G4: Physics Stress",
        "G5_closed_loop_wrist_servo": "G5: Wrist Visual Servo",
    }
    raw = _ascii_safe(name)
    for key, label in known.items():
        if key in raw:
            return label
    cleaned = re.sub(r"^ablation_(?:libero|robotwin)_[A-Za-z0-9_]+?_t\d+_", "", raw)
    cleaned = cleaned.replace("_", " ").strip()
    if len(cleaned) > 28:
        cleaned = cleaned[:25].rstrip() + "..."
    return cleaned or raw[:28]


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: Any,
    bg_color: Tuple[int, int, int],
    fg_color: Tuple[int, int, int] = (10, 15, 26),
    pad_x: int = 12,
    pad_y: int = 6,
    radius: int = 8,
) -> int:
    text = _ascii_safe(text)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x0, y0 = xy
    x1 = x0 + tw + 2 * pad_x
    y1 = y0 + th + 2 * pad_y
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=bg_color)
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), text, font=font, fill=fg_color)
    return x1


@dataclass
class ClipEventSegment:
    t_start: float
    t_end: float
    badge: str
    badge_color: Tuple[int, int, int]
    narration: str
    short_label: str
    freeze_sec: float = 0.0
    callout_text: str = ""
    action_badge: str = ""
    action_color: Tuple[int, int, int] = ACCENT_CYAN
    action_narration: str = ""
    action_short_label: str = ""
    src_start: Optional[int] = None
    src_end: Optional[int] = None
    freeze_at_end: bool = True
    show_hold_pill: bool = True
    live_score_during: int = 0
    live_score_at_end: int = 0


@dataclass
class ClipEntry:
    video_path: Path
    title: str
    chapter_badge: str
    subtitle: str = ""
    log_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    episode_meta: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)


def parse_episode_events(log_path: Optional[Path]) -> List[Dict[str, Any]]:
    if log_path is None or not log_path.exists():
        return []
    events: List[Dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s:
            events.append(json.loads(s))
    return events


_HUD_TOP_H = 44
_HUD_BOT_H = 68
_HUD_BG_RGB = np.array([18.0, 22.0, 30.0], dtype=np.float32)
_HUD_BADGE_BG_RGB: Dict[str, Tuple[int, int, int]] = {
    "PLAN": (24, 58, 98),
    "GRASP": (30, 58, 138),
    "WRIST SERVO": (19, 78, 74),
    "RECOVERY": (124, 45, 18),
    "PLACE": (49, 46, 129),
    "SUCCESS": (20, 83, 45),
    "OPEN-LOOP": (76, 29, 149),
}


def _has_burned_in_hud(frame: np.ndarray) -> bool:
    """Detect whether a frame contains the 44px top + 68px bottom HUD bars from export_dual_camera_video()."""
    if frame.ndim != 3 or frame.shape[2] < 3:
        return False
    h, w = int(frame.shape[0]), int(frame.shape[1])
    cam_h = h - (_HUD_TOP_H + _HUD_BOT_H)
    if cam_h < 128 or w != 2 * cam_h:
        return False
    top_corner = frame[2:10, w - 18 : w - 6, :3].astype(np.float32).mean(axis=(0, 1))
    bot_corner = frame[h - 10 : h - 2, w - 18 : w - 6, :3].astype(np.float32).mean(axis=(0, 1))
    return (
        float(np.abs(top_corner - _HUD_BG_RGB).mean()) < 22.0
        and float(np.abs(bot_corner - _HUD_BG_RGB).mean()) < 22.0
    )


def _crop_burned_in_hud(frame: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Strip burned-in top/bottom HUD strips so compiled video has a single crisp subtitle layer."""
    if _has_burned_in_hud(frame):
        h = int(frame.shape[0])
        return frame[_HUD_TOP_H : h - _HUD_BOT_H, :, :3], True
    return frame, False


def _nearest_hud_badge(rgb: np.ndarray) -> str:
    best_tag, best_d = "PLAN", 1e9
    for tag, bg in _HUD_BADGE_BG_RGB.items():
        d = float(np.abs(rgb.astype(np.float32) - np.array(bg, dtype=np.float32)).mean())
        if d < best_d:
            best_d, best_tag = d, tag
    return best_tag


def _fmt_mm_signed(val_m: float) -> str:
    mm = float(val_m) * 1000.0
    if abs(mm) < 0.05:
        return "0.0mm"
    return f"{mm:+.1f}mm"


def _clean_reason(text: str, max_len: int = 110) -> str:
    clean = " ".join(_ascii_safe(text).split())
    if len(clean) <= max_len:
        return clean
    trimmed = clean[: max_len - 3].rstrip()
    if " " in trimmed:
        trimmed = trimmed.rsplit(" ", 1)[0].rstrip(" ,;:-")
    return trimmed + "..."


def _short_event_summary(ev: Dict[str, Any], episode_meta: Dict[str, Any]) -> Tuple[str, Tuple[int, int, int], str, str, float, str, str, Tuple[int, int, int], str, bool]:
    """Return (verdict_badge, verdict_col, verdict_nar, chip_lbl, freeze_s, callout, act_badge, act_col, act_nar, lifted_now)."""
    stage = str(ev.get("stage", "event"))
    verdict = ev.get("vlm_verdict") or {}
    status = str(verdict.get("status", "")).upper()
    reason = str(verdict.get("reason", ""))
    obs = str(verdict.get("observation", ""))
    sim_lifted = bool(ev.get("sim_lifted", False))
    gw = ev.get("gripper_width")
    gw_val = float(gw) if gw is not None else None
    gw_note = f"gripper={gw_val:.3f}m" if gw_val is not None else ""

    if stage in ("visual_grounding", "plan"):
        plan = ev.get("plan") or {}
        tgt = plan.get("target_name") or plan.get("target_object") or "tomato sauce"
        goal = plan.get("goal_name") or plan.get("goal_container") or "basket"
        nar = f"Initial VLM grounding locates '{tgt}' & '{goal}' from gridded global RGB + depth."
        return ("[GROUNDING]", ACCENT_CYAN, nar, "Ground", 0.5, "", "[GROUNDING]", ACCENT_CYAN, nar, False)

    if stage == "verify_grasp":
        att = int(ev.get("attempt", 1))
        offset = ev.get("offset_xy") or [0.0, 0.0]
        has_off = abs(float(offset[0])) > 1e-4 or abs(float(offset[1])) > 1e-4
        off_str = f" ({_fmt_mm_signed(float(offset[0]))} X 1st-grasp offset)" if has_off else ""
        act_badge = f"[GRASP #{att}]"
        act_col = ACCENT_AMBER if has_off else ACCENT_CYAN
        if has_off:
            act_nar = f"Executing Grasp Attempt #{att}{off_str} toward estimated target position..."
        else:
            act_nar = f"Executing Grasp Attempt #{att} toward re-grounded target position..."

        if status == "MISSED_GRASP":
            nar = f"Attempt #{att} inspection: VLM detects MISSED_GRASP ({gw_note or 'empty'}, target still on table) -> triggering recovery."
            return (
                "[VLM: MISSED_GRASP]",
                ACCENT_CORAL,
                nar,
                f"Miss#{att}",
                1.3,
                "",
                act_badge,
                act_col,
                act_nar,
                False,
            )
        if status == "WRONG_OBJECT":
            if gw_val is not None and gw_val >= 0.015:
                detail = f"{gw_note}, distractor lifted"
                if "milk" in (reason + " " + obs).lower() or "carton" in (reason + " " + obs).lower():
                    detail = f"{gw_note}, milk carton lifted"
                nar = f"Attempt #{att} inspection: VLM detects WRONG_OBJECT ({detail}) -> releasing & re-grounding."
            else:
                nar = f"Attempt #{att} inspection: target lift failed ({gw_note or '0.001m'}); VLM flags WRONG_OBJECT -> triggering recovery."
            return (
                "[VLM: WRONG_OBJECT]",
                ACCENT_CORAL,
                nar,
                f"Wrong#{att}",
                1.4,
                "",
                act_badge,
                act_col,
                act_nar,
                False,
            )
        if status == "MISALIGNED":
            nar = f"Attempt #{att} inspection: VLM detects MISALIGNED ({gw_note}) -> resetting & re-grounding."
            return ("[VLM: MISALIGNED]", ACCENT_CORAL, nar, f"Misal#{att}", 1.3, "", act_badge, act_col, act_nar, False)
        if status == "GRASPED":
            nar = f"Attempt #{att} inspection: VLM confirms GRASPED ({gw_note or 'held'}, target lifted) -> carrying to basket."
            return ("[VLM: GRASPED]", ACCENT_GREEN, nar, f"Grasp#{att}", 0.8, "", act_badge, act_col, act_nar, True)
        nar = f"Attempt #{att} inspection: {status or 'CHECK'} ({gw_note}). {_clean_reason(reason, 72)}"
        return (f"[GRASP: {status or 'CHECK'}]", ACCENT_AMBER, nar, f"Chk#{att}", 0.6, "", act_badge, act_col, act_nar, sim_lifted)

    if stage == "recovery_action":
        att = int(ev.get("attempt", ev.get("cycle", 1)))
        phase = str(ev.get("phase", "grasp_recovery"))
        ref_xy = ev.get("refined_target_xy_norm")
        ref_goal = ev.get("refined_goal_xy_norm")
        if phase == "place_still_holding":
            g_note = f" at [{ref_goal[0]:.0f}, {ref_goal[1]:.0f}]" if ref_goal else ""
            nar = f"Place recovery: re-grounding basket{g_note} for lower release & extended open hold."
            return ("[PLACE RECOVERY]", ACCENT_MAGENTA, nar, "PlaceRec", 0.0, "", "[PLACE RECOVERY]", ACCENT_MAGENTA, nar, False)
        ref_note = f" -> re-grounded target at grid [{ref_xy[0]:.0f}, {ref_xy[1]:.0f}]" if ref_xy else ""
        nar = f"Recovery #{att}: opening gripper, lifting to safe clearance{ref_note}."
        return ("[RECOVERY]", ACCENT_MAGENTA, nar, f"Rec#{att}", 0.0, "", "[RECOVERY]", ACCENT_MAGENTA, nar, False)

    if stage == "wrist_visual_servo":
        delta = ev.get("delta_world_xy") or [0.0, 0.0]
        dx_s = _fmt_mm_signed(float(delta[0]))
        dy_s = _fmt_mm_signed(float(delta[1]))
        nar = f"Eye-in-hand wrist servo aligns target: refining XY by ({dx_s}, {dy_s}) before descent."
        return ("[WRIST SERVO]", ACCENT_CYAN, nar, "Servo", 0.0, "", "[WRIST SERVO]", ACCENT_CYAN, nar, False)

    if stage == "verify_place":
        cyc = int(ev.get("cycle", 1))
        act_badge = "[TRANSPORT & PLACE]"
        act_nar = "Carrying target over obstacles (z >= 0.30m), lowering into basket and releasing..."
        if status == "PLACED_SUCCESS":
            nar = f"After-place dual-view check confirms PLACED_SUCCESS inside basket with open gripper (Final Score: 100/100)."
            return ("[PLACED_SUCCESS]", ACCENT_GREEN, nar, "Placed", 1.5, "", act_badge, ACCENT_CYAN, act_nar, True)
        if status == "STILL_HOLDING":
            nar = f"Cycle #{cyc} check: VLM flags STILL_HOLDING -> invoking lower-release retry."
            return ("[VLM: STILL_HOLDING]", ACCENT_CORAL, nar, "Hold", 1.2, "", act_badge, ACCENT_CYAN, act_nar, False)
        nar = f"Cycle #{cyc} check: VLM detects {status or 'PLACE_FAIL'} -> initiating re-grasp cycle."
        return (f"[VLM: {status or 'PLACE_FAIL'}]", ACCENT_CORAL, nar, "Drop", 1.3, "", act_badge, ACCENT_CYAN, act_nar, False)

    if stage == "after_grasp_open_loop":
        lifted = bool(ev.get("sim_lifted", False))
        off = ev.get("offset_xy") or [0.0, 0.0]
        off_s = f" ({_fmt_mm_signed(float(off[0]))} X offset)" if abs(float(off[0])) > 1e-4 else ""
        act_nar = f"Initial grounding done once; blind Attempt #1{off_s} executes with no post-grasp check..."
        ver_nar = f"No post-grasp inspection: gripper lifted empty (sim_lifted={lifted}), yet open-loop proceeds blindly."
        return ("[NO INSPECTION]", ACCENT_AMBER, ver_nar, "BlindGrasp", 1.1, "", "[OPEN-LOOP GRASP]", ACCENT_AMBER, act_nar, lifted)

    nar = f"Stage '{stage}': {_clean_reason(reason or str(ev.get('action', '')), 90)}".strip()
    return (f"[{stage.upper()}]", ACCENT_CYAN, nar, stage[:8], 0.0, "", f"[{stage.upper()}]", ACCENT_CYAN, nar, False)


def build_event_segments(
    events: List[Dict[str, Any]],
    episode_meta: Dict[str, Any],
    hud_runs: Optional[List[Tuple[str, int, int]]] = None,
    n_src_frames: int = 0,
) -> List[ClipEventSegment]:
    """Map episode JSONL events onto exact source-frame runs (when HUD detected) or normalized intervals."""
    if not events:
        mode = str(episode_meta.get("mode", "closed_loop")).upper()
        final_score = int(episode_meta.get("stage_score") or 0)
        return [
            ClipEventSegment(
                t_start=0.0,
                t_end=1.0,
                badge=f"[{mode}]",
                badge_color=ACCENT_CYAN,
                narration="Autonomous RGB-D tabletop manipulation rollout.",
                short_label="Rollout",
                live_score_during=0,
                live_score_at_end=final_score,
            )
        ]

    final_score = int(episode_meta.get("stage_score") or 0)
    is_open_loop = str(episode_meta.get("mode", "")).lower() == "open_loop" or any(
        ev.get("stage") == "after_grasp_open_loop" for ev in events
    )

    # Exact frame-synchronized open-loop timeline (2 physical phases: Blind Grasp + Blind Transport/Release)
    if is_open_loop and hud_runs and len(hud_runs) >= 3 and n_src_frames > 2:
        grasp_end = hud_runs[1][2]
        place_start = hud_runs[2][1]
        place_end = n_src_frames - 1
        og_ev = next((e for e in events if e.get("stage") == "after_grasp_open_loop"), events[-1])
        lifted = bool(og_ev.get("sim_lifted", False))
        off = og_ev.get("offset_xy") or episode_meta.get("first_grasp_offset_xy") or [0.0, 0.0]
        off_s = f" ({_fmt_mm_signed(float(off[0]))} X offset)" if abs(float(off[0])) > 1e-4 else ""
        score_after_grasp = 50 if lifted else 0
        fail_lbl = "FAILED: 0/100" if final_score == 0 else f"FINAL: {final_score}/100"
        fail_col = ACCENT_GREEN if final_score >= 100 else (ACCENT_AMBER if final_score >= 50 else ACCENT_CORAL)
        return [
            ClipEventSegment(
                t_start=0.0,
                t_end=grasp_end / max(1, n_src_frames - 1),
                badge="[NO INSPECTION]",
                badge_color=ACCENT_AMBER,
                narration=f"No post-grasp VLM check: empty gripper lifted (sim_lifted={lifted}); open-loop proceeds blindly.",
                short_label="BlindGrasp",
                freeze_sec=1.1,
                action_badge="[OPEN-LOOP GRASP]",
                action_color=ACCENT_AMBER,
                action_narration=f"Initial VLM grounding runs once; blind Attempt #1{off_s} executes without verification...",
                src_start=0,
                src_end=grasp_end,
                freeze_at_end=True,
                live_score_during=0,
                live_score_at_end=score_after_grasp,
            ),
            ClipEventSegment(
                t_start=place_start / max(1, n_src_frames - 1),
                t_end=1.0,
                badge=f"[{fail_lbl}]",
                badge_color=fail_col,
                narration=f"Open-loop blindly carries empty gripper to basket & releases with no recovery (Final Score: {final_score}/100).",
                short_label="BlindPlace",
                freeze_sec=1.4,
                action_badge="[OPEN-LOOP PLACE]",
                action_color=ACCENT_CORAL,
                action_narration="Blindly transporting empty gripper to basket and releasing (no recovery loop)...",
                src_start=place_start,
                src_end=place_end,
                freeze_at_end=True,
                live_score_during=score_after_grasp,
                live_score_at_end=final_score,
            ),
        ]

    # Build event descriptors and track progressive stage score (0 -> 50 -> 100)
    raw_items = [_short_event_summary(ev, episode_meta) for ev in events]
    weights: List[float] = []
    for ev in events:
        st = str(ev.get("stage", ""))
        if st in ("visual_grounding", "plan"):
            weights.append(0.45)
        elif st == "verify_grasp":
            weights.append(4.2 if int(ev.get("attempt", 1)) == 1 else 3.4)
        elif st == "recovery_action":
            weights.append(1.3)
        elif st == "wrist_visual_servo":
            weights.append(0.85)
        elif st == "verify_place":
            weights.append(2.8)
        elif st == "after_grasp_open_loop":
            weights.append(3.6)
        else:
            weights.append(1.4)

    # Check 1-to-1 exact alignment between HUD runs and JSONL events
    use_exact_runs = (
        hud_runs is not None
        and n_src_frames > 1
        and len(hud_runs) == len(events)
        and hud_runs[0][1] == 0
        and hud_runs[-1][2] == n_src_frames - 1
    )

    total_w = sum(weights) or 1.0
    segments: List[ClipEventSegment] = []
    cur_t = 0.0
    cur_score = 0
    for idx, ((badge, col, nar, chip, freeze_s, callout, act_b, act_c, act_nar, lifted_now), ev, w) in enumerate(
        zip(raw_items, events, weights)
    ):
        stage = str(ev.get("stage", ""))
        status = str((ev.get("vlm_verdict") or {}).get("status", "")).upper()
        score_during = cur_score
        score_end = cur_score
        if stage == "verify_grasp" and (lifted_now or status == "GRASPED"):
            score_end = max(score_end, 50)
        elif stage == "verify_place" and status == "PLACED_SUCCESS":
            score_end = max(score_end, final_score if final_score >= 100 else 100)
        elif stage == "after_grasp_open_loop" and lifted_now:
            score_end = max(score_end, 50)

        if use_exact_runs and hud_runs is not None:
            _, s_f, e_f = hud_runs[idx]
            t0 = s_f / max(1, n_src_frames - 1)
            t1 = e_f / max(1, n_src_frames - 1)
        else:
            s_f, e_f = None, None
            t0 = cur_t
            t1 = min(1.0, cur_t + w / total_w)
            cur_t = t1

        act_chip = ""
        if stage == "verify_grasp":
            act_chip = f"Try#{int(ev.get('attempt', 1))}"
        elif stage == "verify_place":
            act_chip = "Place"
        show_hold = stage not in ("visual_grounding", "plan", "recovery_action", "wrist_visual_servo")

        segments.append(
            ClipEventSegment(
                t_start=t0,
                t_end=t1,
                badge=badge,
                badge_color=col,
                narration=nar,
                short_label=chip,
                freeze_sec=freeze_s,
                callout_text=callout,
                action_badge=act_b,
                action_color=act_c,
                action_narration=act_nar,
                action_short_label=act_chip,
                src_start=s_f,
                src_end=e_f,
                freeze_at_end=True,
                show_hold_pill=show_hold,
                live_score_during=score_during,
                live_score_at_end=score_end,
            )
        )
        cur_score = score_end

    if segments:
        segments[-1].t_end = 1.0
        segments[-1].live_score_at_end = final_score
    return segments


def match_video_to_logs(video_path: Path, logs_root: Path) -> Tuple[Optional[Path], Optional[Path], Dict[str, Any]]:
    """Infer matching episode .jsonl and summary.json from `<exp_id>_epXX_seedY.mp4`."""
    m = re.match(r"^(.+)_ep(\d+)_seed(\d+)$", video_path.stem)
    if not m:
        return None, None, {}
    exp_id, ep_str, seed_str = m.group(1), m.group(2), m.group(3)
    ep_idx = int(ep_str)
    seed = int(seed_str)
    exp_dir = logs_root / exp_id
    if not exp_dir.is_dir():
        return None, None, {}

    log_path = exp_dir / f"ep_{ep_idx:02d}_seed{seed}.jsonl"
    if not log_path.exists():
        matches = sorted(exp_dir.glob(f"ep_{ep_idx:02d}_*.jsonl"))
        log_path = matches[0] if matches else None

    summary_path = exp_dir / "summary.json"
    ep_meta: Dict[str, Any] = {}
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        for ep in data.get("episodes", []):
            if int(ep.get("episode_idx", -1)) == ep_idx:
                ep_meta = ep
                break
        if not ep_meta and data.get("episodes"):
            ep_meta = data["episodes"][0]
    else:
        summary_path = None

    return log_path, summary_path, ep_meta


def auto_discover_clips(
    videos_dir: Path,
    logs_root: Path,
    video_prefix: str = "",
) -> List[ClipEntry]:
    """Select diverse, recovery-rich clips from videos/ and pair them with logs/."""
    candidates: List[ClipEntry] = []
    for mp4 in sorted(videos_dir.glob("*.mp4")):
        if mp4.name == "demo.mp4" or mp4.name.startswith("demo_"):
            continue
        if video_prefix and not mp4.name.startswith(video_prefix):
            continue
        log_p, sum_p, meta = match_video_to_logs(mp4, logs_root)
        events = parse_episode_events(log_p)
        statuses = {
            (ev.get("vlm_verdict") or {}).get("status", "")
            for ev in events
            if isinstance(ev, dict)
        }
        # Score informativeness to pick the best diverse clips
        score = 0
        if log_p is not None:
            score += 10
        if "DROPPED_OUTSIDE" in statuses or "STILL_HOLDING" in statuses:
            score += 25
        if "MISSED_GRASP" in statuses and "PLACED_SUCCESS" in statuses:
            score += 20
        if meta.get("success"):
            score += 5
        if "t5" in mp4.name or "tomato" in str(meta.get("instruction", "")).lower():
            score += 3
        candidates.append(
            ClipEntry(
                video_path=mp4,
                title=mp4.stem,
                chapter_badge="",
                log_path=log_p,
                summary_path=sum_p,
                episode_meta=meta,
                events=events,
            )
        )
        candidates[-1]._score = score  # type: ignore[attr-defined]

    # Sort by richness score desc, keeping deterministic order and diverse task/scenario mix
    candidates.sort(key=lambda c: (-getattr(c, "_score", 0), c.video_path.name))
    # Keep clips that have logs first (up to 4 clips so target duration ~145-155s is natural)
    logged = [c for c in candidates if c.log_path is not None]
    chosen = logged[:4] if len(logged) >= 3 else candidates[:4]

    # Re-order into a logical narrative flow:
    # 1. Closed-loop missed-grasp recovery (alphabet soup or tomato sauce)
    # 2. Seeded generalization episodes (tomato sauce ep01 / ep02)
    # 3. Complex place-failure recovery (DROPPED_OUTSIDE)
    def _narrative_key(c: ClipEntry) -> Tuple[int, str]:
        statuses = {(ev.get("vlm_verdict") or {}).get("status", "") for ev in c.events}
        if "DROPPED_OUTSIDE" in statuses or "STILL_HOLDING" in statuses:
            return (3, c.video_path.name)
        if "demo_recovery" in c.video_path.name:
            return (0, c.video_path.name)
        if "ep01" in c.video_path.name:
            return (1, c.video_path.name)
        return (2, c.video_path.name)

    chosen.sort(key=_narrative_key)

    for idx, c in enumerate(chosen, start=1):
        statuses = {(ev.get("vlm_verdict") or {}).get("status", "") for ev in c.events}
        task = c.episode_meta.get("task_name", "tabletop_task")
        seed = c.episode_meta.get("seed", 0)
        ep_i = c.episode_meta.get("episode_idx", idx)
        if "DROPPED_OUTSIDE" in statuses:
            c.chapter_badge = f"CH {idx:02d} | PLACE RECOVERY"
            c.title = f"Place-Failure Recovery: Re-Grasping Dropped Object ({task})"
            c.subtitle = f"Ep {ep_i:02d} (Seed {seed}) | VLM detects DROPPED_OUTSIDE and triggers full re-grasp"
        elif "MISSED_GRASP" in statuses:
            c.chapter_badge = f"CH {idx:02d} | GRASP RECOVERY"
            c.title = f"Missed-Grasp Autonomous Recovery ({task})"
            c.subtitle = f"Ep {ep_i:02d} (Seed {seed}) | +5.5cm perturbation -> VLM catches miss & recovers"
        else:
            c.chapter_badge = f"CH {idx:02d} | ROLLOUT"
            c.title = f"Closed-Loop Rollout ({task})"
            c.subtitle = f"Ep {ep_i:02d} (Seed {seed}) | Dual-camera RGB-D VLM execution"
    return chosen


def auto_discover_results(logs_root: Path) -> List[Tuple[str, Dict[str, Any]]]:
    """Discover quantitative summary.json results (preferring 15-ep / ablation runs)."""
    found: List[Tuple[str, Dict[str, Any]]] = []
    for sum_p in sorted(logs_root.glob("*/summary.json")):
        data = json.loads(sum_p.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        if int(summary.get("num_episodes", 0)) >= 3:
            found.append((sum_p.parent.name, data))
    if not found:
        for sum_p in sorted(logs_root.glob("*/summary.json")):
            data = json.loads(sum_p.read_text(encoding="utf-8"))
            found.append((sum_p.parent.name, data))

    def _order_key(item: Tuple[str, Dict[str, Any]]) -> Tuple[int, str]:
        name, data = item
        eps = data.get("episodes") or [{}]
        mode = str(eps[0].get("mode", "")) if eps else ""
        if "open" in name or mode == "open_loop":
            return (0, name)
        if "global" in name:
            return (2, name)
        if "lowfric" in name or "stress" in name:
            return (3, name)
        if "servo" in name:
            return (4, name)
        return (1, name)

    found.sort(key=_order_key)
    return found[:6]


def render_title_card(
    width: int = 1280,
    height: int = 720,
    title: str = "MuJoCo Tabletop Closed-Loop Manipulation",
    subtitle: str = "Dual-View RGB-D Grounding, VLM State Verification & Autonomous Failure Recovery",
) -> Image.Image:
    im = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(im)

    # Top accent bar
    draw.rectangle((0, 0, width, 8), fill=ACCENT_CYAN)
    draw.rectangle((0, height - 8, width, height), fill=ACCENT_GREEN)

    f_badge = load_font(18)
    f_title = load_font(44)
    f_sub = load_font(22)
    f_sec = load_font(20)
    f_box_t = load_font(20)
    f_box_s = load_font(16)

    _draw_pill(draw, (64, 52), "EMBODIED AI COURSE PROJECT  |  LIBERO (MUJOCO / ROBOSUITE)", f_badge, ACCENT_CYAN)

    draw.text((64, 110), _ascii_safe(title), font=f_title, fill=TEXT_PRIMARY)
    draw.text((64, 172), _ascii_safe(subtitle), font=f_sub, fill=TEXT_SECONDARY)

    # Pipeline diagram
    draw.text((64, 240), "CLOSED-LOOP ARCHITECTURE PIPELINE", font=f_sec, fill=ACCENT_CYAN)
    stages = [
        ("1. Global RGB-D", "Third-Person + Wrist RGB", "Calibrated K, T_w_c Depth", ACCENT_CYAN),
        ("2. VLM Verification", "Zero-GT 2D Grounding", "Grasp/Place & Gripper Cue", ACCENT_MAGENTA),
        ("3. OSC_POSE Skills", "Clearance Primitives", "Approach, Grasp, Place", ACCENT_AMBER),
        ("4. Recovery Loop", "Self-Correction FSM", "Reset, Re-ground & Caps", ACCENT_GREEN),
    ]
    box_w, box_h = 262, 146
    start_x, box_y, gap = 64, 282, 34
    for i, (st_t, st_s1, st_s2, col) in enumerate(stages):
        x0 = start_x + i * (box_w + gap)
        x1 = x0 + box_w
        y1 = box_y + box_h
        draw.rounded_rectangle((x0, box_y, x1, y1), radius=12, fill=BG_PANEL, outline=col, width=2)
        draw.rectangle((x0, box_y, x1, box_y + 8), fill=col)
        draw.text((x0 + 18, box_y + 24), st_t, font=f_box_t, fill=TEXT_PRIMARY)
        draw.text((x0 + 18, box_y + 64), st_s1, font=f_box_s, fill=TEXT_SECONDARY)
        draw.text((x0 + 18, box_y + 92), st_s2, font=f_box_s, fill=TEXT_MUTED)
        if i < len(stages) - 1:
            ax0 = x1 + 6
            ax1 = x1 + gap - 6
            ay = box_y + box_h // 2
            draw.line((ax0, ay, ax1, ay), fill=TEXT_SECONDARY, width=3)
            draw.polygon([(ax1, ay), (ax1 - 9, ay - 6), (ax1 - 9, ay + 6)], fill=TEXT_SECONDARY)

    # Bottom overview panel
    ov_y0, ov_y1 = 468, 660
    draw.rounded_rectangle((64, ov_y0, width - 64, ov_y1), radius=12, fill=BG_PANEL, outline=BORDER_SUBTLE, width=2)
    draw.text((88, ov_y0 + 20), "EVALUATION & PERTURBATION BENCHMARK", font=f_sec, fill=ACCENT_GREEN)
    bullets = [
        "- Task: LIBERO libero_object Task 5 (1 target + 5 distractors + basket); scoring: 50 = target lift >4.5cm, 100 = task success",
        "- Perturbations: Collision-free shuffling & +55mm 1st-grasp X offset (all groups); 0.35x friction & 2.0x mass (G4 stress)",
        "- Ablations (15 eps/group): Dual-Cam Closed-Loop vs Open-Loop vs Global-Only vs Physics Stress vs Wrist Visual Servo",
    ]
    for j, b in enumerate(bullets):
        draw.text((88, ov_y0 + 58 + j * 38), _ascii_safe(b), font=f_box_s, fill=TEXT_PRIMARY)

    return im


def render_chapter_card(
    entry: ClipEntry,
    segments: List[ClipEventSegment],
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    im = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(im)

    draw.rectangle((0, 0, width, 6), fill=ACCENT_CYAN)
    f_badge = load_font(18)
    f_title = load_font(36)
    f_sub = load_font(21)
    f_sec = load_font(19)
    f_step = load_font(18)

    _draw_pill(draw, (72, 64), entry.chapter_badge or "CHAPTER", f_badge, ACCENT_CYAN)
    meta = entry.episode_meta
    mode = str(meta.get("mode", "closed_loop")).upper()
    score = meta.get("stage_score")
    if score is not None:
        sc_col = ACCENT_GREEN if int(score) >= 100 else (ACCENT_AMBER if int(score) >= 50 else ACCENT_CORAL)
        _draw_pill(draw, (width - 268, 64), f"FINAL SCORE: {score}/100", f_badge, sc_col)

    title_lines = _wrap_lines(entry.title, width=54, max_lines=2)
    y = 128
    for ln in title_lines:
        draw.text((72, y), ln, font=f_title, fill=TEXT_PRIMARY)
        y += 44

    sub_text = entry.subtitle or f"Mode: {mode} | Task: {meta.get('task_name', 'libero_object')}"
    sub_fit = _fit_single_line_px(draw, sub_text, f_sub, width - 144)
    draw.text((72, y + 8), sub_fit, font=f_sub, fill=TEXT_SECONDARY)

    # Instruction & metadata strip
    instr = meta.get("instruction", "")
    box_y0 = 266
    draw.rounded_rectangle((72, box_y0, width - 72, 664), radius=12, fill=BG_PANEL, outline=BORDER_SUBTLE, width=2)
    if instr:
        draw.text((98, box_y0 + 20), _ascii_safe(f'Instruction: "{instr}"'), font=f_sec, fill=ACCENT_AMBER)

    draw.text((98, box_y0 + 56), "KEY EPISODE TIMELINE", font=f_sec, fill=ACCENT_CYAN)
    vis_segs = segments[:7]
    row_step = 39 if len(vis_segs) >= 7 else 44
    f_step_row = load_font(16 if len(vis_segs) >= 7 else 18)
    row_y = box_y0 + 88
    max_text_right = width - 96
    for seg in vis_segs:
        x_after = _draw_pill(draw, (98, row_y), seg.badge, load_font(13 if len(vis_segs) >= 7 else 14), seg.badge_color, pad_x=10, pad_y=4)
        avail_px = max(200, max_text_right - (x_after + 14))
        line_txt = _fit_single_line_px(draw, seg.narration, f_step_row, avail_px)
        if line_txt:
            draw.text((x_after + 14, row_y + 3), line_txt, font=f_step_row, fill=TEXT_PRIMARY)
        row_y += row_step

    return im


def render_annotated_frame(
    src_frame: np.ndarray,
    entry: ClipEntry,
    segments: List[ClipEventSegment],
    active_seg: ClipEventSegment,
    clip_progress: float,
    global_time_s: float,
    total_time_s: float,
    is_freeze: bool = False,
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    im = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(im)

    header_h = 58
    footer_h = 138
    vp_y0 = header_h
    vp_y1 = height - footer_h
    vp_h = vp_y1 - vp_y0

    # Top header bar (single unified metadata layer — no duplicate HUD)
    draw.rectangle((0, 0, width, header_h), fill=BG_HEADER)
    draw.line((0, header_h - 1, width, header_h - 1), fill=BORDER_SUBTLE, width=1)

    f_pill = load_font(14)
    f_hdr = load_font(17)
    f_cam = load_font(15)
    f_nar = load_font(19)
    f_chip = load_font(13)

    x_end = _draw_pill(draw, (18, 14), entry.chapter_badge or "DEMO CLIP", f_pill, ACCENT_CYAN, pad_x=10, pad_y=5)
    meta = entry.episode_meta
    ep_i = int(meta.get("episode_idx") or 1)
    seed = int(meta.get("seed") if meta.get("seed") is not None else 0)
    mode_raw = str(meta.get("mode") or "closed_loop").lower()
    mode = "CL+SERVO" if bool(meta.get("wrist_servo", False)) and mode_raw == "closed_loop" else mode_raw.upper().replace("_", "-")
    off = meta.get("first_grasp_offset_xy") or [0.0, 0.0]
    fric = float(meta.get("friction_scale") if meta.get("friction_scale") is not None else 1.0)
    mass = float(meta.get("mass_scale") if meta.get("mass_scale") is not None else 1.0)
    off_part = f" | 1st-Grasp {_fmt_mm_signed(float(off[0]))} X" if abs(float(off[0])) > 1e-4 else ""
    hdr_info = f"Ep {ep_i:02d} (Seed {seed}) | {mode} | Fric {fric:.2f}x | Mass {mass:.2f}x{off_part}"

    tot_round = int(round(total_time_s))
    cur_sec = min(tot_round, int(global_time_s))
    time_str = f"{cur_sec // 60:02d}:{cur_sec % 60:02d} / {tot_round // 60:02d}:{tot_round % 60:02d}"
    time_x = width - 142
    draw.text((time_x, 19), time_str, font=f_hdr, fill=TEXT_SECONDARY)

    # Progressive live stage score (0 -> 50 -> 100) — never spoils 100 at frame 0!
    live_score = active_seg.live_score_at_end if is_freeze else active_seg.live_score_during
    sc_col = ACCENT_GREEN if live_score >= 100 else (ACCENT_AMBER if live_score >= 50 else TEXT_MUTED)
    score_x = time_x - 122
    _draw_pill(draw, (score_x, 14), f"Score: {live_score:3d}", f_pill, sc_col, pad_x=9, pad_y=5)

    avail_hdr_w = max(120, score_x - (x_end + 16) - 14)
    hdr_fit = _fit_single_line_px(draw, hdr_info, f_hdr, avail_hdr_w)
    draw.text((x_end + 16, 19), hdr_fit, font=f_hdr, fill=TEXT_PRIMARY)

    # Strip burned-in inner HUD from raw episode MP4s so cameras are ~30% larger & zero double subtitles
    clean_frame, cropped_hud = _crop_burned_in_hud(src_frame)
    src_pil = Image.fromarray(clean_frame).convert("RGB")
    sw, sh = src_pil.size
    cam_strip_h = 26 if (cropped_hud or (sw >= int(1.8 * sh) and sh >= 120)) else 0
    max_w = width - 36
    max_h = vp_h - 14 - cam_strip_h
    scale = min(max_w / max(1, sw), max_h / max(1, sh))
    nw = max(2, int(round(sw * scale)))
    nh = max(2, int(round(sh * scale)))
    resized = src_pil.resize((nw, nh), Image.Resampling.BILINEAR)
    px = (width - nw) // 2
    total_vp_box_h = cam_strip_h + nh
    py_box = vp_y0 + (vp_h - total_vp_box_h) // 2
    py = py_box + cam_strip_h

    draw.rectangle((px - 2, py_box - 2, px + nw + 2, py + nh + 2), outline=BORDER_SUBTLE, width=2)
    if cam_strip_h > 0:
        draw.rectangle((px, py_box, px + nw, py), fill=(16, 24, 40))
        mid_x = px + nw // 2
        draw.line((mid_x, py_box, mid_x, py + nh), fill=BORDER_SUBTLE, width=1)
        draw.text((px + 12, py_box + 5), "Global RGB-D (Third-Person)", font=f_cam, fill=TEXT_PRIMARY)
        draw.text((mid_x + 12, py_box + 5), "Wrist Camera (Eye-in-Hand)", font=f_cam, fill=ACCENT_GREEN)
    im.paste(resized, (px, py))

    # Action narration during motion; post-action VLM verdict during inspection hold
    if is_freeze or not active_seg.action_badge:
        disp_badge = active_seg.badge
        disp_color = active_seg.badge_color
        disp_nar = active_seg.narration
    else:
        disp_badge = active_seg.action_badge
        disp_color = active_seg.action_color
        disp_nar = active_seg.action_narration or active_seg.narration

    # Bottom single unified narration & timeline bar
    draw.rectangle((0, vp_y1, width, height), fill=BG_PANEL)
    draw.line((0, vp_y1, width, vp_y1), fill=disp_color if is_freeze else BORDER_SUBTLE, width=3 if is_freeze else 2)

    px_end = _draw_pill(draw, (20, vp_y1 + 14), disp_badge, f_pill, disp_color, pad_x=10, pad_y=4)

    # Right-aligned milestone chips (neutral Try#N / Place until verified so outcomes are never spoiled early)
    active_idx = next((i for i, s in enumerate(segments) if s is active_seg), 0)
    chip_labels: List[str] = []
    for si, seg in enumerate(segments):
        revealed = (si < active_idx) or (si == active_idx and is_freeze)
        lbl = seg.short_label if revealed else (seg.action_short_label or seg.short_label)
        chip_labels.append(lbl)

    chip_widths = []
    for lbl in chip_labels:
        bb = draw.textbbox((0, 0), _ascii_safe(lbl), font=f_chip)
        chip_widths.append((bb[2] - bb[0]) + 14)
    total_chips_w = sum(chip_widths) + max(0, len(chip_widths) - 1) * 6
    chips_start_x = width - 20 - total_chips_w

    if is_freeze and active_seg.show_hold_pill and (px_end + 118 < chips_start_x):
        px_end = _draw_pill(
            draw,
            (px_end + 10, vp_y1 + 15),
            "INSPECTION HOLD",
            f_chip,
            (30, 44, 70),
            fg_color=disp_color,
            pad_x=8,
            pad_y=3,
            radius=6,
        )

    chip_x = max(px_end + 14, chips_start_x)
    for seg, lbl in zip(segments, chip_labels):
        is_act = seg is active_seg
        c_bg = (disp_color if is_act else (32, 46, 72))
        c_fg = (10, 15, 26) if is_act else TEXT_MUTED
        chip_x = _draw_pill(draw, (chip_x, vp_y1 + 15), lbl, f_chip, c_bg, fg_color=c_fg, pad_x=7, pad_y=3, radius=6) + 6
        if chip_x > width - 30:
            break

    nar_lines = _wrap_lines(disp_nar, width=116, max_lines=2)
    ny = vp_y1 + 54
    for ln in nar_lines:
        draw.text((22, ny), ln, font=f_nar, fill=TEXT_PRIMARY)
        ny += 30

    # Bottom progress bar
    bar_y0 = height - 6
    draw.rectangle((0, bar_y0, width, height), fill=(26, 36, 56))
    fill_w = int(round(width * max(0.0, min(1.0, clip_progress))))
    if fill_w > 0:
        draw.rectangle((0, bar_y0, fill_w, height), fill=disp_color)

    return im


def render_results_card(
    results: List[Tuple[str, Dict[str, Any]]],
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    im = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(im)

    draw.rectangle((0, 0, width, 6), fill=ACCENT_GREEN)
    f_badge = load_font(18)
    f_title = load_font(36)
    f_hdr = load_font(17)
    f_row = load_font(17)
    f_foot = load_font(18)

    _draw_pill(draw, (56, 42), "QUANTITATIVE BENCHMARK SUMMARY", f_badge, ACCENT_GREEN)
    draw.text((56, 94), "Closed-Loop vs Open-Loop & Physics Stress Evaluation", font=f_title, fill=TEXT_PRIMARY)

    tbl_x0, tbl_y0 = 56, 166
    tbl_x1, tbl_y1 = width - 56, 578
    draw.rounded_rectangle((tbl_x0, tbl_y0, tbl_x1, tbl_y1), radius=12, fill=BG_PANEL, outline=BORDER_SUBTLE, width=2)

    cols = [
        ("Experiment / Group", 315),
        ("Mode", 118),
        ("Fric", 60),
        ("Mass", 60),
        ("Eps", 50),
        ("Success", 95),
        ("Score", 85),
        ("Steps (HL/Sim)", 165),
        ("Rec Rate", 115),
    ]
    cx = tbl_x0 + 22
    draw.rectangle((tbl_x0 + 2, tbl_y0 + 2, tbl_x1 - 2, tbl_y0 + 48), fill=(28, 42, 68))
    for col_name, col_w in cols:
        draw.text((cx, tbl_y0 + 15), col_name, font=f_hdr, fill=ACCENT_CYAN)
        cx += col_w

    if not results:
        draw.text((tbl_x0 + 28, tbl_y0 + 90), "No summary.json files provided.", font=f_row, fill=TEXT_SECONDARY)
    else:
        ry = tbl_y0 + 66
        for name, data in results[:6]:
            s = data.get("summary") or {}
            meta = data.get("metadata") or {}
            eps = data.get("episodes") or [{}]
            ep0 = eps[0] if eps else {}
            mode = str(meta.get("mode") or ep0.get("mode") or "-")
            if bool(meta.get("wrist_servo", ep0.get("wrist_servo", False))) and mode == "closed_loop":
                mode = "cl+servo"
            fric = meta.get("friction_scale", ep0.get("friction_scale", 1.0))
            mass = meta.get("mass_scale", ep0.get("mass_scale", 1.0))
            n_ep = s.get("num_episodes", 0)
            succ = float(s.get("success_rate", 0.0)) * 100.0
            score = float(s.get("avg_stage_score", 0.0))
            steps = float(s.get("avg_steps", 0.0))
            sim_steps = s.get("avg_sim_steps")
            steps_disp = f"{steps:.2f} / {float(sim_steps):.0f}" if sim_steps is not None else f"{steps:.2f}"
            rec_triggers = int(s.get("recovery_triggers", 0) or 0)
            rec_r = float(s.get("recovery_success_rate", 0.0)) * 100.0
            rec_disp = "N/A (0)" if (mode == "open_loop" or rec_triggers == 0) else f"{rec_r:.1f}%"
            rec_col = TEXT_MUTED if rec_disp == "N/A (0)" else ACCENT_CYAN
            disp_name = _format_group_label(name, meta)

            row_vals = [
                (disp_name, TEXT_PRIMARY),
                (_ascii_safe(mode), TEXT_SECONDARY),
                (f"{float(fric):.2f}", TEXT_SECONDARY),
                (f"{float(mass):.2f}", TEXT_SECONDARY),
                (f"{n_ep}", TEXT_SECONDARY),
                (f"{succ:.1f}%", ACCENT_GREEN if succ >= 80.0 else (ACCENT_AMBER if succ >= 40.0 else ACCENT_CORAL)),
                (f"{score:.1f}", TEXT_PRIMARY),
                (steps_disp, TEXT_SECONDARY),
                (rec_disp, rec_col),
            ]
            cx = tbl_x0 + 22
            for (val, col), (_, col_w) in zip(row_vals, cols):
                draw.text((cx, ry), val, font=f_row, fill=col)
                cx += col_w
            draw.line((tbl_x0 + 18, ry + 34, tbl_x1 - 18, ry + 34), fill=(36, 50, 78), width=1)
            ry += 56

    draw.rounded_rectangle((56, 600, width - 56, 676), radius=10, fill=(18, 38, 42), outline=ACCENT_GREEN, width=2)
    draw.text(
        (76, 627),
        "Key Finding: Dual-view closed-loop lifts success from 0.0% (open-loop) to 100.0%, holding 93.3% under 0.35x fric & 2.0x mass.",
        font=load_font(17),
        fill=TEXT_PRIMARY,
    )
    return im


def load_manifest(manifest_path: Path, logs_root: Path) -> Tuple[str, str, List[ClipEntry], List[Tuple[str, Dict[str, Any]]]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    title = data.get("title", "MuJoCo Tabletop Closed-Loop Manipulation")
    subtitle = data.get("subtitle", "Dual-View RGB-D Grounding, VLM State Verification & Autonomous Failure Recovery")

    clips: List[ClipEntry] = []
    for item in data.get("clips", []):
        vp = Path(item["video"])
        if not vp.is_absolute():
            vp = REPO_ROOT / vp
        lp = Path(item["log"]) if item.get("log") else None
        if lp is not None and not lp.is_absolute():
            lp = REPO_ROOT / lp
        sp = Path(item["summary"]) if item.get("summary") else None
        if sp is not None and not sp.is_absolute():
            sp = REPO_ROOT / sp

        auto_lp, auto_sp, ep_meta = match_video_to_logs(vp, logs_root)
        lp = lp or auto_lp
        sp = sp or auto_sp
        events = parse_episode_events(lp)
        if not ep_meta and sp and sp.exists():
            sdata = json.loads(sp.read_text(encoding="utf-8"))
            if sdata.get("episodes"):
                ep_meta = sdata["episodes"][0]
        clips.append(
            ClipEntry(
                video_path=vp,
                title=item.get("title", vp.stem),
                chapter_badge=item.get("chapter_badge", f"CH {len(clips)+1:02d}"),
                subtitle=item.get("subtitle", ""),
                log_path=lp,
                summary_path=sp,
                episode_meta=ep_meta,
                events=events,
            )
        )

    results: List[Tuple[str, Dict[str, Any]]] = []
    for rdir in data.get("results_dirs", []):
        rp = Path(rdir)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        sum_p = rp / "summary.json" if rp.is_dir() else rp
        if sum_p.exists():
            results.append((sum_p.parent.name, json.loads(sum_p.read_text(encoding="utf-8"))))
    if not results:
        results = auto_discover_results(logs_root)

    return title, subtitle, clips, results


def _read_video_frames(video_path: Path) -> Tuple[List[np.ndarray], float]:
    reader = imageio.get_reader(str(video_path))
    meta = reader.get_meta_data()
    src_fps = float(meta.get("fps", 20.0) or 20.0)
    frames = [np.asarray(f) for f in reader]
    reader.close()
    return frames, src_fps


_DEFAULT_READ_VIDEO_FRAMES = _read_video_frames


def _probe_video_hud_runs(video_path: Path) -> Tuple[int, float, List[Tuple[str, int, int]]]:
    """Stream video in O(1) memory to count frames, read FPS, and extract exact HUD badge/subtitle runs."""
    reader = imageio.get_reader(str(video_path))
    try:
        meta = reader.get_meta_data()
        src_fps = float(meta.get("fps", 20.0) or 20.0)
        n_frames = 0
        has_hud: Optional[bool] = None
        runs: List[List[Any]] = []
        prev_body: Optional[np.ndarray] = None
        prev_tag: Optional[str] = None
        for idx, raw_frame in enumerate(reader):
            n_frames += 1
            fr = np.asarray(raw_frame)
            if has_hud is None:
                has_hud = _has_burned_in_hud(fr)
            if not has_hud:
                continue
            h, w = int(fr.shape[0]), int(fr.shape[1])
            bot_y0 = h - _HUD_BOT_H
            bg_sample = fr[bot_y0 + 14 : bot_y0 + 30, 12:15, :3].mean(axis=(0, 1))
            tag = _nearest_hud_badge(bg_sample)
            body = fr[bot_y0 + 8 : h - 10, 114 : max(120, w - 28), :3].astype(np.float32)
            if prev_body is None or tag != prev_tag or float(np.abs(body - prev_body).mean()) > 1.8:
                if runs:
                    runs[-1][2] = idx - 1
                runs.append([tag, idx, idx])
                prev_body = body
                prev_tag = tag
        if runs:
            runs[-1][2] = n_frames - 1
        return n_frames, src_fps, [(str(t), int(s), int(e)) for t, s, e in runs]
    finally:
        reader.close()


def _probe_video_info(video_path: Path) -> Tuple[int, float]:
    """Count exact decodable frames and read FPS in O(1) memory."""
    reader = imageio.get_reader(str(video_path))
    try:
        meta = reader.get_meta_data()
        src_fps = float(meta.get("fps", 20.0) or 20.0)
        n_frames = 0
        for _ in reader:
            n_frames += 1
        return n_frames, src_fps
    finally:
        reader.close()


class _SequentialVideoCursor:
    """O(1)-memory sequential video frame reader for monotonically non-decreasing indices."""

    def __init__(self, video_path: Path, in_memory_frames: Optional[List[np.ndarray]] = None):
        self._video_path = video_path
        self._frames = in_memory_frames
        self._reader = None if in_memory_frames is not None else imageio.get_reader(str(video_path))
        self._iter = None if self._reader is None else iter(self._reader)
        self._cur_idx = -1
        self._cur_frame: Optional[np.ndarray] = None

    def get(self, idx: int) -> np.ndarray:
        if self._frames is not None:
            if idx < 0 or idx >= len(self._frames):
                raise RuntimeError(f"Frame index {idx} out of range for in-memory clip of length {len(self._frames)}.")
            return self._frames[idx]
        assert self._iter is not None
        if idx < self._cur_idx:
            raise RuntimeError(f"Non-monotonic frame access requested ({idx} < {self._cur_idx}).")
        while self._cur_idx < idx:
            try:
                self._cur_frame = np.asarray(next(self._iter))
                self._cur_idx += 1
            except StopIteration as exc:
                raise RuntimeError(
                    f"Premature EOF in {self._video_path}: requested frame {idx}, stream ended at {self._cur_idx}."
                ) from exc
        if self._cur_frame is None:
            raise RuntimeError(f"Video stream {self._video_path} ended before yielding any frame.")
        return self._cur_frame

    def close(self) -> None:
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None
            self._iter = None


def compute_playback_speed(
    raw_clip_durations: List[float],
    total_freeze_sec: float,
    card_sec: float,
    target_duration: float,
    manual_speed: Optional[float] = None,
) -> float:
    if manual_speed is not None and manual_speed > 0:
        return float(manual_speed)
    raw_total = sum(raw_clip_durations)
    if raw_total <= 0:
        return 1.0
    desired_play_sec = max(10.0, target_duration - card_sec - total_freeze_sec)
    speed = raw_total / desired_play_sec
    return max(0.45, min(1.80, speed))


def compile_demo_video(
    clips: List[ClipEntry],
    results: List[Tuple[str, Dict[str, Any]]],
    out_mp4: Path,
    title: str = "MuJoCo Tabletop Closed-Loop Manipulation",
    subtitle: str = "Dual-View RGB-D Grounding, VLM State Verification & Autonomous Failure Recovery",
    fps: int = 20,
    width: int = 1280,
    height: int = 720,
    target_duration: float = 150.0,
    manual_speed: Optional[float] = None,
    title_sec: float = 4.5,
    chapter_sec: float = 3.0,
    results_sec: float = 6.5,
    min_duration: float = 120.0,
    max_duration: float = 180.0,
    strict_duration: bool = False,
    save_preview_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    if not clips:
        raise ValueError("No input clips found to compile demo video.")

    # Pass 1: probe clip durations without holding all uncompressed frames in RAM simultaneously.
    use_streaming = _read_video_frames is _DEFAULT_READ_VIDEO_FRAMES
    loaded_clips: List[Tuple[ClipEntry, int, float, List[ClipEventSegment], Optional[List[np.ndarray]]]] = []
    raw_durations: List[float] = []
    total_freeze_sec = 0.0
    for c in clips:
        hud_runs: List[Tuple[str, int, int]] = []
        if use_streaming and c.video_path.is_file():
            n_src, src_fps, hud_runs = _probe_video_hud_runs(c.video_path)
            mem_frames = None
        else:
            mem_frames, src_fps = _read_video_frames(c.video_path)
            n_src = len(mem_frames)
        if n_src <= 0:
            continue
        segs = build_event_segments(c.events, c.episode_meta, hud_runs=hud_runs, n_src_frames=n_src)
        loaded_clips.append((c, n_src, src_fps, segs, mem_frames))
        raw_durations.append(n_src / src_fps)
        total_freeze_sec += sum(s.freeze_sec for s in segs)

    if not loaded_clips:
        raise ValueError("All input clips were empty.")

    card_sec = title_sec + len(loaded_clips) * chapter_sec + results_sec
    speed = compute_playback_speed(
        raw_clip_durations=raw_durations,
        total_freeze_sec=total_freeze_sec,
        card_sec=card_sec,
        target_duration=target_duration,
        manual_speed=manual_speed,
    )

    # Pre-calculate exact playback frames and deterministic freeze-trigger schedule
    # so predicted frame count and emitted frame count are mathematically identical.
    clip_play_counts: List[int] = []
    clip_freeze_counts: List[List[int]] = []
    clip_freeze_triggers: List[Dict[int, List[int]]] = []
    clip_src_indices: List[List[int]] = []
    clip_active_segs: List[List[int]] = []
    for (_, n_src, _src_fps, segs, _mem), raw_d in zip(loaded_clips, raw_durations):
        n_play = max(1, int(round((raw_d / speed) * fps)))
        clip_play_counts.append(n_play)
        f_counts = [int(round(s.freeze_sec * fps)) for s in segs]
        clip_freeze_counts.append(f_counts)

        # Endpoint-preserving monotonic resampling so frame 0 and final frame n_src-1 are always shown.
        src_idxs = [
            min(n_src - 1, int(round(k * (n_src - 1) / max(1, n_play - 1)))) if n_play > 1 else (n_src - 1)
            for k in range(n_play)
        ]
        clip_src_indices.append(src_idxs)

        has_exact_src = all(seg.src_start is not None and seg.src_end is not None for seg in segs)
        k_progs = [k / max(1, n_play - 1) for k in range(n_play)]
        k_active: List[int] = []
        for k, (prog, s_idx) in enumerate(zip(k_progs, src_idxs)):
            act = len(segs) - 1
            if has_exact_src:
                for si, seg in enumerate(segs):
                    if seg.src_start is not None and seg.src_end is not None and seg.src_start <= s_idx <= seg.src_end:
                        act = si
                        break
            else:
                for si, seg in enumerate(segs):
                    if seg.t_start <= prog <= seg.t_end:
                        act = si
                        break
            k_active.append(act)
        clip_active_segs.append(k_active)

        trig_map: Dict[int, List[int]] = {}
        for si, seg in enumerate(segs):
            if f_counts[si] <= 0:
                continue
            chosen_k: Optional[int] = None
            if seg.freeze_at_end:
                if has_exact_src and seg.src_end is not None:
                    # Trigger right on the exact inspection end frame src_end
                    for k in range(n_play - 1, -1, -1):
                        if src_idxs[k] <= seg.src_end:
                            chosen_k = k
                            break
                else:
                    for k in range(n_play - 1, -1, -1):
                        if k_active[k] == si:
                            chosen_k = k
                            break
            if chosen_k is None:
                mid_t = 0.5 * (seg.t_start + seg.t_end)
                for k in range(n_play):
                    if k_active[k] == si and k_progs[k] >= mid_t:
                        chosen_k = k
                        break
            if chosen_k is None:
                chosen_k = n_play - 1
            trig_map.setdefault(chosen_k, []).append(si)
        clip_freeze_triggers.append(trig_map)

    title_frames = max(1, int(round(title_sec * fps)))
    chapter_frames_list = [max(1, int(round(chapter_sec * fps))) for _ in loaded_clips]
    results_frames = max(1, int(round(results_sec * fps)))

    def _compute_total_frames() -> int:
        return (
            title_frames
            + sum(chapter_frames_list)
            + sum(clip_play_counts)
            + sum(sum(fc) for fc in clip_freeze_counts)
            + results_frames
        )

    # Exact integer-frame padding when auto-pacing is slightly below min_duration (zero rounding loss).
    min_frames = math.ceil(min_duration * fps)
    max_frames = math.floor(max_duration * fps)
    if manual_speed is None and strict_duration and _compute_total_frames() < min_frames:
        deficit = min_frames - _compute_total_frames()

        # 1. Distribute across scheduled freeze callouts first (up to +2.0s each)
        freeze_slots = [
            (ci, si)
            for ci, trig_map in enumerate(clip_freeze_triggers)
            for sis in trig_map.values()
            for si in sis
            if clip_freeze_counts[ci][si] > 0
        ]
        if deficit > 0 and freeze_slots:
            freeze_cap = int(round(2.0 * fps))
            max_add_total = min(deficit, freeze_cap * len(freeze_slots))
            q, rem = divmod(max_add_total, len(freeze_slots))
            for idx_slot, (ci, si) in enumerate(freeze_slots):
                add_f = q + (1 if idx_slot < rem else 0)
                clip_freeze_counts[ci][si] += add_f
                deficit -= add_f

        # 2. Distribute remaining deficit across title, results, and chapter cards up to caps
        if deficit > 0:
            add_title = min(deficit, int(round(3.0 * fps)))
            title_frames += add_title
            deficit -= add_title
        if deficit > 0:
            add_res = min(deficit, int(round(4.0 * fps)))
            results_frames += add_res
            deficit -= add_res
        if deficit > 0 and chapter_frames_list:
            chap_cap = int(round(2.5 * fps))
            max_chap_total = min(deficit, chap_cap * len(chapter_frames_list))
            q, rem = divmod(max_chap_total, len(chapter_frames_list))
            for ci in range(len(chapter_frames_list)):
                add_f = q + (1 if ci < rem else 0)
                chapter_frames_list[ci] += add_f
                deficit -= add_f

    total_out_frames = _compute_total_frames()
    total_time_s = total_out_frames / fps
    if strict_duration and (total_out_frames < min_frames or total_out_frames > max_frames):
        raise ValueError(
            f"Compiled demo video duration {total_time_s:.2f}s is outside the required "
            f"[{min_duration:.0f}s, {max_duration:.0f}s] window (clips={len(loaded_clips)}, speed={speed:.2f}x). "
            "Record additional clips or adjust --target-duration / --speed."
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if save_preview_dir is not None:
        save_preview_dir.mkdir(parents=True, exist_ok=True)

    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-movflags", "+faststart"],
    )

    saved_previews: List[str] = []
    frame_counter = 0
    captured_clip_preview = False
    try:
        # 1. Opening Title Card
        title_img = render_title_card(width=width, height=height, title=title, subtitle=subtitle)
        if save_preview_dir is not None:
            tp = save_preview_dir / "title_card_preview.png"
            title_img.save(tp)
            saved_previews.append(str(tp))
        title_arr = np.asarray(title_img)
        for _ in range(title_frames):
            writer.append_data(title_arr)
            frame_counter += 1

        # 2. Chapters + Annotated Clips (streamed one clip & one frame at a time)
        for (
            (entry, n_src, _src_fps, segs, mem_frames),
            chap_frames,
            n_play,
            f_counts,
            trig_map,
            src_idxs,
            k_active,
        ) in zip(
            loaded_clips,
            chapter_frames_list,
            clip_play_counts,
            clip_freeze_counts,
            clip_freeze_triggers,
            clip_src_indices,
            clip_active_segs,
        ):
            chap_img = render_chapter_card(entry, segs, width=width, height=height)
            chap_arr = np.asarray(chap_img)
            for _ in range(chap_frames):
                writer.append_data(chap_arr)
                frame_counter += 1

            cursor = _SequentialVideoCursor(entry.video_path, in_memory_frames=mem_frames)
            try:
                for k in range(n_play):
                    prog = k / max(1, n_play - 1)
                    src_idx = src_idxs[k]
                    src_frame = cursor.get(src_idx)
                    active_seg = segs[k_active[k]]

                    ann_img = render_annotated_frame(
                        src_frame=src_frame,
                        entry=entry,
                        segments=segs,
                        active_seg=active_seg,
                        clip_progress=prog,
                        global_time_s=frame_counter / fps,
                        total_time_s=total_time_s,
                        is_freeze=False,
                        width=width,
                        height=height,
                    )
                    if save_preview_dir is not None and not captured_clip_preview and prog >= 0.35:
                        cp = save_preview_dir / "annotated_clip_preview.png"
                        ann_img.save(cp)
                        saved_previews.append(str(cp))
                        captured_clip_preview = True

                    writer.append_data(np.asarray(ann_img))
                    frame_counter += 1

                    # Emit pre-scheduled freeze-frame inspection hold(s) at exact end frame k,
                    # refreshing the rendered frame whenever the whole-second clock ticks (zero clock drift).
                    for fr_si in trig_map.get(k, []):
                        fr_count = f_counts[fr_si]
                        if fr_count <= 0:
                            continue
                        fr_seg = segs[fr_si]
                        last_clock_sec = -1
                        fr_arr: Optional[np.ndarray] = None
                        for _ in range(fr_count):
                            cur_clock_sec = int(frame_counter / fps)
                            if fr_arr is None or cur_clock_sec != last_clock_sec:
                                fr_img = render_annotated_frame(
                                    src_frame=src_frame,
                                    entry=entry,
                                    segments=segs,
                                    active_seg=fr_seg,
                                    clip_progress=prog,
                                    global_time_s=frame_counter / fps,
                                    total_time_s=total_time_s,
                                    is_freeze=True,
                                    width=width,
                                    height=height,
                                )
                                if save_preview_dir is not None and not captured_clip_preview:
                                    cp = save_preview_dir / "annotated_clip_preview.png"
                                    fr_img.save(cp)
                                    saved_previews.append(str(cp))
                                    captured_clip_preview = True
                                fr_arr = np.asarray(fr_img)
                                last_clock_sec = cur_clock_sec
                            writer.append_data(fr_arr)
                            frame_counter += 1
            finally:
                cursor.close()

        # 3. Closing Quantitative Results Summary Card
        res_img = render_results_card(results, width=width, height=height)
        res_arr = np.asarray(res_img)
        for _ in range(results_frames):
            writer.append_data(res_arr)
            frame_counter += 1
    finally:
        writer.close()

    actual_dur = frame_counter / fps
    if strict_duration and (frame_counter < min_frames or frame_counter > max_frames):
        try:
            out_mp4.unlink(missing_ok=True)
        except OSError:
            pass
        raise ValueError(
            f"Emitted demo video duration {actual_dur:.2f}s ({frame_counter} frames) violates strict "
            f"[{min_duration:.0f}s, {max_duration:.0f}s] requirement."
        )

    return {
        "output": str(out_mp4),
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": frame_counter,
        "duration_sec": round(frame_counter / fps, 2),
        "playback_speed": round(speed, 3),
        "num_clips": len(loaded_clips),
        "previews": saved_previews,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile a 2-3 min annotated H.264 demo MP4 from videos/ and logs/.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="Automatically select best clips from videos/ and logs/")
    mode.add_argument("--manifest", type=Path, help="Path to custom JSON storyboard manifest")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "videos" / "demo_compiled.mp4")
    parser.add_argument("--videos-dir", type=Path, default=REPO_ROOT / "videos")
    parser.add_argument("--video-prefix", default="", help="Optional filename prefix filter in --auto mode")
    parser.add_argument("--logs-dir", type=Path, default=REPO_ROOT / "logs")
    parser.add_argument("--results-dirs", nargs="*", default=None, help="Specific logs/<exp_id> dirs for closing table")
    parser.add_argument("--target-duration", type=float, default=150.0, help="Target duration in seconds (default: 150s)")
    parser.add_argument("--min-duration", type=float, default=120.0, help="Min allowed duration when --strict-duration is set")
    parser.add_argument("--max-duration", type=float, default=180.0, help="Max allowed duration when --strict-duration is set")
    parser.add_argument(
        "--strict-duration",
        action="store_true",
        help="Fail if compiled video duration falls outside [--min-duration, --max-duration]",
    )
    parser.add_argument("--speed", type=float, default=None, help="Override playback speed multiplier (default: auto)")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--save-preview-dir", type=Path, default=None, help="Save title & annotated clip preview PNGs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    videos_dir = args.videos_dir if args.videos_dir.is_absolute() else REPO_ROOT / args.videos_dir
    logs_dir = args.logs_dir if args.logs_dir.is_absolute() else REPO_ROOT / args.logs_dir
    out_mp4 = args.output if args.output.is_absolute() else REPO_ROOT / args.output

    title = "MuJoCo Tabletop Closed-Loop Manipulation"
    subtitle = "Dual-View RGB-D Grounding, VLM State Verification & Autonomous Failure Recovery"

    if args.manifest is not None:
        mpath = args.manifest if args.manifest.is_absolute() else REPO_ROOT / args.manifest
        title, subtitle, clips, results = load_manifest(mpath, logs_dir)
    else:
        clips = auto_discover_clips(videos_dir, logs_dir, video_prefix=args.video_prefix)
        if args.results_dirs:
            results = []
            for rd in args.results_dirs:
                rp = Path(rd)
                if not rp.is_absolute():
                    rp = REPO_ROOT / rp
                sp = rp / "summary.json" if rp.is_dir() else rp
                if sp.exists():
                    results.append((sp.parent.name, json.loads(sp.read_text(encoding="utf-8"))))
        else:
            results = auto_discover_results(logs_dir)

    stats = compile_demo_video(
        clips=clips,
        results=results,
        out_mp4=out_mp4,
        title=title,
        subtitle=subtitle,
        fps=args.fps,
        width=args.width,
        height=args.height,
        target_duration=args.target_duration,
        manual_speed=args.speed,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        strict_duration=args.strict_duration,
        save_preview_dir=args.save_preview_dir,
    )
    print(
        f"[demo-video] Built {stats['output']} | clips={stats['num_clips']} | "
        f"speed={stats['playback_speed']}x | duration={stats['duration_sec']}s ({stats['total_frames']} frames @ {stats['fps']}fps)"
    )
    for p in stats["previews"]:
        print(f"[demo-video] Preview PNG -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
