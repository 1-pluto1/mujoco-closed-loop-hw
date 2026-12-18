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


def build_event_segments(events: List[Dict[str, Any]], episode_meta: Dict[str, Any]) -> List[ClipEventSegment]:
    """Map episode JSONL events onto normalized [0, 1] clip intervals with HUD badges & freeze callouts."""
    if not events:
        mode = str(episode_meta.get("mode", "closed_loop")).upper()
        return [
            ClipEventSegment(
                t_start=0.0,
                t_end=1.0,
                badge=f"[{mode}]",
                badge_color=ACCENT_CYAN,
                narration="Autonomous RGB-D tabletop manipulation rollout.",
                short_label="Rollout",
            )
        ]

    weights: List[float] = []
    specs: List[Tuple[str, Tuple[int, int, int], str, str, float, str]] = []
    for ev in events:
        stage = ev.get("stage", "event")
        verdict = ev.get("vlm_verdict") or {}
        status = str(verdict.get("status", ""))
        reason = str(verdict.get("reason", ""))
        obs = str(verdict.get("observation", ""))

        if stage in ("visual_grounding", "plan"):
            plan = ev.get("plan") or {}
            tgt = plan.get("target_name") or plan.get("target_object") or "target object"
            goal = plan.get("goal_name") or plan.get("goal_container") or "goal basket"
            nar = f"VLM grounds target '{tgt}' and goal '{goal}' from calibrated RGB-D view."
            specs.append(("[GROUNDING]", ACCENT_CYAN, nar, "Ground", 0.0, ""))
            weights.append(0.45)
        elif stage == "verify_grasp":
            att = ev.get("attempt", 1)
            offset = ev.get("offset_xy", [0.0, 0.0])
            off_note = f" (perturbed dx={offset[0]:+.3f}m)" if offset and (abs(offset[0]) > 1e-4 or abs(offset[1]) > 1e-4) else ""
            if status in ("MISSED_GRASP", "WRONG_OBJECT", "MISALIGNED"):
                nar = f"Attempt #{att}{off_note}: VLM detects {status}. {reason or obs}"
                specs.append(
                    (
                        f"[VLM: {status}]",
                        ACCENT_CORAL,
                        nar,
                        f"Miss#{att}",
                        1.4,
                        f"VLM DETECTED {status} -> Triggering Recovery",
                    )
                )
            elif status == "GRASPED":
                nar = f"Attempt #{att}: VLM confirms GRASPED securely between fingers. {reason or obs}"
                specs.append(("[VLM: GRASPED]", ACCENT_GREEN, nar, f"Grasp#{att}", 0.0, ""))
            else:
                nar = f"Attempt #{att}: VLM grasp check -> {status}. {reason}"
                specs.append((f"[GRASP: {status or 'CHECK'}]", ACCENT_AMBER, nar, f"Check#{att}", 0.0, ""))
            weights.append(4.2 if int(att) == 1 else 3.4)
        elif stage == "recovery_action":
            att = ev.get("attempt", ev.get("cycle", 1))
            act = ev.get("action", "OPEN_LIFT_REALIGN_RETRY")
            ref_xy = ev.get("refined_target_xy_norm")
            ref_note = f" -> re-grounded target at {ref_xy}" if ref_xy else ""
            nar = f"Recovery #{att}: executing {act}{ref_note} with safe clearance lift."
            specs.append(("[RECOVERY LOOP]", ACCENT_MAGENTA, nar, "Recover", 1.1, f"RECOVERY: {act}"))
            weights.append(1.3)
        elif stage == "wrist_visual_servo":
            delta = ev.get("delta_world_xy") or [0.0, 0.0]
            servo_reason = str((ev.get("servo") or {}).get("reason", ""))
            nar = (
                f"Eye-in-hand wrist servo refines XY by ({delta[0]:+.3f}, {delta[1]:+.3f})m."
                + (f" {servo_reason}" if servo_reason else "")
            )
            specs.append(("[WRIST SERVO]", ACCENT_CYAN, nar, "Servo", 0.0, ""))
            weights.append(0.85)
        elif stage == "verify_place":
            cyc = ev.get("cycle", 1)
            if status == "PLACED_SUCCESS":
                nar = f"Cycle #{cyc}: VLM confirms PLACED_SUCCESS inside basket! {reason or obs}"
                specs.append(
                    (
                        "[PLACED_SUCCESS]",
                        ACCENT_GREEN,
                        nar,
                        "Placed",
                        1.4,
                        "TASK VERIFIED: PLACED_SUCCESS (100/100)",
                    )
                )
            else:
                nar = f"Cycle #{cyc}: VLM detects {status}! {reason or obs}"
                specs.append(
                    (
                        f"[VLM: {status}]",
                        ACCENT_CORAL,
                        nar,
                        "PlaceFail",
                        1.5,
                        f"VLM DETECTED {status} -> Re-grasp Cycle",
                    )
                )
            weights.append(2.8)
        elif stage == "after_grasp_open_loop":
            lifted = ev.get("sim_lifted", False)
            nar = f"Open-loop grasp check (no VLM recovery): sim_lifted={lifted}."
            specs.append(("[OPEN-LOOP]", ACCENT_AMBER, nar, "OpenLoop", 1.2, "OPEN-LOOP: No Recovery Loop"))
            weights.append(3.6)
        else:
            nar = f"Stage '{stage}': {reason or ev.get('action', '')}".strip()
            specs.append((f"[{stage.upper()}]", ACCENT_CYAN, nar, stage[:8], 0.0, ""))
            weights.append(1.4)

    total_w = sum(weights) or 1.0
    segments: List[ClipEventSegment] = []
    cur = 0.0
    for (badge, color, nar, short_lbl, freeze_s, callout), w in zip(specs, weights):
        nxt = min(1.0, cur + w / total_w)
        segments.append(
            ClipEventSegment(
                t_start=cur,
                t_end=nxt,
                badge=badge,
                badge_color=color,
                narration=nar,
                short_label=short_lbl,
                freeze_sec=freeze_s,
                callout_text=callout,
            )
        )
        cur = nxt
    if segments:
        segments[-1].t_end = 1.0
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


def auto_discover_clips(videos_dir: Path, logs_root: Path) -> List[ClipEntry]:
    """Select diverse, recovery-rich clips from videos/ and pair them with logs/."""
    candidates: List[ClipEntry] = []
    for mp4 in sorted(videos_dir.glob("*.mp4")):
        if mp4.name.startswith("demo_compiled"):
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

    _draw_pill(draw, (64, 52), "EMBODIED AI COURSE PROJECT  |  LIBERO & ROBOTWIN 2.0", f_badge, ACCENT_CYAN)

    draw.text((64, 110), _ascii_safe(title), font=f_title, fill=TEXT_PRIMARY)
    draw.text((64, 172), _ascii_safe(subtitle), font=f_sub, fill=TEXT_SECONDARY)

    # Pipeline diagram
    draw.text((64, 240), "CLOSED-LOOP ARCHITECTURE PIPELINE", font=f_sec, fill=ACCENT_CYAN)
    stages = [
        ("1. RGB-D Dual Cam", "Global + Wrist Views", "Calibrated Intrinsics/Depth", ACCENT_CYAN),
        ("2. VLM Inspection", "Zero-GT Grounding", "Grasp & Place Verdicts", ACCENT_MAGENTA),
        ("3. OSC/IK Motion", "Clearance Primitives", "Approach, Grasp, Place", ACCENT_AMBER),
        ("4. Recovery Loop", "Self-Correction", "Re-ground & Retry", ACCENT_GREEN),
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
        "- Task: Multi-object tabletop pick-and-place with distractor rejection & stage scoring (50 = target lift, 100 = placed)",
        "- Perturbations: Per-episode object shuffling, +5.5cm first-grasp offset, seeded IK noise, 0.35x friction / 2.0x mass",
        "- Ablations: Closed-Loop Dual-Cam vs Open-Loop vs Global-Only vs Physics Stress vs Wrist Visual Servoing",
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
        _draw_pill(draw, (width - 260, 64), f"STAGE SCORE: {score}/100", f_badge, sc_col)

    title_lines = _wrap_lines(entry.title, width=54, max_lines=2)
    y = 132
    for ln in title_lines:
        draw.text((72, y), ln, font=f_title, fill=TEXT_PRIMARY)
        y += 46

    sub_text = entry.subtitle or f"Mode: {mode} | Task: {meta.get('task_name', 'libero_object')}"
    draw.text((72, y + 10), _ascii_safe(sub_text), font=f_sub, fill=TEXT_SECONDARY)

    # Instruction & metadata strip
    instr = meta.get("instruction", "")
    box_y0 = 276
    draw.rounded_rectangle((72, box_y0, width - 72, 642), radius=12, fill=BG_PANEL, outline=BORDER_SUBTLE, width=2)
    if instr:
        draw.text((98, box_y0 + 22), _ascii_safe(f'Instruction: "{instr}"'), font=f_sec, fill=ACCENT_AMBER)

    draw.text((98, box_y0 + 62), "KEY EPISODE TIMELINE", font=f_sec, fill=ACCENT_CYAN)
    row_y = box_y0 + 96
    max_text_right = width - 96
    for seg in segments[:6]:
        x_after = _draw_pill(draw, (98, row_y), seg.badge, load_font(14), seg.badge_color, pad_x=10, pad_y=4)
        avail_px = max(200, max_text_right - (x_after + 14))
        line_txt = _fit_single_line_px(draw, seg.narration, f_step, avail_px)
        if line_txt:
            draw.text((x_after + 14, row_y + 2), line_txt, font=f_step, fill=TEXT_PRIMARY)
        row_y += 43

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

    header_h = 62
    footer_h = 144
    vp_y0 = header_h
    vp_y1 = height - footer_h
    vp_h = vp_y1 - vp_y0

    # Top header bar
    draw.rectangle((0, 0, width, header_h), fill=BG_HEADER)
    draw.line((0, header_h - 1, width, header_h - 1), fill=BORDER_SUBTLE, width=1)

    f_pill = load_font(15)
    f_hdr = load_font(18)
    f_nar = load_font(19)
    f_chip = load_font(13)

    x_end = _draw_pill(draw, (18, 15), entry.chapter_badge or "DEMO CLIP", f_pill, ACCENT_CYAN, pad_x=10, pad_y=5)
    meta = entry.episode_meta
    ep_i = int(meta.get("episode_idx") or 1)
    seed = int(meta.get("seed") if meta.get("seed") is not None else 0)
    mode = str(meta.get("mode") or "closed_loop").upper()
    off = meta.get("first_grasp_offset_xy") or [0.0, 0.0]
    fric = float(meta.get("friction_scale") if meta.get("friction_scale") is not None else 1.0)
    hdr_info = f"Ep {ep_i:02d} (Seed {seed}) | {mode} | Friction {fric}x | Offset ({off[0]:+.3f}, {off[1]:+.3f})m"
    draw.text((x_end + 16, 20), _ascii_safe(hdr_info), font=f_hdr, fill=TEXT_PRIMARY)

    time_str = f"{int(global_time_s // 60):02d}:{int(global_time_s % 60):02d} / {int(total_time_s // 60):02d}:{int(total_time_s % 60):02d}"
    draw.text((width - 148, 20), time_str, font=f_hdr, fill=TEXT_SECONDARY)

    score = meta.get("stage_score")
    if score is not None:
        sc_col = ACCENT_GREEN if int(score) >= 100 else (ACCENT_AMBER if int(score) >= 50 else ACCENT_CORAL)
        _draw_pill(draw, (width - 284, 15), f"Score: {score}", f_pill, sc_col, pad_x=10, pad_y=5)

    # Center dual-camera viewport
    src_pil = Image.fromarray(src_frame).convert("RGB")
    sw, sh = src_pil.size
    max_w = width - 32
    max_h = vp_h - 16
    scale = min(max_w / max(1, sw), max_h / max(1, sh))
    nw = max(2, int(round(sw * scale)))
    nh = max(2, int(round(sh * scale)))
    resized = src_pil.resize((nw, nh), Image.Resampling.BILINEAR)
    px = (width - nw) // 2
    py = vp_y0 + (vp_h - nh) // 2
    draw.rectangle((px - 2, py - 2, px + nw + 2, py + nh + 2), outline=BORDER_SUBTLE, width=2)
    im.paste(resized, (px, py))

    if is_freeze and active_seg.callout_text:
        callout = _ascii_safe(active_seg.callout_text)
        f_call = load_font(17)
        bbox = draw.textbbox((0, 0), callout, font=f_call)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        cb_w = min(width - 80, tw + 36)
        cx1 = width - 28
        cx0 = cx1 - cb_w
        cy0 = vp_y0 + 36
        cy1 = cy0 + th + 20
        draw.rounded_rectangle(
            (cx0, cy0, cx1, cy1),
            radius=8,
            fill=(15, 23, 42),
            outline=active_seg.badge_color,
            width=2,
        )
        draw.text((cx0 + 18, cy0 + 10 - bbox[1]), callout, font=f_call, fill=active_seg.badge_color)

    # Bottom narration & timeline bar
    draw.rectangle((0, vp_y1, width, height), fill=BG_PANEL)
    draw.line((0, vp_y1, width, vp_y1), fill=BORDER_SUBTLE, width=2)

    px_end = _draw_pill(draw, (20, vp_y1 + 14), active_seg.badge, f_pill, active_seg.badge_color, pad_x=10, pad_y=4)

    # Milestone chips along top-right of footer
    chip_x = max(px_end + 18, width - len(segments) * 96 - 20)
    for seg in segments:
        is_act = seg is active_seg
        c_bg = seg.badge_color if is_act else (32, 46, 72)
        c_fg = (10, 15, 26) if is_act else TEXT_MUTED
        chip_x = _draw_pill(draw, (chip_x, vp_y1 + 15), seg.short_label, f_chip, c_bg, fg_color=c_fg, pad_x=8, pad_y=3, radius=6) + 8
        if chip_x > width - 70:
            break

    nar_lines = _wrap_lines(active_seg.narration, width=116, max_lines=2)
    ny = vp_y1 + 56
    for ln in nar_lines:
        draw.text((22, ny), ln, font=f_nar, fill=TEXT_PRIMARY)
        ny += 30

    # Bottom progress bar
    bar_y0 = height - 6
    draw.rectangle((0, bar_y0, width, height), fill=(26, 36, 56))
    fill_w = int(round(width * max(0.0, min(1.0, clip_progress))))
    if fill_w > 0:
        draw.rectangle((0, bar_y0, fill_w, height), fill=active_seg.badge_color)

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
            rec_r = float(s.get("recovery_success_rate", 0.0)) * 100.0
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
                (f"{rec_r:.1f}%", ACCENT_CYAN),
            ]
            cx = tbl_x0 + 22
            for (val, col), (_, col_w) in zip(row_vals, cols):
                draw.text((cx, ry), val, font=f_row, fill=col)
                cx += col_w
            draw.line((tbl_x0 + 18, ry + 34, tbl_x1 - 18, ry + 34), fill=(36, 50, 78), width=1)
            ry += 56

    draw.rounded_rectangle((56, 600, width - 56, 676), radius=10, fill=(18, 38, 42), outline=ACCENT_GREEN, width=2)
    draw.text(
        (80, 626),
        "Key Finding: VLM closed-loop recovery overcomes missed grasps & low-friction slips where open-loop fails completely.",
        font=f_foot,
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
        if use_streaming and c.video_path.is_file():
            n_src, src_fps = _probe_video_info(c.video_path)
            mem_frames = None
        else:
            mem_frames, src_fps = _read_video_frames(c.video_path)
            n_src = len(mem_frames)
        if n_src <= 0:
            continue
        segs = build_event_segments(c.events, c.episode_meta)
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
    for (_, _n_src, _src_fps, segs, _mem), raw_d in zip(loaded_clips, raw_durations):
        n_play = max(1, int(round((raw_d / speed) * fps)))
        clip_play_counts.append(n_play)
        f_counts = [int(round(s.freeze_sec * fps)) for s in segs]
        clip_freeze_counts.append(f_counts)

        # Compute active segment index per playback frame k
        k_progs = [k / max(1, n_play - 1) for k in range(n_play)]
        k_active: List[int] = []
        for prog in k_progs:
            act = len(segs) - 1
            for si, seg in enumerate(segs):
                if seg.t_start <= prog <= seg.t_end:
                    act = si
                    break
            k_active.append(act)

        trig_map: Dict[int, List[int]] = {}
        for si, seg in enumerate(segs):
            if f_counts[si] <= 0:
                continue
            mid_t = 0.5 * (seg.t_start + seg.t_end)
            chosen_k: Optional[int] = None
            for k in range(n_play):
                if k_active[k] == si and k_progs[k] >= mid_t:
                    chosen_k = k
                    break
            if chosen_k is None:
                for k in range(n_play):
                    if k_progs[k] >= mid_t:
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
        for (entry, n_src, _src_fps, segs, mem_frames), chap_frames, n_play, f_counts, trig_map in zip(
            loaded_clips, chapter_frames_list, clip_play_counts, clip_freeze_counts, clip_freeze_triggers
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
                    src_idx = min(n_src - 1, int(k * (n_src / n_play)))
                    src_frame = cursor.get(src_idx)
                    active_idx = len(segs) - 1
                    for si, seg in enumerate(segs):
                        if seg.t_start <= prog <= seg.t_end:
                            active_idx = si
                            break
                    active_seg = segs[active_idx]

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

                    # Emit pre-scheduled freeze-frame callout(s) at deterministic playback index k
                    for fr_si in trig_map.get(k, []):
                        fr_count = f_counts[fr_si]
                        if fr_count <= 0:
                            continue
                        fr_seg = segs[fr_si]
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
                        for _ in range(fr_count):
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
        clips = auto_discover_clips(videos_dir, logs_dir)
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
