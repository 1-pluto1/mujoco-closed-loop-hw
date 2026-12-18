"""Pure RGB-D visual 3D estimation (no simulator ground-truth coordinates).

1. Overlays a crisp 0..100 normalized coordinate grid onto the third-person RGB view
   so the VLM can accurately output 2D image coordinates (x_norm, y_norm).
2. Unprojects (x_norm, y_norm) + metric depth map through the camera intrinsics (K)
   and extrinsics (T_w_c) into 3D world coordinates [X, Y, Z].
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _grid_font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_coordinate_grid(
    rgb: np.ndarray,
    step: int = 10,
    scale: int = 2,
    max_dim: int = 512,
) -> Image.Image:
    """Resize RGB image (capped at max_dim to save VLM vision tokens) and overlay a 0..100 grid."""
    base = Image.fromarray(rgb).convert("RGB")
    w0, h0 = base.size
    w, h = w0 * scale, h0 * scale
    if max_dim > 0 and max(w, h) > max_dim:
        ratio = float(max_dim) / float(max(w, h))
        w = max(64, int(round(w * ratio)))
        h = max(64, int(round(h * ratio)))
    img = base.resize((w, h), Image.Resampling.BILINEAR).convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _grid_font(12)

    for pct in range(step, 100, step):
        x = int(round(pct / 100.0 * (w - 1)))
        y = int(round(pct / 100.0 * (h - 1)))
        color = (255, 255, 0, 120) if pct % 20 == 0 else (255, 255, 255, 65)
        draw.line([(x, 0), (x, h - 1)], fill=color, width=1)
        draw.line([(0, y), (w - 1, y)], fill=color, width=1)
        if pct % 20 == 0:
            draw.rectangle([(x - 11, 2), (x + 13, 16)], fill=(0, 0, 0, 175))
            draw.text((x - 9, 2), str(pct), font=font, fill=(255, 255, 120, 255))
            draw.rectangle([(2, y - 7), (24, y + 8)], fill=(0, 0, 0, 175))
            draw.text((4, y - 7), str(pct), font=font, fill=(255, 255, 120, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


def unproject_norm_xy_to_world(
    x_norm: float,
    y_norm: float,
    depth_up_m: np.ndarray,
    K: np.ndarray,
    T_w_c: np.ndarray,
    surface_offset_m: float = 0.025,
    patch_radius: int = 2,
    is_upright_rotated_180: bool = True,
) -> np.ndarray:
    """Convert normalized (x_norm, y_norm) in [0, 100] on the upright image to 3D world XYZ.

    Args:
        x_norm: Horizontal coordinate 0 (left) .. 100 (right).
        y_norm: Vertical coordinate 0 (top) .. 100 (bottom).
        depth_up_m: (H, W) metric depth map aligned with the upright RGB image.
        K: (3, 3) camera intrinsic matrix.
        T_w_c: (4, 4) camera-to-world homogeneous matrix.
        surface_offset_m: Small offset along viewing ray from front surface into object center.
        patch_radius: Median depth patch half-size for robustness against edge pixels.
        is_upright_rotated_180: Deprecated compatibility argument (ignored). Both LIBERO
            (flipped upright via ``[::-1, :]``) and RoboTwin already provide upright RGB-D
            images using direct OpenCV pixel conventions matching ``K`` and ``T_w_c``.
    """
    _ = is_upright_rotated_180  # Kept solely for backward-compatible kwargs callers
    h, w = depth_up_m.shape[:2]
    x_clamped = float(np.clip(x_norm, 1.0, 99.0))
    y_clamped = float(np.clip(y_norm, 1.0, 99.0))

    u_up = x_clamped / 100.0 * (w - 1)
    v_up = y_clamped / 100.0 * (h - 1)
    iu, iv = int(round(u_up)), int(round(v_up))

    y0, y1 = max(0, iv - patch_radius), min(h, iv + patch_radius + 1)
    x0, x1 = max(0, iu - patch_radius), min(w, iu + patch_radius + 1)
    patch = depth_up_m[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.1) & (patch < 5.0)]
    z_m = float(np.median(valid)) if valid.size > 0 else float(depth_up_m[iv, iu])

    # Direct OpenCV pixel convention: (u_up, v_up) on the upright image aligns directly
    # with K and T_w_c (no 180-degree pixel inversion needed).
    ray_c = np.linalg.inv(K) @ np.array([u_up, v_up, 1.0], dtype=np.float64) * (z_m + float(surface_offset_m))
    p_w = (T_w_c @ np.array([ray_c[0], ray_c[1], ray_c[2], 1.0], dtype=np.float64))[:3]

    # Clamp Z to physically valid tabletop bounds so an outlier pixel never drives into the table
    p_w[2] = float(np.clip(p_w[2], 0.015, 0.25))
    return p_w
