"""Headless offscreen renderer for NDM Gym NeDO ``.npz`` rollouts (``.npz`` -> animated ``.webp``).

Works on any headless Linux server without OpenGL or PyVista using Matplotlib Agg and Pillow (imported lazily inside
``render_rollout_webp`` so geometry helpers remain importable without plotting dependencies).
Borrows upstream ``zhojyu/nedo/render.py``'s palette and lighting constants (pure white background, ``#dda849``
single-component deformable mesh, ``#b8bfc7`` rigid bodies, ambient 0.35, specular 0.1) with flat per-face shading,
no axes/grid/ticks, and the standard NDM Gym mark.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

_BOX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float32,
)
_BOX_FACES = np.array(
    [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 3, 7, 4],
    ],
    dtype=np.int64,
)

# Borrowed from upstream zhojyu/nedo/render.py: _PALETTE[0] (#dda849) single-component mesh, #b8bfc7 rigid bodies.
_DEFORMABLE_RGB = np.array([0xDD, 0xA8, 0x49], dtype=np.float32) / 255.0
_RIGID_RGB = np.array([0xB8, 0xBF, 0xC7], dtype=np.float32) / 255.0
_LIGHT_DIR = np.array([0.45, -0.55, 0.70], dtype=np.float32)
_LIGHT_DIR = _LIGHT_DIR / np.linalg.norm(_LIGHT_DIR)
_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _to_z_up(pts: np.ndarray, up_axis: str) -> np.ndarray:
    """Map coordinates to Z-up for Matplotlib 3D rendering (right-handed ``(x, y, z) -> (x, -z, y)`` for Y-up)."""
    axis = up_axis.strip().lower()
    if axis == "z":
        return pts
    if axis == "y":
        out = np.empty_like(pts)
        out[..., 0] = pts[..., 0]
        out[..., 1] = -pts[..., 2]
        out[..., 2] = pts[..., 1]
        return out
    raise ValueError(f"Unsupported up_axis={up_axis!r}; expected 'z' or 'y'")


def _quat_to_z_up(q_xyzw: np.ndarray, up_axis: str) -> np.ndarray:
    """Left-multiply xyzw quaternions by the +90 deg X rotation matching ``_to_z_up`` when ``up_axis == 'y'``."""
    axis = up_axis.strip().lower()
    if axis == "z":
        return q_xyzw
    if axis == "y":
        s = np.float32(np.sqrt(0.5))
        x, y, z, w = q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2], q_xyzw[..., 3]
        out = np.empty_like(q_xyzw)
        out[..., 0] = s * (x + w)
        out[..., 1] = s * (y - z)
        out[..., 2] = s * (z + y)
        out[..., 3] = s * (w - x)
        return out
    raise ValueError(f"Unsupported up_axis={up_axis!r}; expected 'z' or 'y'")


def _box_quads(pose7: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    rot = _quat_xyzw_to_mat(pose7[3:7])
    verts = (_BOX_CORNERS * half_extents[None, :]) @ rot.T + pose7[:3][None, :]
    return verts[_BOX_FACES]


def _flat_shade(polys: np.ndarray, base_rgb: np.ndarray, *, view_dir: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Compute flat per-face RGBA using upstream lighting coefficients (ambient=0.35, specular=0.10)."""
    e1 = polys[:, 1] - polys[:, 0]
    e2 = polys[:, 2] - polys[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))
    # Two-sided lighting for thin open cloth sheets whose winding faces either side of the camera.
    ndotl = np.abs(normals @ _LIGHT_DIR)
    half_vec = _LIGHT_DIR + view_dir
    half_vec = half_vec / max(float(np.linalg.norm(half_vec)), 1e-12)
    spec = 0.10 * np.power(np.abs(normals @ half_vec), 16.0)
    intensity = np.clip(0.35 + 0.65 * ndotl, 0.0, 1.0)
    rgb = np.clip(base_rgb[None, :] * intensity[:, None] + spec[:, None], 0.0, 1.0)
    rgba = np.empty((len(polys), 4), dtype=np.float32)
    rgba[:, :3] = rgb
    rgba[:, 3] = alpha
    return rgba


def render_rollout_webp(
    npz_path: Path,
    out_webp: Path,
    *,
    title: str | None = None,
    stride: int = 4,
    fps: int = 15,
    elev: float = 20.0,
    azim: float = -52.0,
    up_axis: str | None = None,
    show_axes: bool = False,
) -> Path:
    """Render an exported ``.npz`` rollout into an animated ``.webp`` in upstream white-bg flat-shaded style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image, ImageDraw, ImageFont

    with np.load(npz_path) as d:
        pts_seq = np.asarray(d["particle_q"], dtype=np.float32)
        faces = np.asarray(d["surface_faces"], dtype=np.int64)
        body_q = np.asarray(d["body_q"], dtype=np.float32) if "body_q" in d.files else None
        body_extents = np.asarray(d["body_box_extents"], dtype=np.float32) if "body_box_extents" in d.files else None
        body_verts = np.asarray(d["body_verts"], dtype=np.float32) if "body_verts" in d.files else None
        body_faces = np.asarray(d["body_faces"], dtype=np.int64) if "body_faces" in d.files else None
        if up_axis is not None:
            resolved_up = up_axis.strip().lower()
        elif "up_axis" in d.files:
            resolved_up = str(np.asarray(d["up_axis"]).item()).strip().lower()
        else:
            raise ValueError(
                f"{npz_path} has no 'up_axis' metadata; pass up_axis='z' or up_axis='y' (--up-axis) explicitly."
            )

    pts_seq = _to_z_up(pts_seq, resolved_up)
    if body_verts is not None:
        body_verts = _to_z_up(body_verts, resolved_up)
    if body_q is not None and resolved_up == "y":
        body_q = body_q.copy()
        body_q[..., :3] = _to_z_up(body_q[..., :3], resolved_up)
        body_q[..., 3:7] = _quat_to_z_up(body_q[..., 3:7], resolved_up)

    # Fixed bounding box across the whole episode so nothing jumps or flickers frame to frame.
    all_pts = [pts_seq.reshape(-1, 3)]
    if body_q is not None and body_q.size:
        all_pts.append(body_q[..., :3].reshape(-1, 3))
    if body_verts is not None and body_verts.size:
        all_pts.append(body_verts.reshape(-1, 3))
    merged = np.concatenate(all_pts, axis=0)
    lo, hi = merged.min(axis=0), merged.max(axis=0)
    center = 0.5 * (lo + hi)
    span = float(max((hi - lo).max() * 0.44, 0.12))

    el_r, az_r = np.deg2rad(elev), np.deg2rad(azim)
    view_dir = np.array([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)], dtype=np.float32)

    frames: list[Image.Image] = []
    fig = plt.figure(figsize=(6.4, 4.8), dpi=100, facecolor="#ffffff")
    ax = fig.add_subplot(111, projection="3d", facecolor="#ffffff")
    if not show_axes:
        fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    # Preload house NDM Gym mark font matching tools/render.py:draw_mark (no mujoco import).
    mark_h = 480
    mark_size = round(20 * mark_h / 432)
    mark_font = ImageFont.truetype(_BOLD_FONT, mark_size) if os.path.exists(_BOLD_FONT) else ImageFont.load_default(size=mark_size)
    mark_margin = round(12 * mark_h / 432)
    mark_fill = (28, 30, 34, 110)

    for t in range(0, len(pts_seq), max(1, stride)):
        ax.cla()
        ax.set_facecolor("#ffffff")
        tris = pts_seq[t][faces]
        deform_rgba = _flat_shade(tris, _DEFORMABLE_RGB, view_dir=view_dir, alpha=1.0)
        # Match face colors on polygon edges (lw=0.35, antialiaseds=False) to seal Matplotlib Agg triangle seams.
        poly = Poly3DCollection(
            tris,
            facecolors=deform_rgba,
            edgecolors=deform_rgba,
            linewidths=0.35,
            antialiaseds=False,
            shade=False,
        )
        ax.add_collection3d(poly)

        if body_verts is not None and body_faces is not None:
            b_tris = body_verts[t][body_faces]
            b_rgba = _flat_shade(b_tris, _RIGID_RGB, view_dir=view_dir, alpha=1.0)
            b_poly = Poly3DCollection(
                b_tris,
                facecolors=b_rgba,
                edgecolors=b_rgba,
                linewidths=0.35,
                antialiaseds=False,
                shade=False,
            )
            ax.add_collection3d(b_poly)
        elif body_q is not None and body_q.size:
            if body_extents is not None and len(body_extents) == body_q.shape[1]:
                quads = np.concatenate([_box_quads(body_q[t, bi], body_extents[bi]) for bi in range(body_q.shape[1])], axis=0)
                b_rgba = _flat_shade(quads, _RIGID_RGB, view_dir=view_dir, alpha=0.98)
                b_poly = Poly3DCollection(quads, facecolors=b_rgba, edgecolors="#8e96a0", linewidths=0.25, shade=False)
                ax.add_collection3d(b_poly)
            else:
                bp = body_q[t, :, :3]
                ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], c="#8e96a0", s=60, depthshade=True)

        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        z_floor = max(0.0, center[2] - span) if (resolved_up == "z" and lo[2] >= -0.02) else (center[2] - span)
        ax.set_zlim(z_floor, center[2] + span)
        ax.set_box_aspect((1.0, 1.0, 1.0))
        ax.view_init(elev=elev, azim=azim)
        if show_axes:
            if title:
                ax.set_title(f"{title}  (frame {t})", fontsize=11, fontweight="bold", color="#1d2733", pad=6)
            ax.tick_params(labelsize=7, colors="#5a6573")
        else:
            ax.set_axis_off()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frame_img = Image.fromarray(rgba, mode="RGBA")
        overlay = Image.new("RGBA", frame_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        w_img, h_img = frame_img.size
        mark = "NDM Gym"
        mx = w_img - mark_margin - draw.textlength(mark, font=mark_font)
        my = h_img - mark_margin - mark_font.size
        draw.text((mx, my), mark, font=mark_font, fill=mark_fill)
        frames.append(Image.alpha_composite(frame_img, overlay).convert("RGB"))

    plt.close(fig)
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0, quality=85)
    return out_webp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render an exported NeDO .npz rollout into a .webp animation")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--elev", type=float, default=20.0)
    ap.add_argument("--azim", type=float, default=-52.0)
    ap.add_argument(
        "--up-axis",
        type=str.lower,
        choices=["y", "z"],
        default=None,
        help="Override or supply up_axis when missing in .npz (y or z, case-insensitive)",
    )
    ap.add_argument("--axes", action="store_true", help="Show diagnostic 3D axes/ticks/title instead of clean white style")
    args = ap.parse_args(argv)
    out = render_rollout_webp(
        args.npz,
        args.out,
        title=args.title,
        stride=args.stride,
        fps=args.fps,
        elev=args.elev,
        azim=args.azim,
        up_axis=args.up_axis,
        show_axes=args.axes,
    )
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
