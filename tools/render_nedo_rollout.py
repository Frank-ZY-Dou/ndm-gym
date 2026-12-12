"""Headless offscreen renderer for NDM Gym NeDO ``.npz`` rollouts (``.npz`` -> animated ``.webp``).

Works on any headless Linux server without OpenGL or PyVista using Matplotlib Agg and Pillow.
Reads ``.npz`` files exported by ``NedoNewtonEnv.record_episode`` or ``export_standalone_npz``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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


def _box_quads(pose7: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    rot = _quat_xyzw_to_mat(pose7[3:7])
    verts = (_BOX_CORNERS * half_extents[None, :]) @ rot.T + pose7[:3][None, :]
    return verts[_BOX_FACES]


def render_rollout_webp(
    npz_path: Path,
    out_webp: Path,
    *,
    title: str = "NDM Gym · NeDO",
    stride: int = 4,
    fps: int = 15,
    elev: float = 24.0,
    azim: float = -52.0,
) -> Path:
    """Render an exported ``.npz`` rollout into an animated ``.webp`` with one NDM Gym watermark."""
    with np.load(npz_path) as d:
        pts_seq = np.asarray(d["particle_q"], dtype=np.float32)
        faces = np.asarray(d["surface_faces"], dtype=np.int64)
        body_q = np.asarray(d["body_q"], dtype=np.float32) if "body_q" in d.files else None
        body_extents = np.asarray(d["body_box_extents"], dtype=np.float32) if "body_box_extents" in d.files else None
        body_verts = np.asarray(d["body_verts"], dtype=np.float32) if "body_verts" in d.files else None
        body_faces = np.asarray(d["body_faces"], dtype=np.int64) if "body_faces" in d.files else None

    # Fixed bounding box across the whole episode so nothing jumps or flickers frame to frame.
    all_pts = [pts_seq.reshape(-1, 3)]
    if body_q is not None and body_q.size:
        all_pts.append(body_q[..., :3].reshape(-1, 3))
    if body_verts is not None and body_verts.size:
        all_pts.append(body_verts.reshape(-1, 3))
    merged = np.concatenate(all_pts, axis=0)
    lo, hi = merged.min(axis=0), merged.max(axis=0)
    center = 0.5 * (lo + hi)
    span = float(max((hi - lo).max() * 0.62, 0.12))

    frames: list[Image.Image] = []
    fig = plt.figure(figsize=(6.4, 4.8), dpi=100, facecolor="#f7f9fc")
    ax = fig.add_subplot(111, projection="3d", facecolor="#f7f9fc")
    # Place the watermark once on the figure so it never stacks across frames.
    fig.text(0.98, 0.02, "NDM Gym", ha="right", va="bottom", fontsize=9, fontweight="bold", color="#3a4a5c")

    for t in range(0, len(pts_seq), max(1, stride)):
        ax.cla()
        ax.set_facecolor("#f7f9fc")
        tris = pts_seq[t][faces]
        poly = Poly3DCollection(tris, facecolor="#4c9be8", edgecolor="#2b5f9e", linewidths=0.18, alpha=0.90)
        ax.add_collection3d(poly)

        if body_verts is not None and body_faces is not None:
            b_tris = body_verts[t][body_faces]
            b_poly = Poly3DCollection(b_tris, facecolor="#d9dce2", edgecolor="#9aa2b1", linewidths=0.1, alpha=0.85)
            ax.add_collection3d(b_poly)
        elif body_q is not None and body_q.size:
            if body_extents is not None and len(body_extents) == body_q.shape[1]:
                quads = np.concatenate([_box_quads(body_q[t, bi], body_extents[bi]) for bi in range(body_q.shape[1])], axis=0)
                b_poly = Poly3DCollection(quads, facecolor="#d97254", edgecolor="#7d3a27", linewidths=0.5, alpha=0.88)
                ax.add_collection3d(b_poly)
            else:
                bp = body_q[t, :, :3]
                ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], c="#e06d53", s=70, depthshade=True)

        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(max(0.0, center[2] - span), center[2] + span)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"{title}  (frame {t})", fontsize=11, fontweight="bold", color="#1d2733", pad=6)
        ax.tick_params(labelsize=7, colors="#5a6573")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))

    plt.close(fig)
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0, quality=82)
    return out_webp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render an exported NeDO .npz rollout into a .webp animation")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", type=str, default="NDM Gym · NeDO")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args(argv)
    out = render_rollout_webp(args.npz, args.out, title=args.title, stride=args.stride, fps=args.fps)
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
