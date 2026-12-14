"""Headless offscreen renderer for NDM Gym NeDO ``.npz`` rollouts (``.npz`` -> animated ``.webp``).

Supports both a zero-OpenGL CPU backend (Matplotlib Agg / NumPy Z-buffer + Pillow) and a studio PBR backend
(``--backend filament``, using Open3D Filament offscreen rendering with IBL, soft PCF shadows, SSAO, ACES tone
mapping, beveled rigid grippers, and a seamless white shadow-catcher studio floor). All plotting/rendering libraries
are imported lazily so pure-NumPy geometry helpers remain importable without optional rendering dependencies.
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

# Borrowed from upstream zhojyu/nedo/render.py: _PALETTE colors, #b8bfc7 rigid bodies, ambient 0.35, specular 0.1.
_STANDALONE_PALETTE = (
    "#dda849",
    "#277da8",
    "#a061a8",
    "#409c7d",
    "#da715e",
    "#758abd",
    "#bfad78",
    "#c58d68",
    "#639cad",
    "#b98095",
    "#8da36a",
    "#be8752",
    "#8c83a4",
    "#b5b0a0",
)
_DEFORMABLE_RGB = np.array([0xDD, 0xA8, 0x49], dtype=np.float32) / 255.0
_RIGID_RGB = np.array([0xB8, 0xBF, 0xC7], dtype=np.float32) / 255.0
_LIGHT_DIR = np.array([0.45, -0.55, 0.70], dtype=np.float32)
_LIGHT_DIR = _LIGHT_DIR / np.linalg.norm(_LIGHT_DIR)
_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def _compute_crease_normals(verts: np.ndarray, faces: np.ndarray, cos_thresh: float = 0.866) -> np.ndarray:
    """Per-corner normals: smooth across faces within ~30 deg, crisp flat across sharp creases."""
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_u = np.divide(fn, np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-12))
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn_u = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12))
    cn = np.empty((len(faces), 3, 3), dtype=np.float64)
    for k in range(3):
        v_k = vn_u[faces[:, k]]
        dot = (v_k * fn_u).sum(axis=-1, keepdims=True)
        cn[:, k, :] = np.where(dot >= cos_thresh, v_k, fn_u)
    return cn


def _rasterize_ortho_frame(
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    center: np.ndarray,
    direction: np.ndarray,
    parallel_scale: float,
    width: int,
    height: int,
    *,
    ssaa: int = 2,
) -> np.ndarray:
    """Pure-CPU orthographic Z-buffer rasterizer with crease-aware Phong shading (matches upstream ``render.py``)."""
    from PIL import Image

    W, H = width * ssaa, height * ssaa
    fwd = -np.asarray(direction, dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    cam_up = np.cross(right, fwd)
    c = np.asarray(center, dtype=np.float64)
    half_h = float(parallel_scale)
    half_w = half_h * (W / H)
    l_dir = -fwd * 0.80 + cam_up * 0.45 + right * 0.35
    l_dir = l_dir / max(float(np.linalg.norm(l_dir)), 1e-12)
    h_vec = l_dir - fwd
    h_vec = h_vec / max(float(np.linalg.norm(h_vec)), 1e-12)

    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    img = np.ones((H, W, 3), dtype=np.float32)

    for verts, faces, base_rgb in meshes:
        if len(faces) == 0:
            continue
        v = verts.astype(np.float64)
        cn = _compute_crease_normals(v, faces)
        ndotl = np.abs(cn @ l_dir)
        spec = 0.10 * np.power(np.abs(cn @ h_vec), 16.0)
        inten = np.clip(0.35 + 0.65 * ndotl, 0.0, 1.0)
        crgb = np.clip(base_rgb[None, None, :] * inten[:, :, None] + spec[:, :, None], 0.0, 1.0).astype(np.float32)

        rel = v - c[None, :]
        sx = ((rel @ right) / half_w * 0.5 + 0.5) * W
        sy = (0.5 - (rel @ cam_up) / half_h * 0.5) * H
        sz = (rel @ fwd).astype(np.float32)

        x0, x1, x2 = sx[faces[:, 0]], sx[faces[:, 1]], sx[faces[:, 2]]
        y0, y1, y2 = sy[faces[:, 0]], sy[faces[:, 1]], sy[faces[:, 2]]
        z0, z1, z2 = sz[faces[:, 0]], sz[faces[:, 1]], sz[faces[:, 2]]
        c0, c1, c2 = crgb[:, 0], crgb[:, 1], crgb[:, 2]

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        valid = np.abs(area) > 1e-4
        x0, x1, x2 = x0[valid], x1[valid], x2[valid]
        y0, y1, y2 = y0[valid], y1[valid], y2[valid]
        z0, z1, z2 = z0[valid], z1[valid], z2[valid]
        c0, c1, c2 = c0[valid], c1[valid], c2[valid]
        inv_a = 1.0 / area[valid]

        xmin = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
        xmax = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
        ymin = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
        ymax = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
        inb = (xmax >= xmin) & (ymax >= ymin)
        if not inb.any():
            continue
        x0, x1, x2 = x0[inb], x1[inb], x2[inb]
        y0, y1, y2 = y0[inb], y1[inb], y2[inb]
        z0, z1, z2 = z0[inb], z1[inb], z2[inb]
        c0, c1, c2 = c0[inb], c1[inb], c2[inb]
        inv_a = inv_a[inb]
        xmin, xmax, ymin, ymax = xmin[inb], xmax[inb], ymin[inb], ymax[inb]

        bw = xmax - xmin + 1
        bh = ymax - ymin + 1
        n_pix = bw * bh
        large_idx = np.where(n_pix > 256)[0]
        small_idx = np.where(n_pix <= 256)[0]

        for ti in large_idx:
            xs = np.arange(xmin[ti], xmax[ti] + 1, dtype=np.float64)[None, :] + 0.5
            ys = np.arange(ymin[ti], ymax[ti] + 1, dtype=np.float64)[:, None] + 0.5
            w0 = ((x1[ti] - xs) * (y2[ti] - ys) - (x2[ti] - xs) * (y1[ti] - ys)) * inv_a[ti]
            w1 = ((x2[ti] - xs) * (y0[ti] - ys) - (x0[ti] - xs) * (y2[ti] - ys)) * inv_a[ti]
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            zz = (w0 * z0[ti] + w1 * z1[ti] + w2 * z2[ti]).astype(np.float32)
            sub_z = zbuf[ymin[ti] : ymax[ti] + 1, xmin[ti] : xmax[ti] + 1]
            hit = inside & (zz < sub_z)
            if hit.any():
                sub_z[hit] = zz[hit]
                col = w0[hit, None] * c0[ti] + w1[hit, None] * c1[ti] + w2[hit, None] * c2[ti]
                img[ymin[ti] : ymax[ti] + 1, xmin[ti] : xmax[ti] + 1][hit] = col

        if len(small_idx):
            s_bw = bw[small_idx]
            s_np = n_pix[small_idx]
            tot = int(s_np.sum())
            tri_id = np.repeat(small_idx, s_np)
            starts = np.cumsum(s_np) - s_np
            local = np.arange(tot, dtype=np.int32) - np.repeat(starts, s_np)
            s_bw_r = np.repeat(s_bw, s_np)
            px = xmin[tri_id] + (local % s_bw_r)
            py = ymin[tri_id] + (local // s_bw_r)
            fx = px.astype(np.float64) + 0.5
            fy = py.astype(np.float64) + 0.5
            w0 = ((x1[tri_id] - fx) * (y2[tri_id] - fy) - (x2[tri_id] - fx) * (y1[tri_id] - fy)) * inv_a[tri_id]
            w1 = ((x2[tri_id] - fx) * (y0[tri_id] - fy) - (x0[tri_id] - fx) * (y2[tri_id] - fy)) * inv_a[tri_id]
            w2 = 1.0 - w0 - w1
            m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if m.any():
                px, py, tri_id = px[m], py[m], tri_id[m]
                w0, w1, w2 = w0[m], w1[m], w2[m]
                zz = (w0 * z0[tri_id] + w1 * z1[tri_id] + w2 * z2[tri_id]).astype(np.float32)
                order = np.argsort(-zz)
                px, py, zz = px[order], py[order], zz[order]
                tri_id = tri_id[order]
                w0, w1, w2 = w0[order], w1[order], w2[order]
                col = (w0[:, None] * c0[tri_id] + w1[:, None] * c1[tri_id] + w2[:, None] * c2[tri_id]).astype(np.float32)
                flat_idx = py * W + px
                zflat = zbuf.ravel()
                keep = zz < zflat[flat_idx]
                if keep.any():
                    flat_idx = flat_idx[keep]
                    zflat[flat_idx] = zz[keep]
                    img.reshape(-1, 3)[flat_idx] = col[keep]

    rgb8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    if ssaa > 1:
        return np.asarray(Image.fromarray(rgb8).resize((width, height), Image.LANCZOS))
    return rgb8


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


def render_standalone_webp(
    npz_path: Path,
    out_webp: Path,
    *,
    plan_yaml: Path | None = None,
    stride: int = 4,
    fps: int = 18,
    width: int = 640,
    height: int = 480,
    parallel_scale: float | None = None,
    ssaa: int = 2,
    quality: int = 85,
) -> Path:
    """Render an upstream standalone ``zhojyu/nedo`` ``rollout.npz`` into a white-bg animated ``.webp``."""
    from PIL import Image, ImageDraw, ImageFont

    if width <= 0 or height <= 0 or ssaa < 1:
        raise ValueError(f"Expected positive width/height and ssaa >= 1; got width={width}, height={height}, ssaa={ssaa}")

    render_cfg: dict = {}
    if plan_yaml is not None:
        if not plan_yaml.is_file():
            raise FileNotFoundError(f"plan_yaml not found: {plan_yaml}")
        plan_path: Path | None = plan_yaml
    else:
        candidate = npz_path.parent / "plan.yaml"
        plan_path = candidate if candidate.is_file() else None
    if plan_path is not None:
        import yaml

        loaded = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
        render_cfg = loaded.get("render") or {}

    with np.load(npz_path) as d:
        cloth = np.asarray(d["positions"], dtype=np.float32)
        faces = np.asarray(d["faces"], dtype=np.int64)
        body = np.asarray(d["body_positions"], dtype=np.float32) if "body_positions" in d.files else np.empty((len(cloth), 0, 3), np.float32)
        body_faces = np.asarray(d["body_faces"], dtype=np.int64) if "body_faces" in d.files else np.empty((0, 3), np.int64)
        if "face_component_id" in d.files:
            face_comps = np.asarray(d["face_component_id"], dtype=np.int32)
        elif "component_id" in d.files:
            face_comps = np.asarray(d["component_id"], dtype=np.int32)[faces[:, 0]]
        else:
            face_comps = np.zeros(len(faces), dtype=np.int32)
    if len(cloth) == 0:
        raise ValueError(f"{npz_path} contains zero rollout frames")

    direction = np.asarray(render_cfg.get("direction", [0.0, 0.0, 3.0]), dtype=np.float64)
    fixed_center = np.asarray(render_cfg["center"], dtype=np.float64) if "center" in render_cfg else None
    framing = body if body.shape[1] else cloth
    if parallel_scale is not None:
        pscale = float(parallel_scale)
    elif "parallel_scale" in render_cfg:
        pscale = float(render_cfg["parallel_scale"])
    else:
        pscale = max(float(np.ptp(framing[0, :, 1])) * 0.58, 0.1)

    comp_ids = [int(c) for c in np.unique(face_comps)]
    comp_faces = [(faces[face_comps == cid], _hex_to_rgb(_STANDALONE_PALETTE[cid % len(_STANDALONE_PALETTE)])) for cid in comp_ids]

    mark_size = round(20 * height / 432)
    mark_font = ImageFont.truetype(_BOLD_FONT, mark_size) if os.path.exists(_BOLD_FONT) else ImageFont.load_default(size=mark_size)
    mark_margin = round(12 * height / 432)
    mark_fill = (28, 30, 34, 110)

    frames: list[Image.Image] = []
    for t in range(0, len(cloth), max(1, stride)):
        center = fixed_center if fixed_center is not None else 0.5 * (framing[t].min(axis=0) + framing[t].max(axis=0))
        meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if len(body_faces):
            meshes.append((body[t], body_faces, _RIGID_RGB))
        for cf, rgb in comp_faces:
            meshes.append((cloth[t], cf, rgb))
        arr = _rasterize_ortho_frame(meshes, center, direction, pscale, width, height, ssaa=ssaa)
        frame_img = Image.fromarray(arr, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", frame_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        mark = "NDM Gym"
        mx = width - mark_margin - draw.textlength(mark, font=mark_font)
        my = height - mark_margin - mark_font.size
        draw.text((mx, my), mark, font=mark_font, fill=mark_fill)
        frames.append(Image.alpha_composite(frame_img, overlay).convert("RGB"))

    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0, quality=quality)
    return out_webp


def _draw_house_mark(rgb: np.ndarray) -> "object":
    """Composite the standard NDM Gym bottom-right mark onto an ``(H, W, 3)`` uint8 RGB array."""
    from PIL import Image, ImageDraw, ImageFont

    frame_img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    width, height = frame_img.size
    mark_size = round(20 * height / 432)
    mark_font = ImageFont.truetype(_BOLD_FONT, mark_size) if os.path.exists(_BOLD_FONT) else ImageFont.load_default(size=mark_size)
    mark_margin = round(12 * height / 432)
    overlay = Image.new("RGBA", frame_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    mark = "NDM Gym"
    mx = width - mark_margin - draw.textlength(mark, font=mark_font)
    my = height - mark_margin - mark_font.size
    draw.text((mx, my), mark, font=mark_font, fill=(28, 30, 34, 110))
    return Image.alpha_composite(frame_img, overlay).convert("RGB")


def _zup_to_yup(pts: np.ndarray) -> np.ndarray:
    """Right-handed Z-up -> Y-up transform ``(x, y, z) -> (x, z, -y)`` for Y-up studio IBL alignment."""
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def _filament_split_crease_mesh(verts: np.ndarray, faces: np.ndarray, crease_deg: float = 38.0):
    import open3d as o3d

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_u = np.divide(fn, np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-12))
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn_u = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12))

    cos_t = np.cos(np.deg2rad(crease_deg))
    out_v = v[f.reshape(-1)]
    out_n = np.empty_like(out_v)
    for k in range(3):
        vk = vn_u[f[:, k]]
        dot = (vk * fn_u).sum(axis=-1, keepdims=True)
        out_n[k::3] = np.where(dot >= cos_t, vk, fn_u)
    out_f = np.arange(len(out_v), dtype=np.int32).reshape(-1, 3)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(out_v)
    mesh.triangles = o3d.utility.Vector3iVector(out_f)
    mesh.vertex_normals = o3d.utility.Vector3dVector(out_n)
    return mesh


def _filament_smooth_mesh(verts: np.ndarray, faces: np.ndarray, *, double_sided: bool = False, offset: float = 0.00035):
    import open3d as o3d

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn_u = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12))

    mesh = o3d.geometry.TriangleMesh()
    if not double_sided:
        mesh.vertices = o3d.utility.Vector3dVector(v)
        mesh.triangles = o3d.utility.Vector3iVector(f.astype(np.int32))
        mesh.vertex_normals = o3d.utility.Vector3dVector(vn_u)
        return mesh

    n = len(v)
    mesh.vertices = o3d.utility.Vector3dVector(np.vstack([v + offset * vn_u, v - offset * vn_u]))
    mesh.triangles = o3d.utility.Vector3iVector(np.vstack([f, f[:, [0, 2, 1]] + n]).astype(np.int32))
    mesh.vertex_normals = o3d.utility.Vector3dVector(np.vstack([vn_u, -vn_u]))
    return mesh


def _filament_beveled_box(half_extents: np.ndarray, bevel: float = 0.0028) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    hx, hy, hz = [float(x) for x in half_extents]
    b = min(bevel, 0.22 * min(hx, hy, hz))
    pts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx * (hx - b), sy * hy, sz * (hz - b)])
                pts.append([sx * hx, sy * (hy - b), sz * (hz - b)])
                pts.append([sx * (hx - b), sy * (hy - b), sz * hz])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    hull, _ = pcd.compute_convex_hull()
    return np.asarray(hull.vertices, dtype=np.float64), np.asarray(hull.triangles, dtype=np.int64)


def _filament_assign_box_uvs(mesh, scale: float = 0.8) -> None:
    import open3d as o3d

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int64)
    n = np.asarray(mesh.vertex_normals, dtype=np.float64)
    dom = np.argmax(np.abs(n[f].mean(axis=1)), axis=1)
    uvs = np.empty((len(f) * 3, 2), dtype=np.float64)
    for ti in range(len(f)):
        pts = v[f[ti]] / scale
        d = dom[ti]
        uv = pts[:, [0, 2]] if d == 1 else (pts[:, [2, 1]] if d == 0 else pts[:, [0, 1]])
        uvs[ti * 3 : ti * 3 + 3] = np.mod(uv + 10.0, 1.0)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uvs)


def _filament_floor_yup(center_xz: tuple[float, float], y_level: float, radius: float):
    import open3d as o3d

    cx, cz = center_xz
    verts = np.array(
        [
            [cx - radius, y_level, cz - radius],
            [cx + radius, y_level, cz - radius],
            [cx + radius, y_level, cz + radius],
            [cx - radius, y_level, cz + radius],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.vertex_normals = o3d.utility.Vector3dVector(np.tile([[0.0, 1.0, 0.0]], (4, 1)))
    return mesh


def _filament_mat_pbr(
    rgb: tuple[float, float, float],
    *,
    roughness: float = 0.75,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    reflectance: float = 0.35,
):
    import open3d as o3d

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [rgb[0], rgb[1], rgb[2], 1.0]
    mat.base_roughness = roughness
    mat.base_metallic = metallic
    mat.base_clearcoat = clearcoat
    mat.base_clearcoat_roughness = 0.26
    mat.base_reflectance = reflectance
    return mat


def _filament_slate_material():
    import open3d as o3d
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, (256, 256))
    mottle = 0.65 * gaussian_filter(noise, 10.0, mode="wrap") + 0.35 * gaussian_filter(noise, 2.5, mode="wrap")
    mottle = mottle / (np.std(mottle) + 1e-6)
    base = np.array([116.0, 121.0, 129.0], dtype=np.float64)[None, None, :] + mottle[:, :, None] * 3.8
    rgb = np.clip(base, 88, 155).astype(np.uint8)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.albedo_img = o3d.geometry.Image(np.ascontiguousarray(rgb))
    mat.base_color = [1.0, 1.0, 1.0, 1.0]
    mat.base_roughness = 0.88
    mat.base_metallic = 0.02
    mat.base_reflectance = 0.24
    return mat


def _filament_setup_studio(width: int, height: int, sun_dir: list[float], fill_dir: list[float], *, sun_i: float = 82000.0, ibl_i: float = 54000.0):
    import open3d as o3d

    ren = o3d.visualization.rendering.OffscreenRenderer(width, height)
    s = ren.scene
    s.set_background([1.0, 1.0, 1.0, 1.0])
    s.scene.set_indirect_light(str(Path(o3d.__file__).parent / "resources" / "brightday"))
    s.scene.enable_indirect_light(True)
    s.scene.set_indirect_light_intensity(ibl_i)
    s.scene.set_sun_light(sun_dir, [1.0, 0.99, 0.97], sun_i)
    s.scene.enable_sun_light(True)
    s.scene.add_directional_light("fill", [0.92, 0.96, 1.0], fill_dir, 24000.0, False)
    s.view.set_shadowing(True, o3d.visualization.rendering.View.ShadowType.PCF)
    s.view.set_ambient_occlusion(True, ssct_enabled=True)
    s.view.set_antialiasing(True, False)
    s.view.set_sample_count(4)
    cg = o3d.visualization.rendering.ColorGrading(
        o3d.visualization.rendering.ColorGrading.Quality.HIGH,
        o3d.visualization.rendering.ColorGrading.ToneMapping.ACES,
    )
    s.view.set_color_grading(cg)
    return ren


def _filament_composite_shadow_catcher(
    ren,
    floor_mesh,
    mat_floor,
    *,
    shadow_strength: float = 0.90,
    shadow_blur: float = 4.2,
    lift_gamma: float = 0.90,
) -> np.ndarray:
    """Two-pass seamless white studio cyclorama composite with soft area-light shadow extraction."""
    import open3d as o3d
    from scipy.ndimage import gaussian_filter

    s = ren.scene
    img_subj = np.asarray(ren.render_to_image()).astype(np.float32) / 255.0
    depth_subj = np.asarray(ren.render_to_depth_image(z_in_view_space=False))
    is_subj = depth_subj < 0.9999

    s.add_geometry("__shadow_floor", floor_mesh, mat_floor)
    s.scene.geometry_shadows("__shadow_floor", False, True)
    img_with_sh = np.asarray(ren.render_to_image()).astype(np.float32) / 255.0
    depth_floor = np.asarray(ren.render_to_depth_image(z_in_view_space=False))
    is_floor = (~is_subj) & (depth_floor < 0.9999)

    s.view.set_shadowing(False, o3d.visualization.rendering.View.ShadowType.PCF)
    img_no_sh = np.asarray(ren.render_to_image()).astype(np.float32) / 255.0
    s.view.set_shadowing(True, o3d.visualization.rendering.View.ShadowType.PCF)
    s.remove_geometry("__shadow_floor")

    lum_sh = img_with_sh.mean(axis=-1)
    lum_no = np.maximum(img_no_sh.mean(axis=-1), 0.15)
    raw_shadow = np.clip(1.0 - lum_sh / lum_no, 0.0, 1.0)
    raw_shadow = np.where(is_floor, np.clip((raw_shadow - 0.025) / 0.58, 0.0, 1.0), 0.0)
    soft_shadow = gaussian_filter(raw_shadow, sigma=shadow_blur)
    contact = gaussian_filter(raw_shadow, sigma=1.2)
    shadow = np.clip(0.76 * soft_shadow + 0.34 * contact, 0.0, 1.0)

    h, w = img_subj.shape[:2]
    bg = np.ones((h, w, 3), dtype=np.float32)
    sh_col = np.array([0.66, 0.69, 0.75], dtype=np.float32)
    floor_comp = bg * (1.0 - shadow_strength * shadow[:, :, None] * (1.0 - sh_col[None, None, :]))

    subj_lifted = np.power(np.clip(img_subj * 1.08, 0.0, 1.0), lift_gamma)
    edge_alpha = gaussian_filter(is_subj.astype(np.float32), sigma=0.55)
    alpha = np.where(is_subj, 1.0, np.clip(edge_alpha * 1.45, 0.0, 1.0))[:, :, None]
    out = alpha * subj_lifted + (1.0 - alpha) * floor_comp
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _render_newton_filament(
    npz_path: Path,
    out_webp: Path,
    *,
    stride: int = 3,
    fps: int = 18,
    width: int = 640,
    height: int = 480,
    up_axis: str | None = None,
    quality: int = 86,
) -> Path:
    """Studio Filament PBR renderer for Newton deformable-grasp ``.npz`` rollouts."""
    with np.load(npz_path) as d:
        pts_seq = np.asarray(d["particle_q"], dtype=np.float32)
        faces = np.asarray(d["surface_faces"], dtype=np.int64)
        body_q = np.asarray(d["body_q"], dtype=np.float32) if "body_q" in d.files else None
        body_extents = np.asarray(d["body_box_extents"], dtype=np.float32) if "body_box_extents" in d.files else None
        if up_axis is not None:
            resolved_up = up_axis.strip().lower()
        elif "up_axis" in d.files:
            resolved_up = str(np.asarray(d["up_axis"]).item()).strip().lower()
        else:
            raise ValueError(
                f"{npz_path} has no 'up_axis' metadata; pass up_axis='z' or up_axis='y' (--up-axis) explicitly."
            )

    is_cloth = "cloth" in npz_path.stem.lower() or float(np.ptp(pts_seq[0, :, 2 if resolved_up == "z" else 1])) < 0.025
    pts_y = _zup_to_yup(pts_seq) if resolved_up == "z" else pts_seq.astype(np.float64)

    ren = _filament_setup_studio(width, height, [0.24, -0.84, -0.48], [-0.55, -0.35, -0.35], sun_i=84000.0, ibl_i=56000.0)
    s = ren.scene
    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    mat_bar = _filament_mat_pbr((0.94, 0.955, 0.975), roughness=0.28, metallic=0.08, clearcoat=0.25, reflectance=0.50)
    mat_fin = _filament_mat_pbr((0.50, 0.54, 0.60), roughness=0.34, metallic=0.35, clearcoat=0.14, reflectance=0.52)
    mat_def = (
        _filament_mat_pbr((0.18, 0.68, 0.60), roughness=0.82, metallic=0.0, reflectance=0.28)
        if is_cloth
        else _filament_mat_pbr((0.97, 0.63, 0.22), roughness=0.40, metallic=0.0, clearcoat=0.28, reflectance=0.45)
    )

    beveled = [_filament_beveled_box(ext, bevel=0.0028) for ext in body_extents] if body_extents is not None else []
    floor_mesh = _filament_floor_yup((0.0, 0.0), -0.002, radius=3.5)
    cam_target, cam_eye = ([0.0, 0.135, 0.0], [0.54, 0.39, 0.74]) if is_cloth else ([0.0, 0.175, 0.0], [0.54, 0.40, 0.76])

    frames = []
    for t in range(0, len(pts_y), max(1, stride)):
        s.clear_geometry()
        if is_cloth:
            def_m = _filament_smooth_mesh(pts_y[t], faces, double_sided=True, offset=0.00035)
        else:
            def_m = _filament_split_crease_mesh(pts_y[t], faces, crease_deg=42.0)
        s.add_geometry("deform", def_m, mat_def)
        if body_q is not None and beveled:
            for bi, (bv, bf) in enumerate(beveled):
                rot = _quat_xyzw_to_mat(body_q[t, bi, 3:7])
                bv_w = bv @ rot.T + body_q[t, bi, :3][None, :]
                if resolved_up == "z":
                    bv_w = _zup_to_yup(bv_w)
                s.add_geometry(f"body_{bi}", _filament_split_crease_mesh(bv_w, bf, crease_deg=35.0), mat_bar if bi == 0 else mat_fin)
        ren.setup_camera(30.0, cam_target, cam_eye, [0.0, 1.0, 0.0])
        rgb = _filament_composite_shadow_catcher(ren, floor_mesh, mat_floor, shadow_strength=0.90, shadow_blur=4.0)
        frames.append(_draw_house_mark(rgb))

    del ren
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0, quality=quality)
    return out_webp


def _render_standalone_filament(
    npz_path: Path,
    out_webp: Path,
    *,
    plan_yaml: Path | None = None,
    stride: int = 4,
    fps: int = 18,
    width: int = 640,
    height: int = 480,
    quality: int = 86,
) -> Path:
    """Studio Filament PBR renderer for standalone ``zhojyu/nedo`` ``rollout.npz`` files (e.g., ``franka``, ``two-layers``)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if plan_yaml is not None and not plan_yaml.is_file():
        raise FileNotFoundError(f"plan_yaml not found: {plan_yaml}")

    with np.load(npz_path) as d:
        cloth = np.asarray(d["positions"], dtype=np.float32)
        faces = np.asarray(d["faces"], dtype=np.int64)
        body = np.asarray(d["body_positions"], dtype=np.float32) if "body_positions" in d.files else np.empty((len(cloth), 0, 3), np.float32)
        body_faces = np.asarray(d["body_faces"], dtype=np.int64) if "body_faces" in d.files else np.empty((0, 3), np.int64)
        if "face_component_id" in d.files:
            face_comps = np.asarray(d["face_component_id"], dtype=np.int32)
        elif "component_id" in d.files:
            face_comps = np.asarray(d["component_id"], dtype=np.int32)[faces[:, 0]]
        else:
            face_comps = np.zeros(len(faces), dtype=np.int32)
    if len(cloth) == 0:
        raise ValueError(f"{npz_path} contains zero rollout frames")

    # Classify rigid body connected components (detect static slab/table vs moving robot arm vs single human body).
    n_b = body.shape[1]
    body_nc = 0
    f_bcomp = np.empty(0, dtype=np.int32)
    is_franka_table = False
    ground_comps: set[int] = set()
    table_comps: set[int] = set()
    gripper_comps: set[int] = set()
    if n_b and len(body_faces):
        rows = np.concatenate([body_faces[:, 0], body_faces[:, 1], body_faces[:, 2], body_faces[:, 1], body_faces[:, 2], body_faces[:, 0]])
        cols = np.concatenate([body_faces[:, 1], body_faces[:, 2], body_faces[:, 0], body_faces[:, 0], body_faces[:, 1], body_faces[:, 2]])
        body_nc, labels = connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_b, n_b)), directed=False)
        f_bcomp = labels[body_faces[:, 0]]
        disp = np.linalg.norm(body - body[0:1], axis=-1).max(axis=0)
        for cid in range(body_nc):
            idx = np.where(labels == cid)[0]
            pts0 = body[0, idx]
            ext = pts0.max(0) - pts0.min(0)
            if disp[idx].max() < 1e-4 and len(idx) == 8:
                if float(pts0[:, 1].max()) <= 0.005 and float(ext[0]) > 1.5:
                    ground_comps.add(cid)
                elif float(ext[0]) > 0.4 and float(ext[1]) > 0.05:
                    table_comps.add(cid)
            elif disp[idx].max() > 1e-4 and len(idx) <= 16:
                gripper_comps.add(cid)
        is_franka_table = bool(table_comps)

    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    frames = []

    if is_franka_table:
        ren = _filament_setup_studio(width, height, [-0.35, -0.78, 0.52], [0.55, -0.35, 0.35], sun_i=82000.0, ibl_i=54000.0)
        s = ren.scene
        mat_table = _filament_slate_material()
        mat_arm = _filament_mat_pbr((0.93, 0.945, 0.965), roughness=0.34, metallic=0.05, clearcoat=0.20, reflectance=0.48)
        mat_grip = _filament_mat_pbr((0.30, 0.34, 0.40), roughness=0.36, metallic=0.40, clearcoat=0.12, reflectance=0.52)
        mat_cloth = _filament_mat_pbr((0.20, 0.49, 0.84), roughness=0.82, metallic=0.0, reflectance=0.28)

        # Build static chamfered table mesh matching the recorded table component's exact bounding box.
        t_idx = np.where(np.isin(labels, list(table_comps)))[0]
        t_lo, t_hi = body[0, t_idx].min(0), body[0, t_idx].max(0)
        tv, tf = _filament_beveled_box(0.5 * (t_hi - t_lo), bevel=0.004)
        table_m = _filament_split_crease_mesh(tv + 0.5 * (t_lo + t_hi)[None, :], tf, crease_deg=35.0)
        _filament_assign_box_uvs(table_m, scale=float(max(t_hi[0] - t_lo[0], 0.4)))

        arm_mask = ~np.isin(f_bcomp, list(ground_comps | table_comps | gripper_comps))
        grip_mask = np.isin(f_bcomp, list(gripper_comps))
        arm_faces = body_faces[arm_mask]
        grip_faces = body_faces[grip_mask]
        floor_mesh = _filament_floor_yup((-0.10, 0.50), -0.001, radius=6.0)

        for t in range(0, len(cloth), max(1, stride)):
            s.clear_geometry()
            s.add_geometry("table", table_m, mat_table)
            if len(arm_faces):
                s.add_geometry("arm", _filament_split_crease_mesh(body[t], arm_faces, crease_deg=42.0), mat_arm)
            if len(grip_faces):
                s.add_geometry("grip", _filament_split_crease_mesh(body[t], grip_faces, crease_deg=35.0), mat_grip)
            s.add_geometry("cloth", _filament_smooth_mesh(cloth[t], faces, double_sided=True, offset=0.0004), mat_cloth)
            ren.setup_camera(30.0, [-0.11, 0.285, 0.48], [0.22, 1.28, -1.50], [0.0, 1.0, 0.0])
            rgb = _filament_composite_shadow_catcher(ren, floor_mesh, mat_floor, shadow_strength=0.88, shadow_blur=4.2)
            frames.append(_draw_house_mark(rgb))
        del ren
    else:
        ren = _filament_setup_studio(width, height, [0.35, -0.72, -0.60], [-0.55, -0.30, -0.40], sun_i=78000.0, ibl_i=50000.0)
        s = ren.scene
        mat_body = _filament_mat_pbr((0.80, 0.75, 0.70), roughness=0.62, metallic=0.0, clearcoat=0.04, reflectance=0.30)
        studio_garment_rgbs = [
            (0.92, 0.44, 0.66),
            (0.22, 0.63, 0.91),
            (0.94, 0.62, 0.28),
            (0.24, 0.70, 0.60),
            (0.60, 0.46, 0.84),
        ]
        comp_ids = [int(c) for c in np.unique(face_comps)]
        comp_layers = [
            (
                faces[face_comps == cid],
                _filament_mat_pbr(studio_garment_rgbs[cid % len(studio_garment_rgbs)], roughness=0.82, metallic=0.0, reflectance=0.28),
            )
            for cid in comp_ids
        ]
        framing = body if body.shape[1] else cloth
        for t in range(0, len(cloth), max(1, stride)):
            s.clear_geometry()
            center = 0.5 * (framing[t].min(axis=0) + framing[t].max(axis=0))
            foot_y = float(framing[t, :, 1].min()) - 0.004
            if len(body_faces):
                s.add_geometry("body", _filament_smooth_mesh(body[t], body_faces, double_sided=False), mat_body)
            for idx_c, (cf, cmat) in enumerate(comp_layers):
                s.add_geometry(f"cloth_{idx_c}", _filament_smooth_mesh(cloth[t], cf, double_sided=True, offset=0.0005), cmat)
            eye = center + np.array([-0.24, 0.25, 4.05])
            ren.setup_camera(30.0, center.tolist(), eye.tolist(), [0.0, 1.0, 0.0])
            floor_mesh = _filament_floor_yup((float(center[0]), float(center[2])), foot_y, radius=6.0)
            rgb = _filament_composite_shadow_catcher(ren, floor_mesh, mat_floor, shadow_strength=0.90, shadow_blur=4.4, lift_gamma=0.94)
            frames.append(_draw_house_mark(rgb))
        del ren

    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=int(1000 / max(1, fps)), loop=0, quality=quality)
    return out_webp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render an exported NeDO .npz rollout into a .webp animation")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--standalone", action="store_true", help="Render an upstream standalone zhojyu/nedo rollout.npz")
    ap.add_argument("--backend", choices=["cpu", "filament"], default="cpu", help="cpu (Matplotlib/NumPy) or filament (Open3D PBR studio)")
    ap.add_argument("--plan-yaml", type=Path, default=None, help="Optional plan.yaml for standalone camera settings")
    ap.add_argument("--parallel-scale", type=float, default=None, help="Optional override for standalone orthographic scale")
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
    if args.standalone:
        if args.backend == "filament":
            out = _render_standalone_filament(args.npz, args.out, plan_yaml=args.plan_yaml, stride=args.stride, fps=args.fps)
        else:
            out = render_standalone_webp(
                args.npz,
                args.out,
                plan_yaml=args.plan_yaml,
                stride=args.stride,
                fps=args.fps,
                parallel_scale=args.parallel_scale,
            )
    elif args.backend == "filament":
        out = _render_newton_filament(args.npz, args.out, stride=args.stride, fps=args.fps, up_axis=args.up_axis)
    else:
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
