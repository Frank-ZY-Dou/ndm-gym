"""Offline pen tracking and projected turns following TacMimic (arXiv:2612.30622, Eqs. 8 and 11)."""

import numpy as np

MILESTONES = (1, 16, 2000)


def _poses(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Expected at least two finite rows of [center_m, directed_axis]")
    axes = rows[:, 3:]
    norms = np.linalg.norm(axes, axis=1)
    if not np.allclose(norms, 1, atol=1e-5, rtol=0):
        raise ValueError("Expected unit axes")
    return rows[:, :3], axes / norms[:, None]


def _progress(axes, basis):
    xy = axes @ basis.T
    if np.any(np.linalg.norm(xy, axis=1) < 1e-10):
        raise ValueError("Pen axis has undefined azimuth in the reference plane")
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    delta = np.diff(theta)
    # Accumulate integer branch crossings to avoid summing millions of rounded increments.
    wraps = np.cumsum((delta < -np.pi).astype(int) - (delta > np.pi))
    return wraps + (theta[1:] - theta[0]) / (2 * np.pi)


def score(reference, trajectory, *, cyclic=True):
    """Score an uninterrupted recording. Row 0 precedes the first action, row t+1 follows command t."""
    target, axes = _poses(reference)
    center, actual = _poses(trajectory)
    if cyclic:
        if not np.allclose(reference[0], reference[-1], atol=1e-7, rtol=0):
            raise ValueError("Cyclic references need a duplicate endpoint")
        target, axes = target[:-1], axes[:-1]
    elif len(actual) - 1 > len(axes):
        raise ValueError("Trace exceeds finite reference length")

    _, singular, vectors = np.linalg.svd(axes, full_matrices=False)
    if len(singular) < 2 or singular[1] < 1e-10:
        raise ValueError("Reference does not define a plane")
    basis = vectors[:2]
    path = np.vstack([axes, axes[0]]) if cyclic else axes
    direction = _progress(path, basis)[-1]
    if abs(direction) < 1e-8:
        raise ValueError("Reference has no net direction")

    phase = np.arange(len(actual) - 1) % len(axes)
    distance = np.linalg.norm(center[1:] - target[phase], axis=1)
    cosine = np.einsum("ij,ij->i", actual[1:], axes[phase])
    angle = np.degrees(np.arccos(cosine.clip(-1, 1)))
    # Test before credit. A failed step can itself have an undefined azimuth.
    failures = np.flatnonzero((distance > 0.05) | (cosine < 0.5 - 1e-14))
    valid = int(failures[0]) if failures.size else len(phase)
    progress = np.sign(direction) * _progress(actual[: valid + 1], basis)
    first = {}
    for turns in MILESTONES:
        hits = np.flatnonzero(progress >= turns - 1e-12)
        if hits.size:
            first[turns] = int(hits[0]) + 1

    if MILESTONES[-1] in first:
        valid = first[MILESTONES[-1]]
        status = "cap"
    elif failures.size:
        status = "center" if distance[valid] > 0.05 else "axis"
    elif not cyclic and valid == len(axes):
        status = "clip_end"
    else:
        status = "truncated"
    return {
        "status": status,
        "steps": valid + int(status in ("center", "axis")),
        "net_turns": float(progress[valid - 1]) if valid else 0.0,
        "first_steps": first,
        "mean_center_mm": float(distance[:valid].mean() * 1000) if valid else None,
        "mean_axis_deg": float(angle[:valid].mean()) if valid else None,
    }


def summarize(results):
    """Table 2 weights each start equally and only publishes errors if all reached the cap."""
    if not results:
        raise ValueError("No starts")
    summary = {"starts": len(results), "counts": {n: sum(n in row["first_steps"] for row in results) for n in MILESTONES}}
    complete = all(row["status"] == "cap" for row in results)
    for key in ("mean_center_mm", "mean_axis_deg"):
        summary[key] = float(np.mean([row[key] for row in results])) if complete else None
    return summary


def _rotate(quat, vector):
    q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    cross = 2 * np.cross(q[:, 1:], vector)
    return vector + q[:, :1] * cross + np.cross(q[:, 1:], cross)


def wrist_poses(wrist, pen):
    """Convert world poses (xyz, wxyz) to a wrist-local center and directed shaft."""
    inverse = wrist[:, 3:] * [1, -1, -1, -1]
    center = _rotate(inverse, pen[:, :3] - wrist[:, :3])
    shaft = _rotate(inverse, _rotate(pen[:, 3:], [1.0, 0.0, 0.0]))
    return np.column_stack((center, shaft))


def poses(raw):
    raw = raw.astype(float)
    return np.column_stack((raw[:, :3], _rotate(raw[:, 3:], [1.0, 0.0, 0.0])))


def evaluate_clip(ref, trace, hold):
    if not 0 <= hold < len(trace) - 1 or not np.isfinite(trace).all():
        raise ValueError("Invalid recording or hold length")
    for i, pose in enumerate(trace[1 : hold + 1], 1):
        if np.linalg.norm(pose[:3] - ref[0, :3]) > 0.05 or pose[3:] @ ref[0, 3:] < 0.5:
            reason = "center" if np.linalg.norm(pose[:3] - ref[0, :3]) > 0.05 else "axis"
            return dict(status="hold_" + reason, steps=i, net_turns=0.0, first_steps={})
    return score(ref, trace[hold:], cyclic=False)


def completed_two(ref, trace, status):
    if status != "clip_end":
        return False
    basis = np.linalg.svd(ref[:, 3:], full_matrices=False)[2][:2]
    direction = np.sign(_progress(ref[:, 3:], basis)[-1])
    return bool((direction * _progress(trace[:, 3:], basis)).max() >= 2 - 1e-12)


def completion_summary(trials):
    """Count full clips and two-turn completions separately."""
    successes = sum(row["completed_two"] for row in trials)
    return dict(
        starts=len(trials),
        clip_ends=sum(row["status"] == "clip_end" for row in trials),
        completed_two=successes,
        success_rate=successes / len(trials),
    )
