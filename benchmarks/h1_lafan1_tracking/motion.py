"""The motion check of an H1 tracking run: its saved rollouts beside the reference's same frames, the same for both
algorithms (evaluate_humanoid --save_rollout: one rollout per clip from the unperturbed start, rollout.npz).

    python benchmarks/h1_lafan1_tracking/motion.py <rollout.npz> [--args <run>/args.json] [--out <json>]

Per clip, over the rollout's steps before a termination, for the policy and for the reference's frames of the same steps
(a rollout shorter than ``MIN_STEPS`` is left out and counted), of the robot's joints:

- ``jerk``: the RMS over the steps of each joint's third difference over dt^3, its mean over the joints (rad/s^3), and
  ``acc`` the same of the second difference (rad/s^2);
- the joints' velocity power (the first difference over dt, its mean removed) above ``F_HIGH`` Hz and in total, summed over
  the joints: the run's ``high_share`` is the sum over its clips above over the sum in total (power over power);
- ``limit``: the share of (step, joint) pairs within 1 % of the joint's range from a limit, and ``new_limit`` the share at
  which the reference's same frame is not at that limit (low and high apart); ``limit_joints``: per joint the share of
  the steps at its lower and at its upper limit, the policy's and the reference's;
- ``slip``: over the (step, foot) pairs at which the foot touches the floor at that step and at the next (its collision
  geometry's lowest point at or below the floor: MuJoCo's contact, the model's margin 0), the horizontal displacement
  between the two steps of the foot's point that is the lowest at the first; the mean over those pairs (mm per step), and
  ``contact`` their share. A foot that rolls on the floor does not slip by this; the reference's feet, which no floor
  holds, do.

The run's jerk, acc, limits and slip are their means over the clips, a clip's weight its steps. The check (``CHECK``), the
same for both algorithms and as the animal task's (benchmarks/mimic_mjx_animal_tracking/motion.py): the jerk at most 1.5
times the reference's, the share above F_HIGH at most 2 times, the steps at a limit at most the reference's. The slip is
reported beside the reference's, without a bound. A share with no velocity power in total, or a check's ratio to a
reference value of 0, is refused (an error), not given a value.

The robot and its feet are the run's: its saved options' ``--robot`` and ``--foot`` (train_humanoid's args.json, by
default the run's, in the folder above the rollout's), as evaluate_humanoid builds them for the run's checkpoint.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

F_HIGH = 5  # Hz: the lowest whole frequency above which the 34 reference clips' joint velocity holds at most 5 % of its power
LIMIT = 0.01  # within this share of a joint's range from a limit
MIN_STEPS = 100  # 2 s: a shorter rollout has too few steps for the spectrum
CHECK = {"jerk": 1.5, "high_share": 2.0}  # at most these times the reference's; the steps at a limit at most the reference's


def diff_rms(q: np.ndarray, n: int, dt: float) -> float:
    """The RMS over the steps of the n-th difference over dt^n of each column of q (T, J), its mean over the columns."""
    d = np.diff(q, n, axis=0) / dt**n
    return float(np.sqrt((d**2).mean(0)).mean())


def high_power(q: np.ndarray, dt: float, fc: float) -> tuple[float, float]:
    """The velocity power of the columns of q (T, J) above fc and in total (summed over the columns and the frequencies above
    0), of the one-sided spectrum: a bin counts twice, for itself and its mirror, but an even length's last bin once."""
    v = np.diff(q, axis=0) / dt
    v = v - v.mean(0)
    p = np.abs(np.fft.rfft(v, axis=0)) ** 2
    p[1 : (len(v) + 1) // 2] *= 2
    f = np.fft.rfftfreq(len(v), dt)
    return float(p[f > fc].sum()), float(p[f > 0].sum())


def limit_shares(q: np.ndarray, rq: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """The shares of (step, joint) pairs at a limit of the policy's q and the reference's rq (T, J) and the policy's new ones;
    and per joint the shares of the steps at its lower and upper limit, the policy's then the reference's (J, 4)."""
    rng = hi - lo
    pl, ph, rl, rh = q - lo < LIMIT * rng, hi - q < LIMIT * rng, rq - lo < LIMIT * rng, hi - rq < LIMIT * rng
    return float((pl | ph).mean()), float((rl | rh).mean()), float(((pl & ~rl) | (ph & ~rh)).mean()), np.stack([pl, ph, rl, rh], -1).mean(0)


def foot_slip(kin, qpos: np.ndarray) -> tuple[float, float]:
    """The mean slip (m per step) of the feet over the (step, foot) pairs in contact at the step and at the next (0 with
    none), and those pairs' share, of the poses ``qpos`` (T, nq): a pair's slip is the horizontal displacement to the next
    step of the foot's collision point that is the lowest at the step, moved with the foot's body."""
    import torch

    fk = kin.forward(torch.as_tensor(qpos, dtype=torch.float32))
    slips, pairs = [], 0
    for k in range(len(kin.spec.feet)):
        P, R = fk[0][:, kin.feet[k]].double().numpy(), fk[1][:, kin.feet[k]].double().numpy()  # (T, 3), (T, 3, 3)
        mine = (kin.foot_of == k).numpy()
        pts, rad = kin.foot_pts.numpy()[mine].astype(np.float64), kin.foot_rad.numpy()[mine].astype(np.float64)
        z = P[:, 2:] + R[:, 2] @ pts.T - rad  # the points' heights (T, n)
        i, t = z.argmin(1), np.arange(len(qpos))
        low = P + np.einsum("tij,tj->ti", R, pts[i])  # the lowest point of the surface (T, 3)
        low[:, 2] -= rad[i]
        body = np.einsum("tji,tj->ti", R, low - P)  # in the foot's frame
        moved = P[1:] + np.einsum("tij,tj->ti", R[1:], body[:-1])  # the same point of the foot one step later
        both = (z[t, i][:-1] <= 0) & (z[t, i][1:] <= 0)
        slips.append(np.linalg.norm(moved[:, :2] - low[:-1, :2], axis=-1)[both])
        pairs += len(both)
    slips = np.concatenate(slips)
    return (float(slips.mean()) if len(slips) else 0.0), len(slips) / max(pairs, 1)


def measure(record: dict, kin, lo: np.ndarray, hi: np.ndarray, limited: np.ndarray, dt: float, fc: float = F_HIGH, names=None) -> dict:
    """The run's motion numbers from its record (per clip ``<clip>/qpos`` (T, nq), ``<clip>/reference_qpos`` and
    ``<clip>/terminated_at``, -1 for none): the policy's and the reference's, their ratios and the check."""
    clips = sorted(k[: -len("/qpos")] for k in record if k.endswith("/qpos") and not k.endswith("reference_targets_qpos") and not k.endswith("reference_qpos"))
    rows, short, joints = [], [], []
    for c in clips:
        t = int(record[f"{c}/terminated_at"])
        n = len(record[f"{c}/qpos"]) if t < 0 else t
        if n < MIN_STEPS:
            short.append(c)
            continue
        row = {"clip": c, "steps": n}
        for who, x in (("policy", record[f"{c}/qpos"][:n]), ("reference", record[f"{c}/reference_qpos"][:n])):
            x = x.astype(np.float64)
            high, total = high_power(x[:, 7:], dt, fc)
            slip, contact = foot_slip(kin, x)
            row[who] = {"acc": diff_rms(x[:, 7:], 2, dt), "jerk": diff_rms(x[:, 7:], 3, dt), "high": high, "total": total, "slip": slip, "contact": contact}
        q, rq = (record[f"{c}/{k}"][:n, 7:].astype(np.float64)[:, limited] for k in ("qpos", "reference_qpos"))
        row["policy"]["limit"], row["reference"]["limit"], row["policy"]["new_limit"], per_joint = limit_shares(q, rq, lo, hi)
        rows.append(row), joints.append(per_joint)
    if not rows:
        raise ValueError(f"no rollout of the record lasts {MIN_STEPS} steps: nothing to measure")
    w = np.array([r["steps"] for r in rows], dtype=np.float64)
    out = {"clips": len(rows), "short": short, "steps": int(w.sum()), "f_high": fc}
    for who in ("policy", "reference"):
        out[who] = {k: float(np.average([r[who][k] for r in rows], weights=w)) for k in ("acc", "jerk", "limit", "contact")}
        total = sum(r[who]["total"] for r in rows)
        if not total > 0:
            raise ValueError(f"the {who}'s joints have no velocity power in these rollouts: no share above {fc} Hz")
        out[who]["high_share"] = sum(r[who]["high"] for r in rows) / total
        cw = w * np.array([r[who]["contact"] for r in rows])  # a clip's slip weighs by its pairs in contact
        out[who]["slip"] = float(np.average([r[who]["slip"] for r in rows], weights=cw)) if cw.sum() > 0 else 0.0
    out["policy"]["new_limit"] = float(np.average([r["policy"]["new_limit"] for r in rows], weights=w))
    per_joint = np.average(joints, axis=0, weights=w)  # (J, 4)
    keys = ("policy_low", "policy_high", "reference_low", "reference_high")
    out["limit_joints"] = {str(n): dict(zip(keys, map(float, x))) for n, x in zip(names if names is not None else range(len(per_joint)), per_joint)}
    p, r = out["policy"], out["reference"]
    for k in CHECK:  # the check's ratios; acc's and slip's are given where the reference's value is above 0
        if not r[k] > 0:
            raise ValueError(f"the reference's {k} is 0 in these rollouts: no ratio to it for the check")
    out["ratio"] = {k: p[k] / r[k] for k in ("acc", "jerk", "high_share", "slip") if r[k] > 0}
    out["passes"] = bool(out["ratio"]["jerk"] <= CHECK["jerk"] and out["ratio"]["high_share"] <= CHECK["high_share"] and p["limit"] <= r["limit"])
    out["per_clip"] = rows
    return out


def joint_limits(model, spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of ``spec``'s joints in their qpos order: which are limited, and the limited ones' lower and upper limits."""
    import mujoco

    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in spec.joints]
    limited = np.array([bool(model.jnt_limited[j]) for j in ids])
    rng = np.array([model.jnt_range[j] for j in ids])[limited]
    return limited, rng[:, 0], rng[:, 1]


def run_scene(args_json: str):
    """The robot's spec and scene of the run whose saved options are ``args_json`` (train_humanoid's args.json): its
    ``--robot`` and ``--foot``, the foot collision geoms that the feet's slip and contact are measured with (a run from
    before ``--foot``: the mesh, as evaluate_humanoid reads such a checkpoint)."""
    from ndm_gym.robots.humanoid import ROBOTS, load_scene

    with open(args_json) as f:
        saved = json.load(f)
    spec = ROBOTS[saved["robot"]]
    return spec, load_scene(spec, foot=saved.get("foot", "mesh"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rollout", help="evaluate_humanoid --save_rollout's rollout.npz")
    ap.add_argument("--args", default=None,
                    help="the run's saved options, for its robot and feet (default: args.json in the folder above the rollout's)")
    ap.add_argument("--out", default=None, help="the numbers as JSON (default: motion.json beside the record)")
    a = ap.parse_args()
    saved = a.args or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.rollout))), "args.json")
    if not os.path.isfile(saved):
        raise SystemExit(f"motion.py: {saved}: no saved options of the run (train_humanoid's args.json); give --args")
    sys.path.insert(0, ROOT)
    from ndm_gym.robots.humanoid import HumanoidKinematics

    spec, model = run_scene(saved)
    record = dict(np.load(a.rollout))
    limited, lo, hi = joint_limits(model, spec)
    out = {"rollout": os.path.abspath(a.rollout), **measure(record, HumanoidKinematics(model, spec, "cpu"), lo, hi, limited, float(record["control_dt"]),
                                                      names=[n for n, m in zip(spec.joints, limited) if m])}  # fmt: skip
    with open(a.out or os.path.join(os.path.dirname(a.rollout), "motion.json"), "w") as f:
        json.dump(out, f, indent=1)
    p, r, x = out["policy"], out["reference"], out["ratio"]
    print(f"{out['clips']} clips ({len(out['short'])} shorter than {MIN_STEPS} steps left out): jerk {x['jerk']:.3f} x, share above {out['f_high']} Hz "
          f"{x['high_share']:.3f} x the reference's; steps at a limit {100 * p['limit']:.2f} % (the reference's {100 * r['limit']:.2f} %), new "
          f"{100 * p['new_limit']:.2f} %; foot slip {1000 * p['slip']:.2f} mm per step (the reference's {1000 * r['slip']:.2f}); "
          f"{'passes' if out['passes'] else 'fails'} the check")  # fmt: skip


if __name__ == "__main__":
    main()
