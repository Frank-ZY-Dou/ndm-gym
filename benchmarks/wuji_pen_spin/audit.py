"""Re-score paired recordings and check the reference, initial pose and control timing."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ndm_gym.tasks.wuji_pen_spin import GROUP
from ndm_gym.tasks.wuji_pen_spin_score import completed_two, completion_summary, evaluate_clip, poses, wrist_poses


def check_pair(control, recording):
    for key in ("initial", "ids", "steps", "hold"):
        np.testing.assert_array_equal(control[key], recording[key])
    # A shorter world's padding can be a new episode or the last frame.
    for i, n in enumerate(control["steps"]):
        np.testing.assert_array_equal(control["reference"][:n, i], recording["reference"][:n, i])


def audit(assets, runs):
    catalog = assets / "wuji-mjlab-v2026.9.27-assets/pen_spin/data/rawdata/clips" / GROUP
    sources = {}
    for clip in range(1, 10):
        with np.load(catalog / f"clip_{clip:03d}.npz") as item:
            sources[clip] = (wrist_poses(item["wrist_pose_w"].astype(float), item["object_pose_w"].astype(float)), item["reference_qpos"][0])
    control = None
    for run in runs:
        report = json.loads((run / "report.json").read_text())
        with np.load(run / "traces.npz") as recording:
            a = dict(recording)
        if control is None:
            control = {k: a[k] for k in ("initial", "reference", "ids", "steps", "hold")}
        check_pair(control, a)
        if len(report["trials"]) != len(a["ids"]) or set(a["ids"]) != set(range(9)):
            raise ValueError("Incomplete trial list or motion coverage")
        for i, row in enumerate(report["trials"]):
            clip = int(a["ids"][i]) + 1
            source, q0 = sources[clip]
            n, h = int(a["steps"][i]), int(a["hold"][i])
            if (row["world"], row["clip"], row["frames"], report["hold_steps"]) != (i, clip, n - h, h):
                raise ValueError("Trial, clip or phase mismatch")
            ref = poses(a["reference"][h:n, i])
            trace = poses(a["actual"][: n + 1, i])
            np.testing.assert_allclose(ref, source, atol=2e-6)
            np.testing.assert_allclose(a["initial"][i, :20], q0, atol=1e-6)
            np.testing.assert_allclose(trace[0], ref[0], atol=1e-5)
            check = evaluate_clip(ref, trace, h)
            success = completed_two(ref, trace[h:], check["status"])
            if "summary" in report or "completed_two" in row:
                check["completed_two"] = success
            for key, value in check.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(row[key], value, rtol=1e-8, atol=1e-10)
                elif row[key] != json.loads(json.dumps(value)):
                    raise ValueError(f"Inconsistent {key} for {run.name} world {i}")
            yield dict(
                policy=report["policy"],
                scene=report["scene"],
                seed=report["seed"],
                world=i,
                clip=clip,
                status=row["status"],
                steps=row["steps"],
                completed_two=success,
                net_turns=row["net_turns"],
                mean_center_mm=row.get("mean_center_mm"),
                mean_axis_deg=row.get("mean_axis_deg"),
            )
        if "summary" in report and report["summary"] != completion_summary(report["trials"]):
            raise ValueError(f"Inconsistent success summary for {run.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    rows = list(audit(args.assets, args.runs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
