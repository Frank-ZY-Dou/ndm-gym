"""The lift check of recorded human-object episodes: a tipped object is not a lifted one."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import hoi_lift_check as lift  # noqa: E402

BOX = """<mujoco><worldbody><body name="box"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body></worldbody></mujoco>"""
T = 50


def path(height, angle):
    """A box that goes up by ``height``, or tips about its edge by ``angle`` on the ground."""
    s = np.linspace(0, 1, T)
    th = s * angle
    quat = np.stack([np.cos(th / 2), np.zeros(T), np.sin(th / 2), np.zeros(T)], 1)
    z = 0.1 * (np.abs(np.cos(th)) + np.abs(np.sin(th))) + s * height
    return np.stack([np.zeros(T), np.zeros(T), z], 1), quat


def run(tmp_path, monkeypatch, *options):
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "r.npz"), "--object", str(tmp_path / "object.xml"), "--clips", str(tmp_path),
                                      "--out", str(tmp_path / "o.json"), *options])  # fmt: skip
    lift.main()
    (out,) = json.loads((tmp_path / "o.json").read_text()).values()
    return out


def test_rise_is_the_lowest_points(tmp_path):
    (tmp_path / "object.xml").write_text(BOX)
    points = lift.object_points(str(tmp_path / "object.xml"))
    assert points.shape == (8, 3)
    assert lift.rise(*path(0.2, 0.0), points) == pytest.approx(0.2)
    assert lift.rise(*path(0.0, 0.7), points) == pytest.approx(0.0, abs=1e-9)  # its centre rises by 4 cm
    assert lift.rise(*path(0.2, 0.7), points) == pytest.approx(0.2)


def test_counts_whole_lifted_episodes(tmp_path, monkeypatch):
    (tmp_path / "object.xml").write_text(BOX)
    episodes = [path(0.2, 0.5), path(0.0, 0.7), path(0.2, 0.0), path(0.09, 0.0)]  # lifted, tipped, lifted but ended early, too low
    pos, quat = (np.stack([e[i] for e in episodes], 1) for i in (0, 1))
    np.savez(tmp_path / "r.npz", task="t", object_pos=pos, object_quat_wxyz=quat, length=np.array([T, T, T - 1, T]))
    ref = path(0.2, 0.5)
    np.savez(tmp_path / "t.npz", object_pos=ref[0], object_quat_wxyz=ref[1])
    out = run(tmp_path, monkeypatch)
    assert (out["episodes"], out["whole"], out["lifted"]) == (4, 3, 1)
    assert out["reference_mm"] == pytest.approx(200)


def test_a_record_of_early_ends(tmp_path, monkeypatch):
    """Every episode ends before the clip does, so that the record is shorter than the clip: none is whole."""
    (tmp_path / "object.xml").write_text(BOX)
    pos, quat = (x[: T - 10, None] for x in path(0.2, 0.0))
    np.savez(tmp_path / "r.npz", task="t", object_pos=pos, object_quat_wxyz=quat, length=np.array([T - 10]))
    ref = path(0.15, 0.0)
    np.savez(tmp_path / "t.npz", object_pos=ref[0], object_quat_wxyz=ref[1])
    out = run(tmp_path, monkeypatch)
    assert (out["episodes"], out["whole"], out["lifted"], out["median_mm"]) == (1, 0, 0, None)
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, "--share", "0")
    still = path(0.0, 0.0)
    np.savez(tmp_path / "t.npz", object_pos=still[0], object_quat_wxyz=still[1])
    with pytest.raises(ValueError, match="does not lift"):
        run(tmp_path, monkeypatch)


def test_refuses_two_objects(tmp_path):
    (tmp_path / "two.xml").write_text(BOX.replace("</worldbody>", "<body><freejoint/><geom type='box' size='1 1 1'/></body></worldbody>"))
    with pytest.raises(ValueError, match="2 free bodies"):
        lift.object_points(str(tmp_path / "two.xml"))
