"""Keep the task page replay continuous and faithful to the recorded control steps."""

from pathlib import Path

import numpy as np
import pytest


def test_task_preview_plays_both_cameras_on_one_clock():
    image = pytest.importorskip("PIL.Image")
    path = Path(__file__).resolve().parents[1] / "docs/media/wuji_reorientation/reorientation.webp"
    with image.open(path) as clip:
        assert clip.width > 2 * clip.height  # two hand views plus the goal panel
        assert clip.info["loop"] == 0
        clip.load()
        start = np.asarray(clip)
        durations = []
        for i in range(clip.n_frames):
            clip.seek(i)
            clip.load()
            durations.append(clip.info["duration"])
        # 366 recorded steps at 50 Hz and a short pause on the fifth success.
        assert sum(durations) == 366 * 20 + 600
        assert durations[-1] in (620, 640)
        assert set(durations[:-1]) <= {20, 40}
        end = np.asarray(clip)
        for x in (0, 560):
            assert not np.array_equal(start[80:360, x:x + 560], end[80:360, x:x + 560])


def sequence():
    qpos = np.zeros((12, 27))
    qpos[:, 23] = 1
    goal = qpos[:, 23:].copy()
    goal[5:, :2] = [0, 1]
    qpos[7:, 23:] = goal[7:]
    event = np.zeros(12, dtype=int)
    event[[4, 11]] = 1
    return dict(qpos=qpos, goal_wxyz=goal, event=event, error_deg=np.r_[np.zeros(5), 180., 180., np.zeros(5)])


def test_preview_preserves_success_frames_and_duration():
    from tools.render_wuji_reorientation import preview_steps

    trace = sequence()
    steps = list(preview_steps(**trace))
    assert [i for i, _, _ in steps if trace["event"][i]] == [4, 11]
    assert sum(ms for _, ms, _ in steps) == 240
    assert all(done == int(trace["event"][:i + 1].sum()) for i, _, done in steps)
    assert steps[-1][2] == 2


@pytest.mark.parametrize("field,index,value", [
    ("event", 4, 2), ("event", 4, 3), ("event", 11, 0),
    ("error_deg", 0, 11), ("qpos", 2, np.nan), ("goal_wxyz", 5, 0),
])
def test_preview_rejects_reset_incomplete_or_inconsistent_trace(field, index, value):
    from tools.render_wuji_reorientation import preview_steps

    trace = sequence()
    trace[field][index] = value
    with pytest.raises(ValueError):
        list(preview_steps(**trace))


def test_preview_requires_an_unbroken_hold_and_fixed_goal():
    from tools.render_wuji_reorientation import preview_steps

    trace = sequence()
    trace["qpos"][7, 23:] = [1, 0, 0, 0]
    trace["error_deg"][7] = 180
    with pytest.raises(ValueError, match="five"):
        list(preview_steps(**trace))
    trace = sequence()
    trace["goal_wxyz"][5] = [1, 0, 0, 0]
    trace["error_deg"][5] = 0
    with pytest.raises(ValueError, match="switched"):
        list(preview_steps(**trace))
