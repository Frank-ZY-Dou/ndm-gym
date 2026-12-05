"""benchmarks/g1_lafan1_tracking/nablapo/npo_table.py on run directories written here in the format of NablaPO's own files at e5ff5c1:
config.json (its config/loader.py:319-330), run.jsonl (core/trainer.py:113-117), log.jsonl (one record per 10 updates,
core/trainer.py:724-762; memory snapshots, core/memlog.py), eval_<protocol>.json (eval/runner.py:55-63, 99-126;
tasks/tracking/evaluate.py:120-144), DONE, DIVERGED and HALTED (core/trainer.py:679, 767, 803). The layout was checked against files
its unmodified trainer and evaluator wrote (docs/algorithms/nablapo.md, section 3). No GPU, no data."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "g1_lafan1_tracking", "nablapo")
sys.path.insert(0, HERE)
import npo_table as table  # noqa: E402

COMMIT = "e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f"
CLIPS = ["dance1_subject1", "walk1_subject1", "fallAndGetUp1_subject1", "run1_subject2"]
GPU = "NVIDIA A100-SXM4-40GB"
PROTOCOL = "lafan1_nominal_origin"


def write_run(root, name, evals, s_update=0.25, start=3.0, end="DONE", updates=1500, gpu=GPU, eval_gpu=GPU, launch=COMMIT, starts=1, **values):
    """A run directory: evals = [(update, return, clips with a fall)]; the log's clock is start + s_update per update, a checkpoint's
    the clock before its update. launch: the commit in run.sh's record beside the directory (None: no record)."""
    run = root / name
    (run / "ckpt").mkdir(parents=True)
    vals = {"task.family": "tracking", "task.physics": "engine", "task.engine": "tree", "learner.num_envs": 2048, "learner.window.horizon": 64,
            "learner.window.remat": False, "learner.window.hoist_encoder": False, "learner.actor.precision": "bf16x",
            "learner.collector.replay_steps": 0, "run.seed": 0, "run.updates": 24000, "run.hours": 1.0, "eval.protocol": "lafan1_nominal_v1"}  # fmt: skip
    vals.update({k.replace("__", "."): v for k, v in values.items()})
    conf = {"nablapo": "0.1.1", "values": vals, "techniques": ["pods_targets", "cotangent_clip"], "layers": {k: "file" for k in vals},
            "files": ["lafan1_tracking.toml", "lafan1_tracking.toml"]}  # fmt: skip
    (run / "config.json").write_text(json.dumps(conf, indent=1))
    seg = {"gpu": gpu, "task": {"physics": {"backend": vals["task.physics"]}, "clips": 40, "frames": 441120}, "start": "2026-12-03T16:14:06",
           "resume": None, "budget": {"updates": 24000, "hours": 1.0}}  # fmt: skip
    (run / "run.jsonl").write_text("".join(json.dumps({**seg, "resume": "ckpt/full_1000.npz" if i else None}) + "\n" for i in range(starts)))
    with open(run / "log.jsonl", "w") as f:
        f.write(json.dumps({"mem": "compiled", "jax_in_use_gb": 20.1, "jax_peak_gb": 30.2}) + "\n")  # run.mem_log's snapshot: no update
        for it in range(0, updates, 10):
            rec = {"update": it, "wall_s": start + s_update * (it + 1), "update_s": s_update if it else start, "env_steps": 131072 * (it + 1),
                   "actor_loss": 0.01, "grad_norm": 0.0009, "critic_loss": 0.18, "rew_mean": 0.64, "term_rate": 0.016}  # fmt: skip
            if it % 100 == 0 or it in (10, 30):
                rec["gpu_mem_gb"] = {"bytes_in_use": 20.1, "peak_bytes_in_use": 30.5 + it / 1e4, "bytes_limit": 42.5}
            f.write(json.dumps(rec) + "\n")
    if evals is not None:
        ev = {"run": name, "results": {}, "protocol": {"name": PROTOCOL, "physics": "warp", "sha256": "0" * 64}, "clips": CLIPS}
        for it, ret, falls in evals:
            per_clip = [{"clip": c, "alive_frac": 0.5 if i < falls else 1.0, "terms": {"body_pos": 0.9}, "fall_s": 8.9 if i < falls else None,
                         "cause": 1 if i < falls else None, "return": ret} for i, c in enumerate(CLIPS)]  # fmt: skip
            ev["results"][str(it)] = {
                "full_norm_return": ret, "alive_frac": 1 - falls / 8, "failed_frac": falls / 4, "failed_clips": falls, "per_clip": per_clip,
                "update": it, "wall_s": start + s_update * it, "actor": "ema", "seconds": 20.0,
                "provenance": {"nablapo": "0.1.1", "protocol": PROTOCOL, "simulator": "warp", "gpu": eval_gpu, "date": "2026-12-03T17:20:00"},
            }  # fmt: skip
        (run / f"eval_{PROTOCOL}.json").write_text(json.dumps(ev))
    if end:
        (run / end).write_text(str(updates))
    if launch:
        (root / f"{name}.launch.txt").write_text(f"date_utc 2026-12-03T16:14:00Z\nrun {name}\npin {COMMIT}\ncommit {launch}\n")
    return str(run)


EVALS = [(250, 0.5, 3), (500, 0.7, 1), (750, 0.8, 0), (1000, 0.83, 1), (1250, 0.85, 0), (1500, 0.86, 0), (1750, 0.87, 0)]


def test_time_to_the_target(tmp_path):
    r = table.read_run(write_run(tmp_path, "a_s0", EVALS))
    ev = r["ev"]
    assert [e[0] for e in ev] == [250, 500, 750, 1000, 1250, 1500, 1750] and r["n_clips"] == 4 and [e[3] for e in ev] == [3, 1, 0, 1, 0, 0, 0]
    assert table.first_at(ev, 0.82) == (1000, pytest.approx(253.0))  # the checkpoint's clock: 3 s of start-up + 0.25 s x 1000
    assert table.crossing(ev, 0.82) == pytest.approx(190.5 + 62.5 * 0.02 / 0.03)  # linear between 0.80 at 750 and 0.83 at 1000
    assert table.held(ev, 0.82) == (1250, pytest.approx(315.5))  # 1000 has a fall
    assert r["s_update"] == pytest.approx(0.25) and r["w_from"] == pytest.approx(3.0 + 0.25 * 51)
    assert r["mem"] == {"peak_bytes_in_use": pytest.approx(30.5 + 0.14), "bytes_limit": 42.5}
    assert r["code"] == "0.1.1 (e5ff5c1)" and r["gpu"] == GPU and r["physics"] == "engine" and r["actor"] == "ema"
    assert r["state"] == "DONE 1500" and r["notes"] == []
    assert r["conf"] == ('lafan1_tracking.toml < lafan1_tracking.toml; physics "engine", engine "tree", num_envs 2048, window.horizon 64, '
                         'window.remat false, window.hoist_encoder false, actor.precision "bf16x", collector.replay_steps 0')  # fmt: skip
    cells = table.cells(r, 0.82)
    assert cells[0] == "1000 / 4.22 / 3.95" and cells[1] == f"{(190.5 + 125 / 3) / 60:.2f}" and cells[2] == "1250 / 5.26 / 5.00"
    assert cells[3] == "0.870 (1750)" and cells[4] == "0.870, 0 of 4, 0.12 h (1750)"
    short = table.read_run(write_run(tmp_path, "short_s0", EVALS, updates=40))  # no record of update 50: no minutes from it
    assert short["w_from"] is None and short["s_update"] is None and table.cells(short, 0.82)[0] == "1000 / 4.22 / –"


def test_table_and_arms(tmp_path, capsys):
    runs = [write_run(tmp_path, "a_s0", EVALS), write_run(tmp_path, "a_s1", EVALS, s_update=0.3),
            write_run(tmp_path, "b_hoist_s0", EVALS[:3], end=None, updates=800, learner__window__hoist_encoder=True),
            write_run(tmp_path, "c_s0", None)]  # fmt: skip
    assert table.main(runs) == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("| ")]
    rows = {line.split(" | ")[0].strip("| "): [c.strip() for c in line.strip("|").split(" | ")] for line in lines}
    assert out.startswith("NablaPO's own code and evaluation (its protocol lafan1_nominal_origin") and "minutes from update 50" in out
    assert rows["a_s0"][4:7] == ["0.250", "1000 / 4.22 / 3.95", "3.87"] and rows["a_s1"][5] == "1000 / 5.05 / 4.75"
    assert "window.hoist_encoder true" in rows["b_hoist_s0"][1] and rows["b_hoist_s0"][5] == "–"
    assert rows["b_hoist_s0"][-1] == "not finished, log to update 790" and rows["c_s0"][5:10] == ["not evaluated"] * 5
    arm = rows["a"]  # the second table's row of the two seeds
    assert arm[1:4] == ["2", "0.275 ± 0.035", "1000, 1000"] and arm[4] == "4.22, 5.05 (4.63 ± 0.59)" and arm[7] == "0, 0"
    assert rows["b_hoist"][3:7] == ["–", "not reached", "not reached", "not reached"]
    assert table.main(["--target", "0.85", "--protocol", PROTOCOL, runs[0]]) == 0 and "first ≥ 0.85" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="needs a value"):
        table.main(["--target"])


def test_notes(tmp_path):
    assert table.read_run(write_run(tmp_path, "cpu_s0", EVALS, gpu="cpu"))["notes"] == ["ran on the CPU: a test, not a result"]
    assert table.read_run(write_run(tmp_path, "res_s0", EVALS, starts=2))["notes"] == ["resumed (2 starts): not one timed run"]
    r = table.read_run(write_run(tmp_path, "pin_s0", EVALS, end="DIVERGED", launch="0123456789abcdef"))
    assert r["notes"] == ["its commit is not the pinned e5ff5c1"] and r["state"] == "DIVERGED 1500" and r["code"] == "0.1.1 (0123456)"
    r = table.read_run(write_run(tmp_path, "bare_s0", EVALS, launch=None))
    assert r["notes"] == ["not started by run.sh: its commit and checks are not recorded"] and r["code"] == "0.1.1 (no record)"
    assert table.read_run(write_run(tmp_path, "ev_s0", EVALS, eval_gpu="NVIDIA A40"))["gpu"] == f"{GPU} (evaluated on NVIDIA A40)"
    assert table.read_run(write_run(tmp_path, "other_s0", EVALS), "lafan1_nominal_v1")["ev"] == []  # that protocol was not run


def test_files_that_do_not_fit(tmp_path):
    run = write_run(tmp_path, "cut_s0", EVALS, end=None)
    with open(os.path.join(run, "log.jsonl"), "a") as f:
        f.write('{"update": 1500, "wall_s": 61')  # a run killed while writing
    r = table.read_run(run)
    assert r["notes"] == ["the log's last line is cut"] and r["state"] == "not finished, log to update 1490"
    with open(os.path.join(run, "log.jsonl"), "a") as f:
        f.write('\n{"update": 1000, "wall_s": 999.0, "update_s": 0.25}\n')
    with pytest.raises(SystemExit, match="not a JSON record"):
        table.read_run(run)
    with pytest.raises(SystemExit, match="no config.json"):
        table.read_run(str(tmp_path))
    twice = write_run(tmp_path, "twice_s0", EVALS)
    with open(os.path.join(twice, "log.jsonl"), "a") as f:  # a resumed run logs an update again: the later record counts
        f.write('{"update": 1000, "wall_s": 999.0, "update_s": 0.25}\n')
    assert table.read_log(twice)[0][1000]["wall_s"] == 999.0
    path = os.path.join(write_run(tmp_path, "bad_s0", EVALS), f"eval_{PROTOCOL}.json")
    ev = json.load(open(path))
    ev["results"]["500"]["failed_clips"] = 3  # its per-clip falls say 1
    open(path, "w").write(json.dumps(ev))
    with pytest.raises(SystemExit, match="1 clips with a fall and failed_clips 3"):
        table.read_run(os.path.dirname(path))
    ev["results"]["500"]["failed_clips"], ev["protocol"]["name"] = 1, "lafan1_nominal_v1"
    open(path, "w").write(json.dumps(ev))
    with pytest.raises(SystemExit, match="its protocol is lafan1_nominal_v1"):
        table.read_run(os.path.dirname(path))


def run_sh(tmp_path, *args, **env):
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "NABLAPO": str(tmp_path / "checkout"), "GPU": "cpu", "CPUS": "0", **env}
    return subprocess.run(["bash", os.path.join(HERE, "run.sh"), *args], env=env, capture_output=True, text=True)


@pytest.mark.skipif(sys.platform != "linux", reason="run.sh uses GNU realpath and flock, as the machines it runs on have them")
def test_run_sh_refuses(tmp_path):
    (tmp_path / "checkout").mkdir()
    r = run_sh(tmp_path, "a_s0", "lafan1_tracking.toml", "0")
    assert r.returncode == 1 and "is not a NablaPO checkout" in r.stderr
    assert "a_s0: " in (tmp_path / "checkout" / "runs" / "ALARM").read_text()
    for override, said in (("run.seed=1", "the seed and the run directory are this script's arguments"), ("--hours", "is not an override")):
        r = run_sh(tmp_path, "b_s0", "lafan1_tracking.toml", "0", override)
        assert r.returncode == 1 and said in r.stderr
    (tmp_path / "checkout" / "runs" / "c_s0").mkdir()
    r = run_sh(tmp_path, "c_s0", "lafan1_tracking.toml", "0")
    assert r.returncode == 1 and "a run is made once" in r.stderr
    assert run_sh(tmp_path, "d_s0").returncode != 0  # no configuration, no seed


def test_record_pack_has_the_layout_tools_render_reads():
    """record.py's pack: the keys and shapes of `python -m ndm_gym.evaluate --record`, and the reference's rotation from its quaternion (w x y z)."""
    import numpy as np
    import record

    T, C, F, J = 5, 2, 7, 29
    rng = np.random.default_rng(0)
    qpos = rng.normal(size=(T, C, 7 + J)).astype(np.float32)
    ref = rng.normal(size=(F, 7 + J)).astype(np.float32)
    ref[:, 3:7] = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]  # a quarter turn about z
    names = [f"j{i}" for i in range(J)]
    d = record.pack(["a", "b"], qpos, np.zeros((T, C), np.int32), np.ones((T, C), bool), ref, [0, 4], [4, 3], names, names)
    assert {k: v.shape for k, v in d.items()} == {
        "names": (C,), "root_p": (T, C, 3), "root_quat": (T, C, 4), "q": (T, C, J), "f": (T, C), "alive": (T, C),
        "ref_root_p": (F, 3), "ref_root_R": (F, 3, 3), "ref_q": (F, J), "clip_start": (C,), "clip_len": (C,),
    }  # fmt: skip
    np.testing.assert_allclose(d["ref_root_R"][0] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(d["q"], qpos[..., 7:])
    np.testing.assert_array_equal(d["ref_q"], ref[:, 7:])


def test_record_pack_maps_the_joints_by_name():
    """record.py's pack puts NablaPO's joints in the library's order by name, and refuses joints that do not match."""
    import numpy as np
    import record

    rng = np.random.default_rng(1)
    qpos, ref = rng.normal(size=(2, 1, 10)), rng.normal(size=(3, 10))
    ref[:, 3:7] = [1.0, 0.0, 0.0, 0.0]
    ours, lib = ["a", "b", "c"], ["c", "a", "b"]
    d = record.pack(["x"], qpos, np.zeros((2, 1), int), np.ones((2, 1), bool), ref, [0], [3], ours, lib)
    np.testing.assert_array_equal(d["q"], qpos[..., [9, 7, 8]])
    np.testing.assert_array_equal(d["ref_q"], ref[:, [9, 7, 8]])
    with pytest.raises(ValueError, match="joints differ"):
        record.pack(["x"], qpos, np.zeros((2, 1), int), np.ones((2, 1), bool), ref, [0], [3], ours, ["a", "b", "d"])


def test_library_joints_reads_the_mjcf_order(tmp_path):
    """record.py's library_joints: the hinge joints in document order, without the free joint; a missing file is an error."""
    import record

    xml = tmp_path / "g1.xml"
    xml.write_text('<mujoco><default><joint damping="1"/></default><worldbody><body><freejoint name="root"/><joint name="h" type="hinge"/>'
                   '<body><joint name="k"/></body></body></worldbody></mujoco>')  # fmt: skip
    assert record.library_joints(str(xml)) == ["h", "k"]
    with pytest.raises(FileNotFoundError):
        record.library_joints(str(tmp_path / "none.xml"))
