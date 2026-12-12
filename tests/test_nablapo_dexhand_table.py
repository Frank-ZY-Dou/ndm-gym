"""benchmarks/xhand_tracking/nablapo/table.py on run directories written here in the format of NablaPO's log.jsonl and of the dexhand
task's eval_<protocol>.json. No GPU, no data."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("dexhand_table", Path(__file__).parent.parent / "benchmarks" / "xhand_tracking" / "nablapo" / "table.py")
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


def make_run(root, name, evals, update_s=0.5, done=True, cut=False):
    """A run directory: evals is [(update, success, object mm)]; the training clock is update_s per update."""
    run = root / name
    run.mkdir()
    last = max(u for u, _, _ in evals)
    lines = [json.dumps({"update": u, "update_s": update_s if u >= 50 else 30.0, "wall_s": u * update_s})
             for u in range(0, last + 1, 25)]
    lines.append(json.dumps({"gpu_mem_gb": {"peak_bytes_in_use": 1.0}}))  # a row without an update is not a log row
    if cut:
        lines.append('{"update": 99999, "upd')
    (run / "log.jsonl").write_text("\n".join(lines))
    res = {str(u): {"update": u, "wall_s": u * update_s, "success_rate": s, "object_pos_mm": mm,
                    "object_pos_final_mm": mm + 1.0, "fingertip_mm": 6.0, "object_lift_m": 0.25} for u, s, mm in evals}
    (run / "eval_dexhand_nominal.json").write_text(json.dumps({"results": res}))
    if done:
        (run / "DONE").write_text(str(last))
    return run


def test_target_columns(tmp_path):
    # at the target at 50, below it at 100 (success) and 150 (the object 12 mm away), then at it to the end
    evals = [(25, 0.5, 30.0), (50, 1.0, 5.0), (75, 1.0, 5.0), (100, 0.9, 6.0), (125, 1.0, 4.0), (150, 1.0, 12.0),
             (175, 1.0, 4.0), (200, 0.995, 4.0), (225, 1.0, 3.0)]
    r = table.read_run(make_run(tmp_path, "xhand_apple_s0", evals), "dexhand_nominal", 0.99, 10.0)
    assert r["first"] == (50, 25.0)
    assert r["held"] == (175, 87.5)  # 50 and 75 are two in a row only
    assert r["steady"] == (175, 87.5)
    assert r["below"] == (1, 0.9, 7)  # of the 7 after the first; the 12 mm one has a success of 1: not below the target
    assert "| 1 of 7 (lowest 90.0 %) |" in table.row(r)
    assert r["s_per_update"] == 0.5 and r["updates"] == 225 and r["notes"] == []
    assert r["last"][0] == 225


def test_never_at_the_target_and_unfinished(tmp_path):
    r = table.read_run(make_run(tmp_path, "inspire_can_s1", [(25, 0.2, 40.0), (50, 0.98, 4.0)], done=False, cut=True),
                       "dexhand_nominal", 0.99, 10.0)
    assert r["first"] is None and r["held"] is None and r["steady"] is None and r["below"] == (0, None, 0)
    assert r["notes"] == ["the log's last line is cut", "not finished"]
    assert "not reached" in table.row(r)


def test_no_evaluation_is_reported(tmp_path):
    run = tmp_path / "allegro_can_s0"
    run.mkdir()
    r = table.read_run(run, "dexhand_nominal", 0.99, 10.0)
    assert r["evals"] == 0 and "no evaluation" in table.row(r)


def test_a_broken_log_line_in_the_middle_is_an_error(tmp_path):
    run = make_run(tmp_path, "xhand_can_s0", [(50, 1.0, 3.0)])
    (run / "log.jsonl").write_text('{"update": 0, "update_s": 1.0, "wall_s": 0.0}\n{"upd\n{"update": 25}')
    with pytest.raises(SystemExit):
        table.read_log(run)


def test_arms_mean_over_seeds(tmp_path, capsys):
    a = make_run(tmp_path, "xhand_apple_s0", [(50, 1.0, 4.0), (75, 1.0, 4.0), (100, 1.0, 4.0)], update_s=0.4)
    b = make_run(tmp_path, "xhand_apple_s1", [(50, 0.5, 4.0), (75, 1.0, 2.0), (100, 1.0, 2.0)], update_s=0.6)
    table.main([str(a), str(b)])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 5 and out[0] == table.HEAD
    arm = out[-1]
    assert arm.startswith("| xhand_apple: mean ± sd of 2 | 0.500 ± 0.141 |")
    assert "0.54 ± 0.29" in arm  # first at the target after 20 s and 45 s
    assert "3.0 ± 1.4" in arm  # the object's error of the last evaluations, 4 and 2 mm


def test_a_run_that_does_not_hold_the_target_counts_at_its_training_time(tmp_path, capsys):
    a = make_run(tmp_path, "allegro_can_s0", [(50, 1.0, 4.0), (75, 1.0, 4.0), (100, 1.0, 4.0)], update_s=0.6)  # from 30 s on
    b = make_run(tmp_path, "allegro_can_s1", [(50, 1.0, 4.0), (75, 1.0, 4.0), (100, 0.98, 4.0)], update_s=0.6)  # never: 60 s of training
    table.main([str(a), str(b)])
    arm = capsys.readouterr().out.splitlines()[-1].split("|")
    assert arm[3].strip() == "0.50 ± 0.00"  # the first evaluation at the target: both runs at 30 s
    missed = "0.75 ± 0.35 (1 of 2 not reached, at the whole training time)"  # 30 s and the second run's 60 s of training
    assert arm[4].strip() == missed and arm[5].strip() == missed  # the second run has two in a row only, and does not stay


def test_a_run_stopped_on_the_clock_counts_to_its_last_evaluation(tmp_path, capsys):
    # log rows every 20 updates; the run stops on the clock at update 2,656, between two rows, and evaluates at the stop
    def stopped(name, last_success):
        run = tmp_path / name
        run.mkdir()
        rows = [json.dumps({"update": u, "update_s": 0.5, "wall_s": 0.5 * u}) for u in range(0, 2641, 20)]
        (run / "log.jsonl").write_text("\n".join(rows))
        evals = [(u, 1.0) for u in range(25, 2651, 25)] + [(2656, last_success)]
        res = {str(u): {"update": u, "wall_s": 0.5 * u, "success_rate": s, "object_pos_mm": 4.0,
                        "object_pos_final_mm": 5.0, "fingertip_mm": 6.0, "object_lift_m": 0.25} for u, s in evals}
        (run / "eval_dexhand_nominal.json").write_text(json.dumps({"results": res}))
        (run / "DONE").write_text("2656")
        return run

    a, b = stopped("allegro_can_s0", 1.0), stopped("allegro_can_s1", 0.98)
    r = table.read_run(b, "dexhand_nominal", 0.99, 10.0)
    assert r["updates"] == 2640 and r["train_s"] == 1328.0  # the stop's clock, not the last log row's 1,320 s
    assert r["steady"] is None and r["below"] == (1, 0.98, 106)
    table.main([str(a), str(b)])
    arm = capsys.readouterr().out.splitlines()[-1].split("|")
    assert arm[5].strip() == "11.17 ± 15.50 (1 of 2 not reached, at the whole training time)"  # 12.5 s and 1,328 s


def test_a_missed_run_without_a_clock_is_an_error(tmp_path):
    a = make_run(tmp_path, "inspire_can_s0", [(50, 1.0, 4.0)])
    r = table.read_run(a, "dexhand_nominal", 0.99, 10.0)
    with pytest.raises(SystemExit):
        table.arm_row("inspire_can", [r, {**r, "run": "inspire_can_s1", "steady": None, "train_s": None}])
