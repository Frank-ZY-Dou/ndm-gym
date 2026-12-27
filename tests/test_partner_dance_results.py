"""The partner dance's results (benchmarks/g1_partner_dance/README.md, "Rules"): the 108 runs, their tables, the settings
rows and the videos' runs (summarize.py results), on made-up records. CPU only."""

import json
import math
import os
import shutil

import pytest
from test_partner_dance_round import GPU, summarize  # tests/ is on the path


def write_result(root, algo: str, version: str, dance: str, seed: int, *, hold=0.9, turn=0.8, grip=0.85, mpjpe=0.06, local=0.02, offset=0.05,
                 force=20.0, up=3, stop=9000, reason="rule", ms=140.0, wall=1200.0, gpu=GPU) -> str:  # fmt: skip
    """One run's records as the group step leaves them. Its three final evaluations are alike, except that ``up`` of them
    have both robots up; the turn's share is there on 1995 and 2255 only, the grip's measures with the grip only.
    ``reason="broken"``: a training that broke, without evaluations."""
    name = summarize.result_name(algo, version, dance, seed)
    run = os.path.join(str(root), name)
    os.makedirs(run)
    config, options = summarize.RUNS[algo, version]
    rec = {"run": {"config": config, "options": list(options), "clip": summarize.DANCES[dance], "seed": seed},
           "group": [summarize.result_name(algo, version, dance, s) for s in (6, 7, 8)]}  # fmt: skip
    if reason == "broken":
        rec.update(stop=None, reason="broken", exit=1, last_checkpoint=3000, error="ValueError: bad")
    else:
        rec.update(stop=stop, reason=reason, checkpoints={})
        ev = {"hold_share": hold, "mpjpe_g": mpjpe, "mpjpe_l": local, "offset_err": offset, "iteration": stop, "wall_time": wall}
        if dance in ("1995", "2255"):
            ev["hold_share_turn"] = turn
        if version in ("grip", "hold"):
            ev.update(grip_share=grip, grip_releases=1.0, grip_force_median=force, grip_force_p99=None if force is None else 70.0)
        evals = [{**ev, "pair_success": float(r < up), "repeat": r} for r in range(3)]
        json.dump(evals, open(os.path.join(run, "eval.json"), "w"))
    train = {"iteration": 15000, "minutes": 35.0, "sim_steps": 61440000, "it_per_s": 7.1, "ms_per_iteration": ms, "gpu": gpu}
    json.dump(train, open(os.path.join(run, "train.json"), "w"))
    json.dump(rec, open(os.path.join(run, "stop.json"), "w"))
    return run


def write_results(root, special: dict | None = None) -> None:
    """The 108 runs, alike except ``special``: a run's name → its write_result keywords."""
    for algo, version in summarize.RUNS:
        for dance in summarize.DANCES if version in ("hold", "neither") else ("1995", "2255"):
            for seed in (6, 7, 8):
                write_result(root, algo, version, dance, seed, **(special or {}).get(f"{algo}_{version}_{dance}_s{seed}", {}))


def tables(root) -> dict[str, list[str]]:
    return {title: table.splitlines() for title, table in summarize.results_tables(str(root)).items()}


def test_the_commands_are_the_108_runs():
    cmds = summarize.commands()
    assert len(cmds) == len(set(cmds)) == 108
    assert cmds[0] == ("bash benchmarks/g1_partner_dance/run.sh two-g1-supertrack data/interhuman_hold/interhuman_1922.npz 6 "
                       "logs/results/st_neither_1922_s6 --iterations 15000")  # fmt: skip
    assert ("bash benchmarks/g1_partner_dance/run.sh two-g1-supermimic data/interhuman_hold/interhuman_2255.npz 7 "
            "logs/results/sm_grip_2255_s7 --lr 2e-4 --iterations 15000 --grip") in cmds  # fmt: skip
    assert [c.split()[4] for c in cmds] == ["6"] * 36 + ["7"] * 36 + ["8"] * 36
    assert sum("interhuman_2544_11to26.npz" in c for c in cmds) == 12


def test_the_tables(tmp_path):
    write_results(tmp_path, {
        "st_hold_1922_s6": {"hold": 0.95}, "st_hold_1922_s7": {"hold": 0.97}, "st_hold_1922_s8": {"hold": 0.99},
        **{f"sm_neither_2203_s{s}": {"stop": 15000, "reason": "cap"} for s in (6, 7, 8)},
        "st_neither_2257_s7": {"reason": "broken"},
    })  # fmt: skip
    t = tables(tmp_path)
    assert list(t) == ["Settings", "Hold share (%)", "Global MPJPE (mm)", "Other measures", "What the grip and the shared state add", "The grip",
                       "Time per iteration", "Training time to the stop (min)", "Every seed", "Every seed, the grip"]  # fmt: skip
    hold = t["Hold share (%)"]
    assert hold[0] == "| dance | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |"
    assert hold[2:5] == ["| 1922 | 90.0 ± 0.0 | 97.0 ± 2.0 | 90.0 ± 0.0 | 90.0 ± 0.0 |",
                         "| 2203 | 90.0 ± 0.0 | 90.0 ± 0.0 | 90.0 ± 0.0 † | 90.0 ± 0.0 |",
                         "| 2257 | 60.0 ± 52.0 ‡ | 90.0 ± 0.0 | 90.0 ± 0.0 | 90.0 ± 0.0 |"]  # fmt: skip
    assert hold[-1] == "| mean of the seven | 85.7 ± 7.4 ‡ | 91.0 ± 0.3 | 90.0 ± 0.0 † | 90.0 ± 0.0 |"
    error = t["Global MPJPE (mm)"]  # no MPJPE for the broken run, so none for its dance's mean nor for the seven's
    assert error[4] == "| 2257 | — ‡ | 60.0 ± 0.0 | 60.0 ± 0.0 | 60.0 ± 0.0 |" and error[-1].startswith("| mean of the seven | — ‡ | 60.0 ± 0.0 |")
    assert "| 2257 | both stay up (of 9) | 6 ‡ | 9 | 9 | 9 |" in t["Other measures"]
    assert "| SuperMimic | 2255 | the grip alone | 90.0 ± 0.0 | 80.0 ± 0.0 | 50.0 ± 0.0 | 60.0 ± 0.0 | 20.0 ± 0.0 | 9 of 9 |" in (
        t["What the grip and the shared state add"])  # fmt: skip
    assert "| SuperTrack | both | 1995 | 85.0 ± 0.0 | 1.0 ± 0.0 | 20.0 ± 0.0 | 70.0 ± 0.0 |" in t["The grip"]
    assert "| 1922 | 20.0 ± 0.0 |  |  | 20.0 ± 0.0 | 20.0 ± 0.0 |  |  | 20.0 ± 0.0 |" in t["Training time to the stop (min)"]
    assert ("| SuperTrack | neither | 2257 | 9,000 (rule); seed 7 broke | 90.0 / 0.0 / 90.0 |  | 50.0 / — / 50.0 | 60.0 / — / 60.0 "
            "| 20.0 / — / 20.0 | 3 / 0 / 3 |") in t["Every seed"]  # fmt: skip
    assert any(ln.startswith("| SuperMimic | neither | 2203 | 15,000 (cap) † |") for ln in t["Every seed"])
    rows = {title: len(lines) - 2 for title, lines in t.items()}
    assert (rows["Other measures"], rows["What the grip and the shared state add"], rows["The grip"]) == (24, 16, 18)
    assert (rows["Every seed"], rows["Every seed, the grip"]) == (40, 18)


def test_each_column_has_its_measure(tmp_path):
    """The made-up values of the measures all differ, so a row shows which measure each column holds."""
    write_results(tmp_path)
    t = tables(tmp_path)
    measures = "hold share (%) | in the turn (%) | pair offset error (mm) | global MPJPE (mm) | root-relative MPJPE (mm)"
    grip = "share gripped (%) | releases | force, median (N) | force, 99th percentile (N)"
    versions = "neither | the shared state alone | the grip alone | both"
    for title, header, row in [
        ("Other measures", f"dance | measure | {t['Hold share (%)'][0][10:-2]}", "2255 | root-relative MPJPE (mm)" + " | 20.0 ± 0.0" * 4),
        ("What the grip and the shared state add", f"algorithm | dance | version | {measures} | both stay up",
         "SuperTrack | 1995 | neither | 90.0 ± 0.0 | 80.0 ± 0.0 | 50.0 ± 0.0 | 60.0 ± 0.0 | 20.0 ± 0.0 | 9 of 9"),
        ("The grip", f"algorithm | version | dance | {grip}", "SuperMimic | both | 2544 | 85.0 ± 0.0 | 1.0 ± 0.0 | 20.0 ± 0.0 | 70.0 ± 0.0"),
        ("Training time to the stop (min)", f"dance | SuperTrack: {versions} | SuperMimic: {versions}", "1995" + " | 20.0 ± 0.0" * 8),
        ("Every seed", f"algorithm | version | dance | stop | {measures} | both stay up (of 3)", "SuperTrack | neither | 1995 | 9,000 (rule) | "
         "90.0 / 90.0 / 90.0 | 80.0 / 80.0 / 80.0 | 50.0 / 50.0 / 50.0 | 60.0 / 60.0 / 60.0 | 20.0 / 20.0 / 20.0 | 3 / 3 / 3"),
        ("Every seed, the grip", f"algorithm | version | dance | stop | {grip}", "SuperTrack | the grip alone | 2255 | 9,000 (rule) | "
         "85.0 / 85.0 / 85.0 | 1.0 / 1.0 / 1.0 | 20.0 / 20.0 / 20.0 | 70.0 / 70.0 / 70.0"),
    ]:  # fmt: skip
        assert t[title][0] == f"| {header} |" and f"| {row} |" in t[title], title


def test_a_seeds_value_is_the_mean_of_its_three_evaluations(tmp_path):
    """Not the first, the median or the best of the three; and none when one of the three has no finite value."""
    write_results(tmp_path)
    three = [{"hold_share": h, "mpjpe_g": e} for h, e in ((0.7, 0.05), (0.9, 0.061), (0.95, 0.099))]
    edit("eval.json", lambda evs: [ev.update(new) for ev, new in zip(evs, three)])(f"{tmp_path}/st_grip_1995_s7")
    edit("eval.json", lambda evs: evs[1].update(mpjpe_g=math.nan))(f"{tmp_path}/sm_grip_1995_s7")
    seeds = tables(tmp_path)["Every seed"]
    assert ("| SuperTrack | the grip alone | 1995 | 9,000 (rule) | 90.0 / 85.0 / 90.0 | 80.0 / 80.0 / 80.0 | 50.0 / 50.0 / 50.0 "
            "| 60.0 / 70.0 / 60.0 | 20.0 / 20.0 / 20.0 | 3 / 3 / 3 |") in seeds  # fmt: skip
    assert ("| SuperMimic | the grip alone | 1995 | 9,000 (rule) | 90.0 / 90.0 / 90.0 | 80.0 / 80.0 / 80.0 | 50.0 / 50.0 / 50.0 "
            "| 60.0 / — / 60.0 | 20.0 / 20.0 / 20.0 | 3 / 2 / 3 |") in seeds  # fmt: skip


def test_every_seeds_mean_of_the_seven(tmp_path):
    """What the settings rows compare: each seed's mean over the seven dances, for the versions that run on all of them."""
    write_results(tmp_path, {
        "st_hold_1922_s6": {"hold": 0.55}, "st_hold_2544_s8": {"mpjpe": 0.13, "up": 2}, "sm_hold_2203_s7": {"reason": "broken"},
        **{f"sm_neither_2203_s{s}": {"stop": 15000, "reason": "cap"} for s in (6, 7, 8)},
    })  # fmt: skip
    same = "90.0 / 90.0 / 90.0 |  | 50.0 / 50.0 / 50.0 | 60.0 / 60.0 / 60.0 | 20.0 / 20.0 / 20.0 | 21 / 21 / 21 of 21 |"
    assert [ln for ln in tables(tmp_path)["Every seed"] if "seven" in ln] == [
        f"| SuperTrack | neither | mean of the seven |  | {same}",
        "| SuperTrack | both | mean of the seven |  | 85.0 / 90.0 / 90.0 |  | 50.0 / 50.0 / 50.0 | 60.0 / 60.0 / 70.0 | 20.0 / 20.0 / 20.0 "
        "| 21 / 21 / 20 of 21 |",
        f"| SuperMimic | neither | mean of the seven | † | {same}",
        "| SuperMimic | both | mean of the seven | ‡ | 90.0 / 77.1 / 90.0 |  | 50.0 / — / 50.0 | 60.0 / — / 60.0 | 20.0 / — / 20.0 "
        "| 21 / 18 / 21 of 21 |",
    ]  # fmt: skip


def test_a_broken_run_is_marked_everywhere(tmp_path):
    """‡ on every number, or —, with a broken run in it, beside the cap's †: a training that stopped must not read like a
    policy that lets go. The tables of every seed name the seed at the stop instead; the time per iteration has no mark."""
    cap = {"stop": 15000, "reason": "cap"}
    write_results(tmp_path, {**{f"{v}_1995_s7": {"reason": "broken"} for v in ("st_grip", "st_hold", "sm_hold")},
                             "sm_hold_1995_s6": cap, "sm_hold_1995_s8": cap})  # fmt: skip
    t = tables(tmp_path)
    assert "| 1995 | 90.0 ± 0.0 | 60.0 ± 52.0 ‡ | 90.0 ± 0.0 | 60.0 ± 52.0 † ‡ |" in t["Hold share (%)"]
    assert t["Hold share (%)"][-1] == "| mean of the seven | 90.0 ± 0.0 | 85.7 ± 7.4 ‡ | 90.0 ± 0.0 | 85.7 ± 7.4 † ‡ |"
    assert "| 1995 | 60.0 ± 0.0 | — ‡ | 60.0 ± 0.0 | — ‡ |" in t["Global MPJPE (mm)"]
    assert t["Global MPJPE (mm)"][-1] == "| mean of the seven | 60.0 ± 0.0 | — ‡ | 60.0 ± 0.0 | — ‡ |"
    assert "| 1995 | both stay up (of 9) | 9 | 6 ‡ | 9 | 6 † ‡ |" in t["Other measures"]
    assert "| all seven | both stay up (of 63) | 63 | 60 ‡ | 63 | 60 † ‡ |" in t["Other measures"]
    assert "| SuperTrack | 1995 | the grip alone | 60.0 ± 52.0 ‡ | 53.3 ± 46.2 ‡ | — ‡ | — ‡ | — ‡ | 6 of 9 ‡ |" in (
        t["What the grip and the shared state add"])  # fmt: skip
    assert "| SuperTrack | the grip alone | 1995 | 56.7 ± 49.1 ‡ | — ‡ | — ‡ | — ‡ |" in t["The grip"]
    assert ("| 1995 | 20.0 ± 0.0 | 20.0 ± 0.0 | — ‡ | — ‡ | 20.0 ± 0.0 | 20.0 ± 0.0 | 20.0 ± 0.0 | — ‡ |"
            in t["Training time to the stop (min)"])  # fmt: skip
    assert not any("‡" in ln for ln in t["Time per iteration"])
    assert ("| SuperTrack | the grip alone | 1995 | 9,000 (rule); seed 7 broke | 90.0 / 0.0 / 90.0 | 80.0 / 0.0 / 80.0 | 50.0 / — / 50.0 "
            "| 60.0 / — / 60.0 | 20.0 / — / 20.0 | 3 / 0 / 3 |") in t["Every seed"]  # fmt: skip
    assert "| SuperMimic | both | 1995 | 15,000 (cap) †; seed 7 broke | 85.0 / 0.0 / 85.0 | 1.0 / — / 1.0 | 20.0 / — / 20.0 | 70.0 / — / 70.0 |" in (
        t["Every seed, the grip"])  # fmt: skip


def test_a_setup_at_the_cap_is_marked_everywhere(tmp_path):
    """Every number that comes from a setup still improving at the cap has the mark, but for the time per iteration, which
    doesn't depend on the stop; in the tables of every seed it stands once, at the stop."""
    write_results(tmp_path, {f"st_hold_1995_s{s}": {"stop": 15000, "reason": "cap"} for s in (6, 7, 8)})
    t = tables(tmp_path)
    assert "| 1995 | both stay up (of 9) | 9 | 9 † | 9 | 9 |" in t["Other measures"]
    assert "| all seven | both stay up (of 63) | 63 | 63 † | 63 | 63 |" in t["Other measures"]
    assert "| SuperTrack | 1995 | both | 90.0 ± 0.0 † | 80.0 ± 0.0 † | 50.0 ± 0.0 † | 60.0 ± 0.0 † | 20.0 ± 0.0 † | 9 of 9 † |" in (
        t["What the grip and the shared state add"])  # fmt: skip
    assert "| SuperTrack | both | 1995 | 85.0 ± 0.0 † | 1.0 ± 0.0 † | 20.0 ± 0.0 † | 70.0 ± 0.0 † |" in t["The grip"]
    assert ("| 1995 | 20.0 ± 0.0 | 20.0 ± 0.0 | 20.0 ± 0.0 | 20.0 ± 0.0 † | 20.0 ± 0.0 | 20.0 ± 0.0 | 20.0 ± 0.0 | 20.0 ± 0.0 |"
            in t["Training time to the stop (min)"])  # fmt: skip
    assert "| SuperTrack | both | 1995 | 15,000 (cap) † | 85.0 / 85.0 / 85.0 | 1.0 / 1.0 / 1.0 | 20.0 / 20.0 / 20.0 | 70.0 / 70.0 / 70.0 |" in (
        t["Every seed, the grip"])  # fmt: skip
    assert not any("†" in ln for ln in t["Time per iteration"])


def test_a_value_that_is_missing_gives_no_mean(tmp_path):
    """A grip that never closes has no force and a robot's state can blow up: the mean is —, and every seed is still given."""
    write_results(tmp_path, {
        "st_grip_1995_s7": {"force": None}, "sm_hold_6735_s8": {"mpjpe": math.nan}, "sm_state_2255_s6": {"reason": "broken", "ms": None},
    })  # fmt: skip
    t = tables(tmp_path)
    assert "| SuperTrack | the grip alone | 1995 | 85.0 ± 0.0 | 1.0 ± 0.0 | — | — |" in t["The grip"]
    assert ("| SuperTrack | the grip alone | 1995 | 9,000 (rule) | 85.0 / 85.0 / 85.0 | 1.0 / 1.0 / 1.0 | 20.0 / — / 20.0 | 70.0 / — / 70.0 |"
            in t["Every seed, the grip"])  # fmt: skip
    assert "| 6735 | 60.0 ± 0.0 | 60.0 ± 0.0 | 60.0 ± 0.0 | — |" in t["Global MPJPE (mm)"]
    assert "| 6735 | both stay up (of 9) | 9 | 9 | 9 | 6 |" in t["Other measures"]  # an evaluation without a finite MPJPE fails
    assert "| SuperMimic | the shared state alone | — | — |" in t["Time per iteration"]  # one of its six runs broke before its time


def test_the_time_table(tmp_path):
    """Six runs a version: 1995's and 2255's three seeds. 140 ... 145 ms without the grip, 147 ... 152 with it."""
    write_results(tmp_path, {f"st_{v}_{d}_s{s}": {"ms": base + 3.0 * i + s - 6} for v, base in (("neither", 140), ("grip", 147))
                             for i, d in enumerate(("1995", "2255")) for s in (6, 7, 8)})  # fmt: skip
    lines = tables(tmp_path)["Time per iteration"]
    assert lines[0] == "| algorithm | version | ms per iteration, NVIDIA A100-SXM4-80GB | difference from neither |"
    assert "| SuperTrack | neither | 142.5 ± 1.9 |  |" in lines
    assert "| SuperTrack | the grip alone | 149.5 ± 1.9 | +7.0 (+4.9 %) |" in lines


ST, SM = "`--config two-g1-hold-supertrack`", "`--config two-g1-hold-supermimic`"


@pytest.mark.parametrize("special, row", [
    # every seed of SuperTrack above every seed of SuperMimic
    ({f"st_hold_{d}_s{s}": {"hold": 0.95} for d in summarize.DANCES for s in (6, 7, 8)},
     f"| highest hold share | {ST} | mean of the seven dances: SuperTrack 95.0 ± 0.0 %, SuperMimic 90.0 ± 0.0 %; both robots up in 63 / 63 of 63 "
     f"evaluations (seeds 6-8, {GPU}) |"),
    # level: one seed of SuperTrack is below SuperMimic's
    ({f"st_hold_{d}_s{s}": {"hold": h} for d in summarize.DANCES for s, h in ((6, 0.92), (7, 0.93), (8, 0.88))},
     f"| highest hold share | {ST}, {SM} (level) | mean of the seven dances: SuperTrack 91.0 ± 2.6 %, SuperMimic 90.0 ± 0.0 %; both robots up in "
     f"63 / 63 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # an exact tie is level too
    ({}, f"| lowest global MPJPE | {ST}, {SM} (level) | mean of the seven dances: SuperTrack 60.0 ± 0.0 mm, SuperMimic 60.0 ± 0.0 mm; both robots "
         f"up in 63 / 63 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # the lower error of the two, both robots up in every evaluation
    ({f"sm_hold_{d}_s{s}": {"mpjpe": 0.05} for d in summarize.DANCES for s in (6, 7, 8)},
     f"| lowest global MPJPE | {SM} | mean of the seven dances: SuperTrack 60.0 ± 0.0 mm, SuperMimic 50.0 ± 0.0 mm; both robots up in 63 / 63 of 63 "
     f"evaluations (seeds 6-8, {GPU}) |"),
    # the lower error, but a fall in one evaluation: not ranked
    ({**{f"sm_hold_{d}_s{s}": {"mpjpe": 0.05} for d in summarize.DANCES for s in (6, 7, 8)}, "sm_hold_1922_s6": {"mpjpe": 0.05, "up": 2}},
     f"| lowest global MPJPE | {ST} | mean of the seven dances: SuperTrack 60.0 ± 0.0 mm, SuperMimic 50.0 ± 0.0 mm (not ranked: fewer evaluations "
     f"with both robots up); both robots up in 63 / 62 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # a broken run: no mean, and the row names it
    ({"st_hold_2203_s7": {"reason": "broken"}},
     f"| lowest global MPJPE | {SM} | mean of the seven dances: SuperTrack — (no value: st_hold_2203_s7), SuperMimic 60.0 ± 0.0 mm; both robots "
     f"up in 60 / 63 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # a broken run holds nothing: the hold share has a mean, and both are ranked (level: SuperTrack's other seeds are SuperMimic's equals)
    ({"st_hold_2203_s7": {"reason": "broken"}},
     f"| highest hold share | {ST}, {SM} (level) | mean of the seven dances: SuperTrack 85.7 ± 7.4 % ‡ (broken, counted as 0: "
     f"st_hold_2203_s7), SuperMimic 90.0 ± 0.0 %; both robots up in 60 / 63 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # a broken run of each: no configuration has a mean to rank
    ({"st_hold_2203_s7": {"reason": "broken"}, "sm_hold_1922_s8": {"reason": "broken"}},
     f"| lowest global MPJPE | — | mean of the seven dances: SuperTrack — (no value: st_hold_2203_s7), SuperMimic — (no value: sm_hold_1922_s8); "
     f"both robots up in 60 / 60 of 63 evaluations (seeds 6-8, {GPU}) |"),
    # a setup that ended at the cap
    ({f"sm_hold_2203_s{s}": {"stop": 15000, "reason": "cap", "hold": 0.8} for s in (6, 7, 8)},
     f"| highest hold share | {ST} | mean of the seven dances: SuperTrack 90.0 ± 0.0 %, SuperMimic 88.6 ± 0.0 % †; both robots up in 63 / 63 of 63 "
     f"evaluations; within 15,000 iterations (seeds 6-8, {GPU}) |"),
])  # fmt: skip
def test_the_settings_rows(tmp_path, special, row):
    write_results(tmp_path, special)
    assert row in tables(tmp_path)["Settings"]


def test_the_videos_runs_are_in_the_rules_order(tmp_path):
    write_results(tmp_path, {
        "sm_hold_1995_s7": {"mpjpe": 0.04}, "st_hold_1995_s8": {"mpjpe": 0.05},
        "st_hold_1995_s6": {"mpjpe": 0.03, "up": 2},  # the lowest error, but a robot falls in one final evaluation
        "sm_hold_2203_s6": {"reason": "broken"},  # no checkpoint at the stop to record
    })  # fmt: skip
    takes = summarize.takes(str(tmp_path))
    assert takes["1995"][:2] == ["sm_hold_1995_s7", "st_hold_1995_s8"] and takes["1995"][-1] == "st_hold_1995_s6"
    assert takes["2203"] == ["st_hold_2203_s6", "st_hold_2203_s7", "st_hold_2203_s8", "sm_hold_2203_s7", "sm_hold_2203_s8"]  # an exact tie
    assert takes["2255, SuperTrack, the grip alone"] == [f"st_grip_2255_s{s}" for s in (6, 7, 8)]
    assert len(takes) == 15 and [len(v) for v in takes.values()] == [6, 5, 6, 6, 6, 6, 6] + [3] * 8


def edit(file: str, change):
    """Changes one of a run's records in place, by ``change``, a function of its JSON."""

    def apply(run: str) -> None:
        path = os.path.join(run, file)
        rec = json.load(open(path))
        change(rec)
        json.dump(rec, open(path, "w"))

    return apply


def copied(run: str) -> None:
    """A folder too many: st_hold_1995_s6's records under another name."""
    shutil.copytree(os.path.join(os.path.dirname(run), "st_hold_1995_s6"), run)


def another_stop(run: str) -> None:
    edit("stop.json", lambda rec: rec.update(stop=10000))(run)
    edit("eval.json", lambda evs: [ev.update(iteration=10000) for ev in evs])(run)


@pytest.mark.parametrize("run, change, text", [
    ("st_grip_1995_s7", shutil.rmtree, "missing"),
    ("st_hold_1995_s5", copied, "not one of the 108"),
    ("st_base_1995_s6", copied, "not one of the 108"),
    ("sm_neither_1922_s6", edit("stop.json", lambda rec: rec["run"].update(options=["--lr", "4e-4", "--iterations", "15000"])), "4e-4"),
    ("sm_neither_1922_s6", edit("stop.json", lambda rec: rec.update(group=["sm_neither_1922_s6"])), "group"),
    ("st_hold_2544_s8", another_stop, "different stops"),
    ("st_hold_2544_s8", lambda run: os.remove(os.path.join(run, "stop.json")), "stop.json"),
    ("st_hold_2544_s8", lambda run: os.remove(os.path.join(run, "eval.json")), "eval.json"),
    ("st_hold_2544_s8", lambda run: open(os.path.join(run, "eval.json"), "w").write('[{"hold_share": 0.9'), "eval.json"),
    ("st_hold_2544_s8", edit("eval.json", lambda evs: evs.pop()), "2 evaluations"),
    ("st_hold_2544_s8", edit("eval.json", lambda evs: evs[1].update(iteration=8000)), "stop checkpoint"),
    ("st_hold_2544_s8", edit("eval.json", lambda evs: evs[1].pop("offset_err")), "offset_err"),
    ("st_hold_2544_s8", edit("eval.json", lambda evs: evs[1].update(mpjpe_g=None)), "mpjpe_g"),
    ("st_state_1995_s6", edit("eval.json", lambda evs: evs[2].pop("hold_share_turn")), "--turn"),
    ("st_hold_1922_s6", edit("eval.json", lambda evs: evs[2].update(hold_share_turn=0.5)), "no turn"),
    ("sm_grip_2255_s8", edit("eval.json", lambda evs: evs[0].pop("grip_share")), "--grip"),
    ("sm_state_2255_s8", edit("eval.json", lambda evs: evs[0].update(grip_share=0.5)), "without the grip"),
    ("st_hold_2544_s8", lambda run: os.remove(os.path.join(run, "train.json")), "train.json"),
    ("st_hold_2544_s8", edit("train.json", lambda rec: rec.pop("ms_per_iteration")), "ms_per_iteration"),
    ("st_hold_2544_s8", edit("train.json", lambda rec: rec.pop("gpu")), "gpu"),
    ("st_hold_2544_s8", edit("train.json", lambda rec: rec.update(gpu="NVIDIA A100 80GB PCIe")), "GPU"),
])  # fmt: skip
def test_the_results_refuse(tmp_path, run, change, text):
    write_results(tmp_path)
    summarize.results_tables(str(tmp_path))  # complete before the change
    change(os.path.join(str(tmp_path), run))
    for read in (summarize.results_tables, summarize.takes):
        with pytest.raises(ValueError) as e:
            read(str(tmp_path))
        assert run in str(e.value) and text in str(e.value)


def test_a_missing_records_folder_is_named(tmp_path):
    with pytest.raises(ValueError, match="nowhere"):
        summarize.results_tables(str(tmp_path / "nowhere"))


def test_the_summary_prints_every_table(tmp_path, capsys):
    write_results(tmp_path)
    summarize.main(["results", "--records", str(tmp_path)])
    out = capsys.readouterr().out
    for title, table in summarize.results_tables(str(tmp_path)).items():
        assert f"{title}\n\n{table}\n" in out
    summarize.main(["results", "--records", str(tmp_path), "--takes"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 15 and lines[-1] == "2255, SuperMimic, both: sm_hold_2255_s6 sm_hold_2255_s7 sm_hold_2255_s8"
    summarize.main(["results", "--commands"])
    assert capsys.readouterr().out.splitlines() == summarize.commands()


@pytest.mark.parametrize("option", ["--commands", "--takes"])
def test_the_round_has_no_commands_and_no_takes(option, capsys):
    with pytest.raises(SystemExit) as e:
        summarize.main(["round", option])
    assert e.value.code == 2 and f"error: {option} is for the results" in capsys.readouterr().err  # the usage line names it too
