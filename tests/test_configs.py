"""Named run configurations (ndm_gym.configs): each one parses with its trainer's own parser, the command line's options come
after it (so they take precedence), the run records the name, and an unknown name or a second --config is an error."""

import os
import sys

import pytest

from ndm_gym import configs
from ndm_gym.robots import g1


def parse(trainer, argv):
    if trainer == "train":
        from ndm_gym import train

        old = sys.argv
        sys.argv = ["ndm-train", *argv]
        try:
            return train.parse_args()
        finally:
            sys.argv = old
    mod = __import__(f"ndm_gym.{trainer}", fromlist=["parse_args"])
    return mod.parse_args(argv)


EXTRA = {"train": [], "train_hand": ["--clip", "clip"], "train_muscles": [], "train_quadrotor": ["--flight", "flight"], "train_quadruped": [],
         "train_robomimic": ["--task", "lift"], "train_hoi": ["--task", "move_suitcase"], "train_animal": [], "train_humanoid": [],
         "train_sharpa": ["--tool", "claw_hammer", "--task", "swing_down"]}  # fmt: skip


@pytest.mark.parametrize("trainer, name", [(t, n) for t, names in configs.CONFIGS.items() for n in names])
def test_every_configuration_parses(trainer, name):
    extra = EXTRA[trainer] + (["--motion_dir", "clip.npz"] if name.startswith("two-g1") else [])
    args = parse(trainer, ["--config", name, *extra])
    assert args.config == name
    algo = "supertrack" if "supertrack" in name else "supermimic"
    assert args.algo == algo


def test_the_command_line_takes_precedence_and_errors():
    argv = configs.expand(["--config", "lafan1-supertrack-fast", "--wm_lr", "1e-3"], "train")
    assert argv.index("--wm_lr", argv.index("--st_quad_w")) > 0 and argv[-4:] == ["--wm_lr", "1e-3", "--config", "lafan1-supertrack-fast"]
    assert parse("train", ["--config", "lafan1-supertrack-fast", "--wm_lr", "1e-3"]).wm_lr == 1e-3
    with pytest.raises(ValueError, match="not a configuration"):
        configs.expand(["--config", "lafan1-supertrack-fastest"], "train")
    with pytest.raises(ValueError, match="not a configuration"):  # each trainer reads its own
        configs.expand(["--config", "hand-supertrack-fast"], "train")
    with pytest.raises(ValueError, match="one configuration"):
        configs.expand(["--config", "lafan1-supertrack-fast", "--config=lafan1-supermimic-fast"], "train")
    assert configs.expand(["--algo", "supertrack"], "train") == ["--algo", "supertrack"]  # no --config: unchanged


CLIP = ["--motion_dir", "clip.npz"]
# the partner dance's configurations and the Two G1s configuration each is built from (benchmarks/g1_partner_dance/README.md, "Rules")
HOLD = {"two-g1-hold-supertrack": "two-g1-supertrack", "two-g1-hold-supermimic": "two-g1-supermimic"}
# the tuning round's candidates (the same rules): each option the round changes, its value in the configuration, and the change
ROUND = {
    "two-g1-hold-supertrack": [
        ("st_fail_w", 5.0, "10"),
        ("st_balance_w", 4.0, "2"),
        ("lr", 4e-4, "2e-4"),
        ("imag_start_perturb", 0.0, "0.3"),
    ],
    "two-g1-hold-supermimic": [
        ("reward_std_scale", 0.7, "0.5"),
        ("action_noise", 0.3, "0.2"),
        ("lr", 4e-4, "2e-4"),
        ("imag_start_perturb", 0.3, "0"),
    ],
}
# the round's pick for each configuration (benchmarks/g1_partner_dance/results.md): its change, as ROUND writes it, or None
PICK = {"two-g1-hold-supertrack": None, "two-g1-hold-supermimic": ("lr", "2e-4")}


@pytest.mark.parametrize("name", list(HOLD))
def test_the_hold_configurations_are_two_g1s_with_the_grip_and_the_shared_state(name):
    """Each partner-dance configuration parses to its Two G1s configuration's arguments with the grip, the shared state, the
    benchmark's cap of 15,000 iterations (a checkpoint kept every 1,000, as Two G1s') and the tuning round's pick, and nothing
    else."""
    got, two = vars(parse("train", ["--config", name, *CLIP])), vars(parse("train", ["--config", HOLD[name], *CLIP]))
    pick = {PICK[name][0]} if PICK[name] else set()
    assert {k for k in got if got[k] != two[k]} == {"config", "grip", "shared_state", "iterations"} | pick
    assert got["grip"] and got["shared_state"] and (got["iterations"], two["iterations"], got["ckpt_every"]) == (15000, 9396, 1000)
    if PICK[name]:
        assert got[PICK[name][0]] == float(PICK[name][1])


@pytest.mark.parametrize("name, opt, start, value", [(n, *c) for n, cands in ROUND.items() for c in cands])
def test_each_round_candidate_changes_one_option(name, opt, start, value):
    """The round's start (the Two G1s configuration with the grip, the shared state and the cap, as the round ran it) holds
    the rules' starting value, and the candidate (the start and one option on the command line) differs from it in that option
    alone, among all the parsed arguments."""
    start_argv = ["--config", HOLD[name], *CLIP, "--grip", "--shared_state", "--iterations", "15000"]
    base = vars(parse("train", start_argv))
    cand = vars(parse("train", [*start_argv, f"--{opt}", value]))
    assert base[opt] == start and cand[opt] == float(value)
    assert {k for k in base if base[k] != cand[k]} == {opt}


@pytest.mark.parametrize("algo", ["st", "sm"])
def test_the_results_versions_differ_in_the_grip_and_the_shared_state(algo):
    """The results' four versions of the partner dance (benchmarks/g1_partner_dance/summarize.py, RUNS) parse to the same
    arguments but for the grip and the shared state."""
    from test_partner_dance_round import summarize

    runs = {v: summarize.RUNS[algo, v] for v in ("hold", "neither", "grip", "state")}
    got = {v: vars(parse("train", ["--config", config, *CLIP, *options])) for v, (config, options) in runs.items()}
    assert {v: (a["grip"], a["shared_state"]) for v, a in got.items()} == {
        "hold": (True, True), "neither": (False, False), "grip": (True, False), "state": (False, True)}  # fmt: skip
    for a in got.values():
        assert {k for k in a if a[k] != got["neither"][k]} <= {"config", "grip", "shared_state"}
        assert (a["iterations"], a["ckpt_every"]) == (15000, 1000)


def test_the_task_page_lists_the_round():
    """The partner dance's page (docs/tasks/g1_partner_dance.md) has a table row per configuration that gives each of the tuning
    round's single changes as the option and value a run is launched with."""
    import os

    page = open(os.path.join(os.path.dirname(__file__), "..", "docs", "tasks", "g1_partner_dance.md")).read()
    rows = {line.split("|")[1].strip(" `"): line for line in page.splitlines() if line.startswith("| `two-g1-hold-")}
    assert set(rows) == set(ROUND)
    for name, cands in ROUND.items():
        assert all(f"`--{opt} {value}`" in rows[name] for opt, _, value in cands), rows[name]


# the arguments of the muscles' 3 h RigidFormer runs, seed 1's without the seed (benchmarks/musclevae/results.md)
MUSCLE_RF_RUNS = {
    "muscles-supertrack-rf": (
        "--algo supertrack --st_fail_w 5 --st_balance_w 4 --pi_ema 0.995 --lr 4e-4 --wm_batches 5 --pi_opt muon --wm_only_iters 0 "
        "--pi_batch 2048 --pi_lr_mult 4 --lr_decay_len 300 --lr_decay_by 1400 --wm_backbone rigidformer --rf_muscle_tokens body --rf_dim 128 "
        "--rf_layers 2 --rf_heads 4 --rf_registers 9 --rf_fused_train --rf_fused_features --wm_lr 5e-3 --wm_opt muon --no_sync --fused_adam "
        "--update_graphs --graph_early --collect_graph --reset_masked --ckpt_light --max_hours 3 --iterations 1000000 --ckpt_every 2000 "
        "--last_every_min 10"
    ),
    "muscles-supermimic-rf": (
        "--algo supermimic --reward_std_scale 0.5 --action_noise 0.3 --imag_start_perturb 0.3 --pi_ema 0.995 --lr 4e-4 --wm_batches 8 "
        "--pi_opt muon --wm_only_iters 0 --pi_batch 2048 --pi_lr_mult 2 --lr_decay_len 300 --lr_decay_by 1400 --wm_backbone rigidformer "
        "--rf_muscle_tokens body --rf_dim 128 --rf_layers 2 --rf_heads 4 --rf_registers 9 --rf_fused_train --rf_fused_features --wm_lr 5e-3 "
        "--no_sync --fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light --max_hours 3 --iterations 1000000 "
        "--ckpt_every 2000 --last_every_min 10"
    ),
}


def test_the_muscle_rigidformer_configurations_are_their_3h_runs():
    """muscles-supertrack-rf and muscles-supermimic-rf parse to the arguments of the muscles' 3 h RigidFormer runs."""
    for name, run in MUSCLE_RF_RUNS.items():
        got, want = vars(parse("train_muscles", ["--config", name])), vars(parse("train_muscles", run.split()))
        assert got.pop("config") == name and want.pop("config") is None
        assert got == want, name


# the options of the runs' code that this trainer does not have, as the runs recorded them: each at its default, off
NOT_HERE = {"rf_bptt_keep_readout": False, "rwm_init_std": 1.0, "rwm_mix_real": 0, "rwm_persist_imag": False, "rwm_imag_max_len": 256,
            "rwm_ppo": None, "rwm_real_only": False, "st_surface_w": 0.0, "st_surface_only": False, "dcm_reward": 0.0, "imag_ref_replay": 0.0,
            "reward_std_adapt": 0.0, "st_calib_iter": 0, "st_dcm_w": 0.0, "st_task_weights": False}


@pytest.mark.parametrize("name", ["lafan1-supertrack-accurate", "lafan1-supermimic-accurate", "lafan1-supertrack-rf-accurate",
                                  "lafan1-supermimic-rf-accurate"])
def test_the_lafan1_accurate_configurations_are_their_3h_runs(name):
    """lafan1-supertrack-accurate, lafan1-supermimic-accurate and their RigidFormer versions parse to the arguments their 3 h runs recorded
    (seed 12's, tests/data/configs/<name>.args.json, kept without the run's configuration name and log directory, and without the runs'
    other options this trainer does not have, each of them off): every recorded argument but the seed and the motion directory; the
    options added after the runs are at their defaults here, and the recorded options this trainer does not have (NOT_HERE) were off."""
    import json
    import os

    rec = json.load(open(os.path.join(os.path.dirname(__file__), "data", "configs", f"{name}.args.json")))
    got = vars(parse("train", ["--config", name]))
    assert got["config"] == name
    absent = {k: rec.pop(k) for k in set(rec) - set(got)}
    assert absent.items() <= NOT_HERE.items(), absent
    skip = {"seed", "motion_dir"}
    assert {k: v for k, v in got.items() if k in rec and k not in skip} == {k: v for k, v in rec.items() if k not in skip}


@pytest.mark.parametrize("name", list(configs.CONFIGS["train_quadrotor"]))
def test_the_quadrotor_configurations_are_their_runs(name):
    """Each quadrotor configuration parses to the arguments a run of its README row recorded (seed 0's on one flight,
    tests/data/configs/<name>.args.json, kept without the configuration's name and the run's directories): every recorded argument
    but the seed. The fast configurations' runs were capped at 3,000 iterations and stopped once the target had held for 500; the
    cap sets only where a run ends (the learning rate's schedule is --lr_decay_iters'). The recorded options this trainer does not
    have (NOT_HERE) were off."""
    import json
    import os

    rec = json.load(open(os.path.join(os.path.dirname(__file__), "data", "configs", f"{name}.args.json")))
    got = vars(parse("train_quadrotor", ["--config", name, "--flight", *rec["flight"]]))
    assert got["config"] == name
    absent = {k: rec.pop(k) for k in set(rec) - set(got)}
    assert absent.items() <= NOT_HERE.items(), absent
    assert rec.pop("iterations") == (3000 if name.endswith("-fast") else got["iterations"])
    assert {k: v for k, v in got.items() if k in rec and k != "seed"} == {k: v for k, v in rec.items() if k != "seed"}


@pytest.mark.parametrize("name", list(configs.CONFIGS["train_robomimic"]))
def test_the_manipulation_configurations_are_their_runs(name):
    """Each manipulation configuration parses to the arguments a run of its results recorded (seed 10's on Lift; the
    bimanual configurations' seed 0's on Transfer Cube, trained by run_formal.sh to its cap of 48,000 iterations, the
    configuration's 12,000 and on; tests/data/configs/<name>.args.json, kept without the configuration's name and the run's
    directories): every recorded argument but the seed, none of them unknown to the trainer, and the options added after
    the runs at their defaults (the bimanual runs' also --target_rate_w, off in them). robomimic-supertrack's imagination
    noise is the 0 it writes out; the trainer's default, which a command line without --st_imag_noise gets, is 0.1."""
    import json
    import os

    rec = json.load(open(os.path.join(os.path.dirname(__file__), "data", "configs", f"{name}.args.json")))
    got = vars(parse("train_robomimic", ["--config", name, "--task", rec["task"]]))
    assert got["config"] == name and set(rec) <= set(got)
    bimanual = name.startswith("aloha-")
    if bimanual:  # (benchmarks/aloha_bimanual_tracking/run_formal.sh: --iterations 48000, the cap)
        assert (rec.pop("iterations"), got["iterations"]) == (48000, 12000)
    assert {k: v for k, v in got.items() if k in rec and k != "seed"} == {k: v for k, v in rec.items() if k != "seed"}
    added = set(got) - set(rec) - {"config", "log_dir", "data_dir", "motion_dir", "iterations"}  # options added after the runs: off here
    plain = vars(parse("train_robomimic", ["--task", rec["task"]]))
    later = {"st_no_imag_r", "rf_readout_hidden", "rf_readout_per_token", "grip", "shared_state"} | ({"target_rate_w"} if bimanual else set())
    assert added == later and all(got[k] == plain[k] for k in added)
    if name == "robomimic-supertrack":
        plain = vars(parse("train_robomimic", ["--algo", "supertrack", "--task", "lift"]))
        assert (got["st_imag_noise"], plain["st_imag_noise"]) == (0.0, 0.1)


@pytest.mark.parametrize("name", ["stick-supertrack", "stick-supermimic"])
def test_the_stick_insect_configurations_are_their_runs(name):
    """Each of the stick insect's configurations parses to the arguments a run of its results recorded (seed 13's,
    tests/data/configs/<name>.args.json, kept without the configuration's name, the run's directories and the options this
    code does not have, each of those off in the runs): every recorded argument but the seed, none of them unknown to the
    trainer, and the options added after the runs at their defaults."""
    import json
    import os

    rec = json.load(open(os.path.join(os.path.dirname(__file__), "data", "configs", f"{name}.args.json")))
    got = vars(parse("train_animal", ["--config", name]))
    assert got["config"] == name and set(rec) <= set(got)
    assert {k: v for k, v in got.items() if k in rec and k != "seed"} == {k: v for k, v in rec.items() if k != "seed"}
    added = set(got) - set(rec) - {"config", "log_dir", "data_dir", "motion_dir"}  # options added after the runs: off here
    plain = vars(parse("train_animal", ["--animal", "stick", "--clip_ids", "0"]))
    assert added == {"st_no_imag_r", "rf_readout_hidden", "rf_readout_per_token", "grip", "shared_state"} and all(got[k] == plain[k] for k in added)


# the HOI runs' options (benchmarks/hdmi_hoi/results.md), training seed 6's lines without the seed: each configuration's on truman
# and on the tasks with additions (configs.HOI_TASK_EXTRA)
HOI_RUNS = {
    ("hoi-supertrack", "truman"): (
        "--task truman --algo supertrack --st_fail_w 2 --st_contact_force --st_imag_noise 0.2 --priv_obs --st_ref_replay 0.4 "
        "--st_fail_instant --lr 4e-4 --iterations 9000 --ckpt_every 250 --no_sync --fused_adam --update_graphs --graph_early "
        "--collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt muon --wm_opt muon --pi_lr_mult 2 --lr_decay_by 1400 "
        "--lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 --horizon 64 --st_vel_terms --st_fail_run_long "
        "--st_fail_contact_soft --reset_frame0 0.2 --st_task_weights --wm_obj_rel_w 0.1 --sim_contact_manifold --sim_solid_props "
        "--st_task_penalties --st_contact_w 2"
    ),
    ("hoi-supertrack", "roll_ball-hand"): (
        "--task roll_ball-hand --algo supertrack --st_fail_w 2 --st_contact_force --st_imag_noise 0.2 --priv_obs --st_ref_replay 0.4 "
        "--st_fail_instant --lr 4e-4 --iterations 9000 --ckpt_every 250 --no_sync --fused_adam --update_graphs --graph_early "
        "--collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt muon --wm_opt muon --pi_lr_mult 2 --lr_decay_by 1400 "
        "--lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 --horizon 64 --st_vel_terms --st_fail_run_long "
        "--st_fail_contact_soft --reset_frame0 0.2 --st_task_weights --wm_obj_rel_w 0.1 --sim_contact_manifold --sim_solid_props "
        "--st_contact_all --st_task_penalties --st_contact_w 2"
    ),
    ("hoi-supertrack", "traverse_door"): (
        "--task traverse_door --algo supertrack --st_fail_w 2 --st_contact_force --st_imag_noise 0.2 --priv_obs --st_ref_replay 0.4 "
        "--st_fail_instant --lr 4e-4 --iterations 9000 --ckpt_every 250 --no_sync --fused_adam --update_graphs --graph_early "
        "--collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt muon --wm_opt muon --pi_lr_mult 2 --lr_decay_by 1400 "
        "--lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 --horizon 64 --st_vel_terms --st_fail_run_long "
        "--st_fail_contact_soft --reset_frame0 0.2 --st_task_weights --wm_obj_rel_w 0.1 --sim_contact_manifold --sim_solid_props "
        "--st_task_penalties --st_contact_w 2 --st_contact_lead 32 --st_obj_w 4 --st_obj_tail 64 --st_fail_contact_frc 5 "
        "--st_explore_shift 0.3 --st_explore_dir object"
    ),
    ("hoi-supermimic", "truman"): (
        "--task truman --algo supermimic --action_noise 0.3 --gamma 0.995 --priv_obs --iterations 9000 --ckpt_every 250 --no_sync "
        "--fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt muon --wm_opt "
        "muon --lr 4e-4 --pi_lr_mult 2 --lr_decay_by 1400 --lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 --horizon 64 "
        "--bptt_decay 0.95 --reset_frame0 0.2 --wm_obj_rel_w 0.1 --sim_contact_manifold"
    ),
    ("hoi-supermimic", "traverse_door"): (
        "--task traverse_door --algo supermimic --action_noise 0.3 --gamma 0.995 --priv_obs --iterations 9000 --ckpt_every 250 --no_sync "
        "--fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt muon --wm_opt "
        "muon --lr 4e-4 --pi_lr_mult 2 --lr_decay_by 1400 --lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 --horizon 64 "
        "--bptt_decay 0.95 --reset_frame0 0.2 --wm_obj_rel_w 0.1 --sim_contact_manifold --rew_contact_w 8"
    ),
    ("hoi-supermimic", "topple_wood_board_and_cross"): (
        "--task topple_wood_board_and_cross --algo supermimic --action_noise 0.3 --gamma 0.995 --priv_obs --iterations 9000 --ckpt_every "
        "250 --no_sync --fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light --pi_ema 0.995 --pi_opt "
        "muon --wm_opt muon --lr 4e-4 --pi_lr_mult 2 --lr_decay_by 1400 --lr_decay_len 300 --fail_reset 0.3 --bin_fix --last_every_min 10 "
        "--horizon 64 --bptt_decay 0.95 --reset_frame0 0.2 --wm_obj_rel_w 0.1 --sim_contact_manifold --sim_solid_props"
    ),
}


@pytest.mark.parametrize("name, task", list(HOI_RUNS))
def test_the_hoi_configurations_are_their_runs(name, task):
    """hoi-supertrack and hoi-supermimic, with --task and the task's additions (configs.HOI_TASK_EXTRA), parse to the arguments of
    the HOI runs' lines (seed 6's, without the seed); a task without additions takes the configuration alone, and every task with
    additions is here."""
    extra = configs.HOI_TASK_EXTRA[name].get(task, "").split()
    got, want = vars(parse("train_hoi", ["--config", name, "--task", task, *extra])), vars(parse("train_hoi", HOI_RUNS[name, task].split()))
    assert got.pop("config") == name and want.pop("config") is None
    assert got == want
    assert set(configs.HOI_TASK_EXTRA[name]) <= {t for n, t in HOI_RUNS if n == name}


# the parameters of the world models that these configurations build, which docs/world_models.md gives in millions, and those of the two defaults
NETWORK_SIZES = {
    "lafan1-supertrack-accurate": 2278435, "lafan1-supermimic-accurate": 2314310, "lafan1-supertrack-fast": 2278435, "lafan1-supermimic-fast": 2314310,
    "lafan1-supertrack-rf-accurate": 544007, "lafan1-supermimic-rf-accurate": 672242, "two-g1-supertrack": 2278435, "two-g1-supermimic": 2314310,
    "two-g1-supertrack-rf": 671339, "two-g1-supermimic-rf": 672242, "supertrack": 8751139, "supermimic": 8822854,
}  # fmt: skip
needs_g1 = pytest.mark.skipif(not os.path.isfile(g1.MJCF_PATH), reason="the Transformer reads the G1's model file (scripts/setup.sh)")


@pytest.mark.parametrize("name", [pytest.param(n, marks=needs_g1 if "-rf" in n else []) for n in NETWORK_SIZES])
def test_the_networks_sizes(name):
    import argparse

    from ndm_gym.algos import ALGOS, blinkmimic, xmimic
    from ndm_gym.train import add_speed_args, add_train_args

    p = argparse.ArgumentParser()
    for add in (add_train_args, add_speed_args, blinkmimic.add_blinkmimic_args, xmimic.add_xmimic_args, configs.add_config_arg):
        add(p)
    argv = ["--config" if "-" in name else "--algo", name]
    args = p.parse_args(blinkmimic.expand_preset(configs.expand(argv, "train")))
    assert sum(x.numel() for x in ALGOS[args.algo].world_model_cls(vars(args)).parameters()) == NETWORK_SIZES[name]
