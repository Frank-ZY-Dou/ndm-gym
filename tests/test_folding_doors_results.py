"""The folding doors' results page shows the numbers of its CSV files, and the CSV files agree with each other."""

import csv
import math
from pathlib import Path
import re

import mujoco
import pytest

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "benchmarks" / "folding_doors"
METHODS = {"supertrack": "SuperTrack", "supermimic": "SuperMimic"}
FIXTURES = {"drawer": "drawer", "door": "trifold"}
SETS = {"main set": "end", "second set": "mean"}
RULES = {"up to 10 s": False, "end at a failure": True}
MEASURES = {
    "opened, of 20": ("test_opened", "{:.0f}", 1),
    "both fingers on the handle, % of samples": ("test_contact_fraction", "{:.1f}", 100),
    "a finger left the handle, episodes of 20": ("test_lost_contact", "{:.0f}", 1),
    "tracking RMSE of the opening, cm": ("test_rmse_cm", "{:.2f}", 1),
    "highest joint speed, share of the limit": ("test_joint_speed", "{:.2f}", 1),
    "hand or link beside the handle, episodes of 20": ("test_link_episodes", "{:.0f}", 1),
    "finger beside the handle, episodes of 20": ("test_finger_episodes", "{:.0f}", 1),
}
HEADS = {
    ("configuration", "result"),
    ("SuperTrack", "SuperMimic", "difference of the means"),
    ("training episodes", "SuperTrack", "SuperMimic"),
    ("fixture", "SuperTrack", "SuperMimic"),
    ("recorded velocity", "SuperTrack", "SuperMimic"),
    ("rate 0.00001", "rate 0.00003", "chosen"),
    ("demonstration", "online", "validation", "test"),
}
STARTS = {
    "online transitions until 18 of 20 open": ("transitions", "{:.0f}", 1),
    "validation conditions open at the start, of 20": ("opened_at_zero", "{:.0f}", 1),
}


def rows(name):
    with (FOLDER / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["velocity"], row["fixture"], row["imitation"] == "True", row["end_on_failure"] == "True", row["method"], int(row["seed"])


RUNS = {key(row): row for row in rows("online_runs.csv")}
PAGE = (FOLDER / "online.md").read_text(encoding="utf-8")
TASK = (ROOT / "docs" / "tasks" / "folding_doors.md").read_text(encoding="utf-8").split("## SuperTrack and SuperMimic on both fixtures\n")[1]


def tables(text):
    """Every table by the first cell of its head. An empty cell in the first column repeats the one above."""
    found = {}
    for block in re.findall(r"(?:^\|.*\n)+", text, flags=re.M):
        head, _, *lines = ([cell.strip() for cell in line.strip().split("|")[1:-1]] for line in block.splitlines())
        for above, line in zip(lines, lines[1:]):
            line[0] = line[0] or above[0]
        assert tuple(head[1:]) in HEADS and head[0] not in found
        found[head[0]] = lines
    return found


def seeds(velocity, fixture, imitation, ending, method):
    return [RUNS[velocity, fixture, imitation, ending, method, seed] for seed in (0, 1, 2)]


def counts(velocity, fixture, ending, method):
    """The transitions of the three runs without imitation. A run without the target lies above every number."""
    runs = seeds(velocity, fixture, False, ending, method)
    return [int(run["transitions"]) if run["reached"] == "True" else math.inf for run in runs]


def fewer(velocity, fixture, ending):
    """The two methods, the one with fewer transitions first, if all three of its runs lie below all three of the other."""
    a, b = (counts(velocity, fixture, ending, method) for method in METHODS)
    return ("SuperTrack", "SuperMimic") if max(a) < min(b) else ("SuperMimic", "SuperTrack") if max(b) < min(a) else None


CONDITIONS = [(v, f, ending) for v in SETS.values() for f in FIXTURES.values() for ending in (False, True)]


def test_every_run_line_follows_from_its_episodes_and_validations():
    episodes, checks = {}, {}
    for row in rows("online_test.csv"):
        episodes.setdefault(key(row), []).append(row)
    for row in rows("online_validation.csv"):
        checks.setdefault((key(row), float(row["actor_lr"])), []).append(row)
    assert len(RUNS) == 72 and set(episodes) == set(RUNS) and len(checks) == 72 + 32
    for name, run in RUNS.items():
        mine = episodes[name]
        assert [int(row["condition"]) for row in mine] == list(range(20))
        assert int(run["test_opened"]) == sum(row["success"] == "True" for row in mine)
        assert int(run["test_lost_contact"]) == sum(row["lost_grasp"] == "True" for row in mine)
        assert int(run["test_link_episodes"]) == sum(row["link_samples"] != "0" for row in mine)
        assert int(run["test_finger_episodes"]) == sum(row["finger_samples"] != "0" for row in mine)
        samples = sum(int(row["samples"]) for row in mine)
        assert int(run["test_transitions"]) == samples
        assert float(run["test_contact_fraction"]) == pytest.approx(sum(int(row["contact_samples"]) for row in mine) / samples, rel=1e-7)
        assert float(run["test_rmse_cm"]) == pytest.approx(sum(float(row["rmse_cm"]) for row in mine) / 20, rel=1e-7)
        assert float(run["test_joint_speed"]) == max(float(row["joint_speed"]) for row in mine)
        steps = checks[name, float(run["actor_lr"])]
        opened = [int(row["validation_opened"]) for row in steps]
        assert [int(row["transitions"]) for row in steps] == list(range(0, int(run["transitions"]) + 1, 5000))
        assert (opened[0], opened[-1]) == (int(run["opened_at_zero"]), int(run["validation_opened"]))
        assert max(opened[:-1], default=0) < 18 and (opened[-1] >= 18) == (run["reached"] == "True")
        assert run["reached"] == "True" or run["transitions"] == "100000"


@pytest.mark.parametrize("page", (PAGE, TASK), ids=("results", "task"))
def test_the_eight_conditions(page):
    lines = tables(page)["set · fixture · training episodes"]
    assert [line[0] for line in lines] == [f"{s} · {f} · {rule}" for s in ("main", "second") for f in FIXTURES for rule in RULES]
    for (_, *cells, last), (velocity, fixture, ending) in zip(lines, CONDITIONS, strict=True):
        means, missed = [], []
        for method, cell in zip(METHODS, cells, strict=True):
            runs = seeds(velocity, fixture, False, ending, method)
            shown = [f"{int(r['transitions']):,}" if r["reached"] == "True" else f">100,000&nbsp;({r['validation_opened']}/20)" for r in runs]
            mark = {"1e-05": " <sup>a</sup>", "3e-05": ""}[" ".join({r["actor_lr"] for r in runs})]
            assert cell == " / ".join(shown) + mark, (velocity, fixture, ending, method)
            means.append(sum(int(r["transitions"]) for r in runs) / 3)
            missed.append(any(r["reached"] == "False" for r in runs))
        gap = f"{abs(means[0] - means[1]):,.0f}"
        bound = missed == [False, True] and means[1] > means[0] or missed == [True, False] and means[0] > means[1]
        assert last == (gap if not any(missed) else f"at least {gap}" if bound else "open")


@pytest.mark.parametrize("name", SETS)
def test_the_last_policies(name):
    found, velocity, n = tables(PAGE), SETS[name], 0
    for title, fixture in FIXTURES.items():
        for measure, rule, *cells in found[f"{title}, without imitation, {name}"]:
            for method, cell in zip(METHODS, cells, strict=True):
                column, form, scale = MEASURES[measure]
                runs = seeds(velocity, fixture, False, RULES[rule], method)
                assert cell == " / ".join(form.format(scale * float(r[column])) for r in runs), (title, measure, rule, method)
                n += 1
    for measure, title, *cells in found[f"with imitation, {name}"]:
        for method, cell in zip(METHODS, cells, strict=True):
            column, form, scale = (STARTS | MEASURES)[measure]
            runs = seeds(velocity, FIXTURES[title], True, False, method)
            assert cell == " / ".join(form.format(scale * float(r[column])) for r in runs), (measure, title, method)
            n += 1
    assert n == 2 * (2 * 14 + 18)
    # the two sentences under the tables count policies: two rules and three seeds for each method on each fixture
    text = re.split(r"^## With the recorded velocity", PAGE, flags=re.M)[list(SETS).index(name)].replace("\n", " ")
    shown = re.search(r"beside the handle in (\d) of 6 last policies of SuperTrack and (\d) of 6 of SuperMimic, on the drawer in (\d) of 6 and "
                      r"(\d) of 6\. The hand or an arm link touches it in (\d+) of 12 and (\d+) of 12\.", text).groups()
    free = [r for r in RUNS.values() if r["velocity"] == velocity and r["imitation"] == "False"]
    touched = [(r["fixture"], r["method"]) for r in free if r["test_finger_episodes"] != "0"]
    finger = [touched.count((fixture, method)) for fixture in ("trifold", "drawer") for method in METHODS]
    link = [sum(r["test_link_episodes"] != "0" for r in free if r["method"] == m) for m in METHODS]
    assert len(free) == 24 and [int(n) for n in shown] == finger + link


def sentence(velocity, fixture):
    """The two methods beside each other, then each method with the one rule and with the other."""
    said = [fewer(velocity, fixture, ending) for ending in (False, True)]
    said = [None if pair is None else f"{pair[0]} needs fewer transitions than {pair[1]}" for pair in said]
    if said[0] == said[1]:
        text = f"{said[0]} with both rules." if said[0] else "The ranges of the two methods overlap with both rules."
    else:
        last = said[1].replace(" transitions", "") if None not in said else said[1] or "their ranges overlap"
        text = f"When every episode may last 10 s, {said[0] or 'their ranges overlap'}. When a failed episode ends, {last}."
    for method, name in METHODS.items():
        before, after = (counts(velocity, fixture, ending, method) for ending in (False, True))
        word = "fewer" if max(after) < min(before) else "more" if max(before) < min(after) else ""
        rest = f" {name} needs {word} transitions when a failed episode ends than when it goes on."
        text += rest if word else f" {name}: no clear change."
    return text


def test_the_sentences_follow_from_the_numbers():
    """Fewer and more are said only where all three runs of one side lie below all three of the other."""
    text = re.sub(r"\n +", " ", PAGE)
    for title, fixture in FIXTURES.items():
        main, second = (sentence(velocity, fixture) for velocity in SETS.values())
        assert main != second
        assert f"**{title.capitalize()}.** The two sets give different answers:\n\n- *Main set.* {main}\n- *Second set.* {second}\n" in text


def test_the_starts_the_goals_and_the_conclusion():
    zero = {arm: {int(r["opened_at_zero"]) for r in RUNS.values() if r["imitation"] == arm} for arm in ("True", "False")}
    text = PAGE.replace("\n ", "")
    assert zero["False"] == {0} and "Every run without imitation opens 0 of 20 before its first online transition." in text
    assert f"opens {min(zero['True'])} to {max(zero['True'])} of 20 there, so it ends at zero transitions." in text and min(zero["True"]) >= 18
    words = "none one two three four five six seven eight".split()
    pairs = {ending: [fewer(v, f, ending) for v, f, e in CONDITIONS if e == ending] for ending in (False, True)}
    long, short = (pair.count(("SuperTrack", "SuperMimic")) for pair in pairs.values())
    assert sum(pairs.values(), []).count(None) == 8 - long - short == 2
    for page in (PAGE, TASK):
        assert (f"Without it SuperTrack needs fewer online transitions than SuperMimic in {words[long]} of four cases when a training episode may "
                f"last 10 s, and in {words[short]} of four when a failed episode ends. In the other two cases their ranges overlap."
                ) in page.replace("\n", " ")
        both, *lines = tables(page)["goal"]
        assert both[1].startswith("SuperTrack or SuperMimic") and both[2] == "at least 18 of 20 validation conditions in all 24 runs"
        for (goal, configuration, result), (title, fixture) in zip(lines, FIXTURES.items(), strict=True):
            name, place, episodes, rate = configuration.split(", ")
            assert (place, episodes) == ("main set", "episodes up to 10&nbsp;s")
            groups = {(*c, m): sum(min(n, 1e9) for n in counts(*c, m)) for c in CONDITIONS if c[1] == fixture for m in METHODS}
            mine = ("end", fixture, False, name.lower())
            assert goal.startswith(f"open the {title} without imitation") and groups[mine] == min(groups.values())
            assert {f"actor rate {float(r['actor_lr']):.5f}" for r in seeds("end", fixture, False, False, name.lower())} == {rate}
            assert result == " / ".join(f"{n:,}" for n in counts(*mine)) + " transitions (three seeds, CPU)"


def test_the_tuning_tables_follow_from_the_validations():
    trials = {}
    for row in rows("online_validation.csv"):
        if row["seed"] == "3":
            trials[(*key(row)[:-1], float(row["actor_lr"]))] = row  # the last validation of each trial
    for name, velocity in SETS.items():
        lines = tables(PAGE)[f"seed 3, {name}: transitions, opened, RMSE"]
        assert [line[0] for line in lines] == [f"{f} · {m} · {rule}" for f in FIXTURES for m in METHODS.values() for rule in RULES]
        for title, *cells, chosen in lines:
            fixture, method, rule = title.split(" · ")
            pair = [trials[velocity, FIXTURES[fixture], False, RULES[rule], method.lower(), rate] for rate in (1e-5, 3e-5)]
            order = []
            for row, cell in zip(pair, cells, strict=True):
                opened = int(row["validation_opened"])
                assert opened >= 18 or row["transitions"] == "20000"
                shown = f"{int(row['transitions']):,}, {opened}/20, {float(row['validation_rmse_cm']):.2f} cm"
                assert cell == ("" if opened >= 18 else ">") + shown
                order.append((int(row["transitions"]) if opened >= 18 else math.inf, -opened, float(row["validation_rmse_cm"])))
            assert chosen == ("0.00003" if order[1] < order[0] else "0.00001")
            for imitation in (False,) if RULES[rule] else (False, True):
                runs = seeds(velocity, FIXTURES[fixture], imitation, RULES[rule], method.lower())
                assert {float(r["actor_lr"]) for r in runs} == {float(chosen)}


def test_the_recommended_settings():
    """Each method's fewest transitions on each fixture, over both sets and both rules, with the options that give them."""
    text = (ROOT / "docs" / "settings.md").read_text(encoding="utf-8")
    for title, fixture in FIXTURES.items():
        (line,) = re.findall(rf"^\|.*\| fewest online transitions, {title} \| (.*) \|$", text, flags=re.M)
        for method, cell in zip(METHODS, line.split(" | "), strict=True):
            options, shown = re.fullmatch(r"`(.*)`: ([\d,/ ]+) .*", cell).groups()
            mine = ("mean" if "--velocity mean" in options else "end", fixture, "--end-on-failure" in options)
            assert options.split()[:2] == ["--fixtures", fixture]
            assert shown.removesuffix(" transitions") == " / ".join(f"{n:,}" for n in counts(*mine, method))
            assert "0.00003" in cell and {float(r["actor_lr"]) for r in seeds(*mine[:2], False, mine[2], method)} == {3e-5}
            assert sum(counts(*mine, method)) == min(sum(counts(*c, method)) for c in CONDITIONS if c[1] == fixture)


def test_the_rates_that_change_with_the_rule():
    rates = {(*c, m): {float(r["actor_lr"]) for r in seeds(c[0], c[1], False, c[2], m)} for c in CONDITIONS for m in METHODS}
    changed = {(v, f, m) for (v, f, ending, m), rate in rates.items() if ending and rate != rates[v, f, False, m]}
    assert changed == {("end", "drawer", "supermimic"), ("mean", "drawer", "supermimic"), ("mean", "trifold", "supertrack")}
    assert all(rates[v, f, False, m] == {1e-5} and rates[v, f, True, m] == {3e-5} for v, f, m in changed)
    assert ("Where a failed episode ends, it is 0.00003 for both methods on both fixtures in both sets. Where every episode may last 10 s, it is "
            "0.00001 in three cases (<sup>a</sup>): SuperMimic on the drawer in both sets and SuperTrack on the door in the second set."
            ) in PAGE.replace("\n", " ")
    assert all(rate == {3e-5} for (*_, ending, _), rate in rates.items() if ending)


def test_the_offline_pilot_and_the_counts():
    found, pilot = tables(PAGE), {}
    for row in rows("velocity_pilot.csv"):
        pilot.setdefault((row["velocity"], row["fixture"], row["method"], int(row["seed"])), []).append(float(row["rmse_cm"]))
    assert len(pilot) == 24 and {len(errors) for errors in pilot.values()} == {3}  # three settings of the rail
    pilot = {name: sum(errors) / 3 for name, errors in pilot.items()}
    names, smaller = {"at the step's end": "end", "the step's mean": "mean"}, dict.fromkeys(METHODS, 0)
    lines = found["offline pilot, tracking RMSE in cm, seeds 0 / 1 / 2"]
    for fixture, velocity, *cells in lines:
        for method, cell in zip(METHODS, cells, strict=True):
            errors = [pilot[names[velocity], FIXTURES[fixture], method, seed] for seed in (0, 1, 2)]
            assert cell == " / ".join(f"{error:.3f}" for error in errors)
            if names[velocity] == "mean":
                smaller[method] += sum(e < pilot["end", FIXTURES[fixture], method, s] for s, e in enumerate(errors))
    assert len(lines) == 4 and smaller == {"supertrack": 5, "supermimic": 1}
    for (method, *cells), name in zip(found["transitions, all 36 runs"], METHODS, strict=True):
        mine = [run for run in RUNS.values() if run["method"] == name]
        columns = ("demo_transitions", "transitions", "validation_transitions", "test_transitions")
        assert method.lower() == name and len(mine) == 36
        assert cells == [f"{sum(int(run[column]) for run in mine):,}" for column in columns]


def test_the_stops_are_mujocos_default_limits():
    for name, line, joint, span in (("drawer.xml", 9, "slide", (0, 0.2)), ("trifold.xml", 8, "pivot", (0, 1.11701072))):
        assert f"({name}#L{line})" in PAGE and f'<joint name="{joint}"' in (FOLDER / name).read_text(encoding="utf-8").splitlines()[line - 1]
        limit = mujoco.MjModel.from_xml_path(str(FOLDER / name)).joint(joint)
        assert limit.limited[0] and tuple(limit.range) == pytest.approx(span)
        assert tuple(limit.solref) == (0.02, 1) and tuple(limit.solimp) == (0.9, 0.95, 0.001, 0.5, 2)
