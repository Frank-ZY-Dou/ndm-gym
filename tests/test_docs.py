"""The README and the documentation's pages, without MkDocs: the front page stays short and its tables narrow, a value is bold only
where the runs separate, every link leads to a file and a heading that exist, the addresses of the README's former sections still
work, the commands name options, modules and files the repository has, and the front page's numbers stand on the pages it links.
Also docs/hooks.py's ``{{ readme "Title" }}``, with which a page carries a section of the README."""

import ast
import functools
import glob
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys

import pytest

from ndm_gym import configs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
URL = "https://github.com/Frank-ZY-Dou/ndm-gym"
RAW = "https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/"
PAGES = ["README.md"] + sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(DOCS, "**", "*.md"), recursive=True))

spec = importlib.util.spec_from_file_location("docs_hooks", os.path.join(DOCS, "hooks.py"))
hooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hooks)

# the README's sections as other pages and posts link them (README.md#...): each stays an anchor of the front page
FORMER = """
gallery -speed speedup-tables -leaderboard -recommended-settings -news -features -installation -getting-started drawer-and-folding-door-checks
pmm-real-time-locomotion -results lafan1-motion-tracking training-speed two-g1s-one-two-person-clip muscle-actuated-character
hand-object-tracking quadrotor-trajectory-tracking adroit-door-tracking adroit-pen-hammer-and-relocate-tracking wuji-hand-piano-playing
quadruped-motion-tracking manipulation-demonstration-tracking bimanual-demonstration-tracking animal-motion-tracking humanoid-motion-tracking-on-mujoco-warp-h1
blinkmimics-options human-object-interaction-hdmis-tasks ndms-as-simulators-hdmis-scenes ndms-beside-steel-the-g1 ndms-in-robokits-planner
ndms-in-mbrl-libs-planner multiphysics-ipc-libuipc key-findings -ablations -drift-over-long-rollouts
-do-learned-simulators-rank-policies-like-the-physics -rigidformer-or-mlp -transformer-or-mlp -documentation -development -contributors -papers-and-repositories -citation
-license-and-acknowledgments
""".split()


def read(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as f:
        return f.read()


@functools.cache
def tracked():
    """The repository's files, those of a sparse checkout included."""
    r = subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True)
    return frozenset(r.stdout.split("\n")) if r.returncode == 0 else frozenset()


def exists(path):
    return os.path.exists(os.path.join(REPO, path)) or path in tracked()


def without_code(text):
    return re.sub(r"^(```|~~~).*?^\1\s*$", "", text, flags=re.M | re.S)


def visible(cell):
    """A cell's words as the page shows them; a place to break inside a word (a zero-width space, a soft hyphen) is not shown."""
    cell = re.sub(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", cell)))
    return re.sub(r"\*\*|(?<!\w)\*|\*(?!\w)|`|&#8203;|&shy;", "", cell).replace("&nbsp;", " ").strip()


def tables(text):
    """Every Markdown table: its rows, each a list of cells."""
    rows, out = [], []
    for line in without_code(text).split("\n") + [""]:
        if line.startswith("|"):
            rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))] if line.strip() != "|" else [])
        elif rows:
            out.append(rows)
            rows = []
    return out


def anchors(text):
    """What ``#...`` finds on a page: its headings as GitHub names them, and its ``<a name>``."""
    out, seen = set(re.findall(r'<a (?:name|id)="([^"]+)"', text)), {}
    for title in re.findall(r"^#{1,6} (.+)$", without_code(text), re.M):
        name = re.sub(r"[^\w\- ]", "", visible(title).lower()).replace(" ", "-")
        out.add(name + (f"-{seen[name]}" if name in seen else ""))
        seen[name] = seen.get(name, 0) + 1
    return out


def test_the_front_page_is_short():
    text = read("README.md")
    shown = re.sub(r"<details>.*?</details>", "", text, flags=re.S)  # the credits, the papers and the licenses are folded
    assert len(shown.split("\n")) <= 400 and len(shown.encode()) <= 36_000


def test_the_front_page_has_narrow_tables():
    for rows in tables(read("README.md")):
        assert max(map(len, rows)) <= 4, rows[0]
        for row in rows:
            assert all(len(visible(line)) <= 80 for c in row for line in c.split("<br>")), row


# the width of a letter in hundredths of the type's size: Noto Sans, one of the faces GitHub's pages ask for
LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;'()-/%+×±–†"
REGULAR = """56 62 48 62 56 34 62 62 26 26 53 26 94 62 60 62 62 41 48 36 62 51 79 53 51 47 64 65 63 73 56 52 73 74 34 27 62 52 91 76 78 60 78 62 55 56
73 60 93 59 57 57 57 57 57 57 57 57 57 57 57 57 27 27 27 27 22 30 30 32 37 83 57 57 57 50 51"""
BOLD = """60 63 51 63 59 39 63 66 30 30 62 30 98 66 62 63 63 45 50 43 66 57 86 58 57 49 69 67 64 74 56 55 72 76 39 33 66 56 94 81 80 63 80 66 55 58
76 65 97 67 62 58 57 57 57 57 57 57 57 57 57 57 28 28 28 28 27 34 34 32 41 90 57 57 57 50 52"""


def least_width(cell, bold=False):
    """The px a cell needs: its longest word. A line may break at a space, after a hyphen, at <br>, at a zero-width space
    (&#8203;) and at a soft hyphen (&shy;), which shows as a hyphen there; <sub> is 12 px, the rest 16. GitHub removes <wbr>
    from a page, so it is no place to break."""
    cell, least = re.sub(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)", r"\1", cell), 0
    for k, part in enumerate(re.split(r"<sub>(.*?)</sub>", cell)):
        width = dict(zip(LETTERS + "\u00a0", map(int, (BOLD if bold or "**" in part else REGULAR).split() + ["26"])))
        part = re.sub(r"\*\*|<[^>]+>", "", re.sub(r"<br\s*/?>|&#8203;", " ", part)).replace("&shy;", "-").replace("&nbsp;", "\u00a0")
        for word in re.split(r"[ \n]+|(?<=-)", part):
            least = max(least, sum(width.get(c, 60) for c in word) * (12 if k % 2 else 16) / 100)
    return least


def test_the_front_page_fits_a_phone():
    """GitHub leaves a table 294 px on a screen of 360 px, and lets a wider one scroll sideways. A cell's padding is 26 px, a line 1 px."""
    assert round(least_width("**[pose error](a.md)**, mm&nbsp;↓<br><sub>± 0.003</sub>")) == 45
    # a head in bold small type: "Super" 288 and "Mimic" 303 hundredths of 12 px; the two in one piece 591
    assert round(least_width("<sub>Super&#8203;Mimic</sub>", bold=True), 2) == 36.36
    assert round(least_width("<sub>Super<wbr>Mimic</sub>", bold=True), 2) == round(least_width("<sub>SuperMimic</sub>", bold=True), 2) == 70.92
    # a soft hyphen: "applic" 280 and the hyphen 32 before the break, "able" 200 after it; without it the word is 480
    assert round(least_width("<sub>not applic&shy;able</sub>"), 2) == 37.44 and round(least_width("<sub>not applicable</sub>"), 2) == 57.6
    assert visible("<sub>Super&#8203;Track</sub>") == "SuperTrack" and visible("[Two Pandas, Trans&shy;port](a.md) †") == "Two Pandas, Transport †"
    assert "<wbr>" not in read("README.md")
    for rows in tables(read("README.md")):
        columns = [max(least_width(row[k], bold=row is rows[0]) for row in rows[:1] + rows[2:]) for k in range(len(rows[0]))]
        assert sum(columns) + 27 * len(columns) + 1 < 295, (rows[0], columns)


def test_the_front_page_commands_fit_a_desktop():
    """On a desktop of 1440 px GitHub shows a code block 794 px wide, with 16 px of padding on each side and letters of 8.16 px
    (type of 13.6 px in a face 0.6 em wide): 93 characters of a line. A longer line is cut there and scrolls sideways."""
    assert int((794 - 2 * 16) / (0.6 * 13.6)) == 93
    blocks = re.findall(r"^```[^\n]*\n(.*?)^```\s*$", read("README.md"), re.M | re.S)
    install, example, train, citation = blocks
    assert install.startswith("python -m pip install ") and install in read("docs/installation.md")
    assert example.startswith("import ndm_gym\n") and "ndm_gym.make_world_model(" in example
    ast.parse(example)
    assert install in read("docs/index.md") and example in read("docs/index.md")
    assert "ndm-train" in train and "ndm-eval" in train and citation.startswith("@")
    assert max(len(line) for block in blocks for line in block.split("\n")) <= 93


def test_the_front_page_is_neutral():
    assert not re.search(r"\bvs\b|\bversus\b|\bPPO\b", without_code(read("README.md")))


RULE = "**Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap."
RULE_OF_SEVERAL = "**Bold**: the best value, where its range (mean ± standard deviation) overlaps no other."
SPREAD = re.compile(r"^(-?[\d.]+) ± ([\d.]+)(?: ?(?:mm|%|°))?$")
PAIRS = [
    ("SuperTrack", "SuperMimic"),
    ("Transformer", "MLP"),
    ("MLP", "Transformer"),
    ("SuperTrack, MLP", "SuperTrack-RF"),
    ("SuperMimic, MLP", "SuperMimic-RF"),
]
MORE_IS_BETTER = re.compile(r"\breturn|\bsuccess|\bgoals reached|\bopen", re.I)
LESS_IS_BETTER = re.compile(r"error|MPJPE|failed|end early|ended|minutes|\btime\b|angle", re.I)


def more_is_better(row, group, head):
    """Whether more is better in a row: its own words say so, else its group's, else the table's head; None where none of them does."""
    values = [k for k, c in enumerate(row) if SPREAD.match(visible(c))]
    for name in (" ".join(c for k, c in enumerate(row) if k not in values), group, " ".join(head)):
        more = "↑" in name if ("↑" in name) != ("↓" in name) else bool(MORE_IS_BETTER.search(name))
        if ("↑" in name) != ("↓" in name) or more != bool(LESS_IS_BETTER.search(name)):
            return more
    return None


def compared(page):
    """Every pair of results in a row of the page's tables: (row, column of the first, of the second, whether more is better)."""
    for rows in tables(read(page)):
        head, group = [visible(c) for c in rows[0]], ""
        pairs = [(head.index(a), head.index(b)) for a, b in PAIRS if head.count(a) == 1 and head.count(b) == 1]
        for row in rows[2:]:
            if not any(row[1:]):
                group = row[0]
                continue
            for i, j in pairs:
                yield row, i, j, more_is_better(row, group, head)


@pytest.mark.parametrize("page", [p for p in PAGES if p != "docs/algorithms.md"])  # there the bold is on names
def test_bold_where_the_ranges_do_not_overlap(page):
    """One rule on every page: of two results the better mean is bold where mean ± spread do not overlap, and nothing else is. The page
    says so."""
    checked = marked = 0
    for row, i, j, more in compared(page):
        left, right = SPREAD.match(visible(row[i])), SPREAD.match(visible(row[j]))
        bold = [("**" in row[i]), ("**" in row[j])]
        marked += any(bold)
        if not (left and right):
            assert bold == [False, False], row
            continue
        (x, dx), (y, dy) = ((float(m.group(1)), float(m.group(2))) for m in (left, right))
        assert more is not None, row
        apart = x + dx < y - dy or y + dy < x - dx
        first = (x > y) == more
        assert bold == [apart and first, apart and not first], row
        checked += 1
    assert checked >= {"README.md": 25, "docs/leaderboard.md": 40, "docs/rigidformer_and_mlp.md": 20, "docs/tasks/lafan1.md": 24}.get(page, 0)
    if marked:
        text = " ".join(read(page).split())
        assert RULE in text or RULE_OF_SEVERAL in text, page


@pytest.mark.parametrize("page, rows", [("README.md", 8), ("docs/tasks/lafan1.md", 4), ("benchmarks/g1_lafan1_tracking/results.md", 4)])
def test_bold_beside_rwm(page, rows):
    """Where RWM stands beside the two algorithms, a row's best mean is bold if its range overlaps no other, and nothing else is. The page
    says so. RWM's return after 3 h never stands without that of the runs trained on."""
    text, checked = " ".join(read(page).split()), 0
    for head, *body in tables(read(page)):
        group = ""
        for row in body[1:] if "RWM" in map(visible, head) else []:
            group = group if any(row[1:]) else row[0]
            found = {k: tuple(map(float, SPREAD.match(visible(c)).groups())) for k, c in enumerate(row) if SPREAD.match(visible(c))}
            if len(found) < 2:
                assert "**" not in "".join(row[1:]), row
                continue
            more = more_is_better(row, group, head)
            assert more is not None, row
            best = (max if more else min)(found, key=lambda k: found[k][0])
            alone = all(abs(m - found[best][0]) > d + found[best][1] for k, (m, d) in found.items() if k != best)
            assert ["**" in c for c in row[1:]] == [alone and k == best for k in range(1, len(row))], row
            checked += 1
    assert checked >= rows and RULE_OF_SEVERAL in text
    assert "0.578 ± 0.001" in text.replace("<br><sub>", " ") and "0.607 ± 0.007" in text and "7.7 ± 0.5 h" in text


def test_bold_of_the_pairs_without_a_printed_spread():
    """docs/libuipc.md's cells ``MLP / Transformer`` are means; the ranges come from every seed's numbers on docs/libuipc_seeds.md."""
    seeds, scene, frames = {}, None, None
    for line in read("docs/libuipc_seeds.md").split("\n"):
        scene = line[3:].split(" (")[0].lower() if line.startswith("## ") else scene
        frames = int(re.search(r"\d+", line).group()) if line.startswith("Test error at") else None if line.startswith("## ") else frames
        cells = [c.strip() for c in line.strip("|").split("|")]
        if frames and line.startswith("|") and re.match(r"equal|\d+ s", cells[0]):
            seeds[scene, frames, cells[0]] = [[float(v) if v != "none yet" else None for v in c.split(" / ")] for c in cells[1:]]
    checked = 0
    text = read("docs/libuipc.md")
    for part, reading in (("### Equal steps", "equal steps"), ("### Equal training time", "equal training time")):
        rows = tables(text[text.index(part) :])[0]
        for row in rows[2:]:
            for head, cell in zip(rows[0][2:], row[2:]):
                pairs = [p for p in seeds[row[0], int(head.split()[0]), reading] if None not in p]
                mean = [sum(p[k] for p in pairs) / len(pairs) for k in (0, 1)]
                std = [(sum((p[k] - mean[k]) ** 2 for p in pairs) / (len(pairs) - 1)) ** 0.5 for k in (0, 1)]
                low = [mean[0] + std[0] < mean[1] - std[1], mean[1] + std[1] < mean[0] - std[0]]
                m = re.match(r"(\**)([\d.]+)\** / (\**)([\d.]+)", cell)
                assert [abs(float(m.group(2)) - mean[0]) < 0.02, abs(float(m.group(4)) - mean[1]) < 0.02] == [True, True], (row, head)
                assert [bool(m.group(1)), bool(m.group(3))] == low, (row, head, mean, std)
                checked += 1
    assert checked == 30


@pytest.mark.parametrize("page", PAGES)
def test_links_lead_somewhere(page):
    text = without_code(read(page))
    text = re.sub(r"`[^`\n]*`", "", text)
    for url in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
        for site in (RAW, f"{URL}/blob/main/", f"{URL}/tree/main/"):
            if url.startswith(site):
                assert exists(url[len(site) :].partition("#")[0]), url
        if re.match(r"[a-z]+:", url):
            continue
        path, _, anchor = url.partition("#")
        target = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
        assert exists(target), url
        if anchor and target.endswith(".md"):
            assert anchor in anchors(read(target)), url


def test_former_sections_keep_their_addresses():
    assert not set(FORMER) - anchors(read("README.md"))


ELSEWHERE = {"scripts/setup_env.sh", "scripts/download_lafan1.sh"}  # NablaMimic's and NablaPO's own, run in their checkouts


@pytest.mark.parametrize("page", PAGES)
def test_commands_name_what_the_repository_has(page):
    """Named configurations, modules and scripts in the code blocks."""
    names = {n for group in configs.CONFIGS.values() for n in group}
    for block in re.findall(r"^```(?:bash|sh|console)?\n(.*?)^```", read(page), re.M | re.S):
        for name in re.findall(r"--config ([\w-]+)", block):
            assert name in names or name == "list", name
        for module in re.findall(r"python3? -m (ndm_gym[\w.]*)", block):
            path = module.replace(".", "/")
            assert exists(path + ".py") or exists(path + "/__main__.py"), module
        for path in re.findall(r"(?<![\w/.-])((?:tools|scripts|benchmarks)/[\w./-]+\.(?:py|sh))\b", block):
            assert exists(path) or path in ELSEWHERE, path


def test_front_page_numbers_stand_on_the_linked_pages():
    """Every number in a section's tables is on one of the pages the section links, there perhaps with more digits; a number's unit may
    stand in the row's name."""
    text = read("README.md")
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    checked = 0
    for title, body in zip(parts[1::2], parts[2::2]):
        linked = " ".join(read(p) for p in sorted(set(re.findall(r"\]\(((?:docs|benchmarks)/[^)#\s]+\.md)", body))) if exists(p))
        have = set(re.findall(r"\d[\d,]*(?:\.\d+)?", visible(linked)))
        for rows in tables(body):
            numeric = [k for k, c in enumerate(rows[1]) if c.endswith(":")]
            for row in rows[2:]:
                for number in re.findall(r"\d[\d,]*(?:\.\d+)?", " ".join(visible(row[k]) for k in numeric)):
                    digits = len(number.partition(".")[2])
                    longer = (h for h in have if len(h.partition(".")[2]) > digits)
                    assert number in have or any(f"{float(h.replace(',', '')):.{digits}f}" == number for h in longer), (title, row, number)
                    checked += 1
    assert checked > 60


def test_partner_dance_iteration_times():
    """Each training run contributes one median. The six runs cover two dances and three seeds."""
    expected = []
    for version in ("neither", "state", "grip", "hold"):
        row = []
        for algo in ("st", "sm"):
            ms = []
            for dance in (1995, 2255):
                for seed in (6, 7, 8):
                    run = f"{algo}_{version}_{dance}_s{seed}"
                    train = json.loads(read(f"benchmarks/g1_partner_dance/a100_runs/results/{run}/train.json"))
                    assert train["gpu"] == "NVIDIA A100-SXM4-80GB" and not train["diverged"]
                    ms.append(train["ms_per_iteration"])
            row.append(f"{statistics.mean(ms):.1f} ± {statistics.stdev(ms):.1f} ms")
        expected.append(row)
    for page in ("README.md", "docs/speed.md"):
        (rows,) = [r for r in tables(read(page)) if visible(r[0][0]) == "G1 partner dance"]
        assert [visible(c) for c in rows[0][1:]] == ["SuperTrack", "SuperMimic"]
        assert [r[0] for r in rows[2:]] == ["Neither", "Shared state", "Grip", "Shared state and grip"]
        assert [r[1:] for r in rows[2:]] == expected


def test_the_g1s_speedups_are_the_same_everywhere():
    """SuperTrack's, SuperMimic's and RWM's numbers against Steel: the README's table, and every other place that quotes them. The first
    measurement, in benchmarks/steel/results.md, keeps its own numbers, and so do the news."""

    def row(page, start):
        found = [row for rows in tables(read(page)) for row in rows if visible(row[0]).startswith(start)]
        assert len(found) == 1, (page, start)
        return [visible(c).rstrip("×† ") for c in found[0][1:]]

    st, sm, rwm = row("README.md", "G1 on LAFAN1 motions")
    assert all(re.fullmatch(r"\d+\.\d", x) for x in (st, sm, rwm))
    more = row("docs/speed.md", "G1, LAFAN1 windows")
    assert more[:2] == [st, sm] and f"{float(more[2]):.1f}" == rwm
    places = {
        "README.md": [f"models step a G1 {st} and {sm} times faster than [Steel]"],
        "docs/speed.md": [f"step {st}x and {sm}x faster than Steel", f"({st}x, {sm}x)", f"{st}x and {sm}x Steel's fastest setting",
                          f"It is {more[2]} times faster than Steel"],
        "docs/tasks/lafan1_steel.md": [f"| {st}x and {sm}x Steel |", f": {st}x and {sm}x Steel."],
        "benchmarks/steel/results.md": [f": {st}x and {sm}x Steel's"],
        "benchmarks/ndm_speed/results.md": [f"SuperTrack's model is {st} times faster, SuperMimic's {sm} and RWM's {more[2]}."],
    }  # fmt: skip
    for page, quoted in places.items():
        one = " ".join(read(page).split())
        assert [one.count(q) for q in quoted] == [1] * len(quoted), (page, quoted)
    chart = re.findall(r'"G1, LAFAN1 windows\\n[a-z -]+ model", ([\d.]+), "vs Steel', read("tools/make_speedup_chart.py"))
    assert chart == [st, sm]
    ms, pose = row("docs/speed.md", "ms per step"), row("docs/speed.md", "times faster than Steel")
    assert pose[0] == more[2]
    note = re.search(r"the step takes ([\d.]+) ms \(([\d.]+) times faster than Steel\)", " ".join(read("README.md").split()))
    assert note.group(1) == f"{float(ms[1].split()[0]):.2f}" and note.group(2) == f"{float(pose[1]):.1f}"


def test_two_g1s_and_hdmis_scenes_are_the_same_everywhere():
    """How many times faster than the simulator: SuperTrack's MLP, SuperMimic's, then their Transformers. One measurement's record, and
    every place that quotes it."""
    want = {
        "two G1s": ["74.5", "71.8", "16.5", "16.5"],
        "move_suitcase": ["29.5", "30.0", "6.4", "6.4"],
        "open_door-feet": ["24.4", "24.3", "5.0", "5.0"],
        "truman": ["29.1", "29.6", "6.3", "6.3"],
        "median": ["29.1", "29.6", "6.3", "6.3"],
    }

    def table(page, head):
        (rows,) = [t for t in tables(read(page)) if visible(t[0][0]) == head]
        return [[visible(c) for c in row] for row in rows[2:]]

    def row(page, start):
        (cells,) = [r for t in tables(read(page)) for r in t if visible(r[0]).startswith(start)]
        return [visible(c).rstrip("×† ") for c in cells[1:3]]

    *scenes, median = table("benchmarks/ndm_speed/results.md", "scene")
    rates = {}
    for scene, simulator, *cells in scenes:
        made, times = zip(*(re.fullmatch(r"([\d.]+) \(([\d.]+)x\)", c).groups() for c in cells))
        assert list(times) == want[scene]
        assert all(abs(float(m) / float(simulator) / float(x) - 1) < 0.015 for m, x in zip(made, times)), scene  # three rounded numbers
        rates[scene] = [simulator, *made]
    assert list(rates) == list(want)[:4] and [c.partition("x")[0] for c in median[2:]] == want["median"]
    spans = ["{:.1f} to {:.1f}".format(*(f(float(want[s][k]) for s in list(want)[1:4]) for f in (min, max))) for k in range(4)]
    assert [c.partition("(")[2].rstrip(")") for c in median[2:]] == spans

    for page in ("README.md", "docs/speed.md"):  # both rows carry the mark of a speed not yet optimized
        assert row(page, "G1 boxing † MuJoCo Warp") == want["two G1s"][:2], page
    assert row("README.md", "G1 with an object, HDMI's scenes †") == row("docs/speed.md", "HDMI's scenes †") == want["median"][:2]
    pair = table("docs/tasks/two_g1s.md", "million robot-steps/s ↑")
    assert [r[1:] for r in pair if r[1]] == [rates["two G1s"][1:3], rates["two G1s"][3:], want["two G1s"][:2], want["two G1s"][2:]]
    hoi = [r[1:] for r in table("docs/tasks/hoi.md", "times faster than the simulator ↑") if r[1]]
    assert hoi == [want[s][k : k + 2] for k in (0, 2) for s in list(want)[1:]]
    both = [r[1:] for r in table("docs/rigidformer_and_mlp.md", "scene")]
    assert both == [[r[3 + k], r[1 + k], r[0]] for r in rates.values() for k in (0, 1)]
    chart = re.findall(r'"(HDMI\'s scenes|G1 boxing)\\n[a-z -]+ model", ([\d.]+), "vs Isaac Lab', read("tools/make_speedup_chart.py"))
    shown = [("HDMI's scenes", "median", 0), ("G1 boxing", "two G1s", 0), ("HDMI's scenes", "median", 2), ("G1 boxing", "two G1s", 2)]
    assert chart == [(name, x) for name, key, k in shown for x in want[key][k : k + 2]]
    front, speed = (" ".join(read(page).split()) for page in ("README.md", "docs/speed.md"))
    assert "16.5 times faster than the simulator's for two G1s and 6.3 times for HDMI's scenes, the same for both algorithms" in front
    assert f"from {spans[0]} (SuperTrack) and from {spans[1]} (SuperMimic)" in speed and "29.1x and 29.6x Isaac Lab with MuJoCo Warp" in speed


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="speed_pair.py and speed_hoi.py import Isaac Lab's packages")
def test_the_commands_of_two_g1s_and_hdmis_scenes(monkeypatch):
    """The results page's commands, run by bash with a function in python's place that prints what it is given: one for every number of the
    section, read by the programs' own parsers, with the counts, the networks, the paths and the contact setting that the section names."""
    from ndm_gym.wmbench import speed_hoi, speed_pair

    text = read("benchmarks/ndm_speed/results.md")
    block = re.search(r"^```bash\n(.*?)^```", text[text.index("\n## Both algorithms beside the simulator\n") :], re.M | re.S).group(1)
    given = subprocess.run(["bash", "-euc", 'python() { printf "%s\\n" "$@" ""; }\n' + block], capture_output=True, text=True, check=True).stdout
    got = []
    for module, words in ((run[1], run[2:]) for run in map(str.splitlines, given.rstrip("\n").split("\n\n"))):
        monkeypatch.setattr(sys, "argv", [module, *words])
        a = {"ndm_gym.wmbench.speed_pair": speed_pair, "ndm_gym.wmbench.speed_hoi": speed_hoi}[module].parse_args()
        assert (a.num_envs, a.warmup, a.warm_seconds, a.steps, a.repeats, a.amp) == (4096, 20, 1.0, 200, 3, "bf16"), words
        path = (a.compile, a.inference_copy, a.fused, a.rf_attention, a.rf_kernels)
        if module.endswith("pair"):
            assert (a.pair, a.single, a.replay, a.grad_horizon) == ("data/interhuman/interhuman_1566.npz", False, None, 0), words
            got.append(("two G1s", a.mode) if a.mode == "physics" else ("two G1s", a.wm_args, path))
        elif a.mode == "physics":
            got.append((a.task, a.mode, a.sim_contact_manifold))
        else:
            sizes = a.hidden if a.backbone == "mlp" else [a.rf_dim, a.rf_layers, a.rf_heads, a.rf_registers]
            got.append((a.task, a.kind, a.backbone, sizes, path))
    mlp = ("reduce-overhead", "bf16", True, "token", "none")  # a bf16 copy with the fused step; the attention is the Transformer's only
    transformer = ("reduce-overhead", "amp", True, "token", "whole")  # one kernel, from fp32 parameters
    want = [("two G1s", "physics"), ("two G1s", "--config two-g1-supertrack", mlp), ("two G1s", "--config two-g1-supermimic", mlp),
            ("two G1s", "--config two-g1-supertrack-rf", transformer), ("two G1s", "--config two-g1-supermimic-rf", transformer)]  # fmt: skip
    for task in ("move_suitcase", "open_door-feet", "truman"):
        want += [(task, "physics", True), (task, "physics", False)]
        for kind in ("accel", "increment"):
            want += [(task, kind, "mlp", [2048, 2048, 2048], mlp), (task, kind, "rigidformer", [128, 3, 4, 2], transformer)]
    assert sorted(map(str, got)) == sorted(map(str, want)) and len(got) == 23


def test_rwms_speed_on_four_more_tasks():
    """RWM's cells in the two speed tables follow from the times in docs/speed.md, and these from every process's time in the record."""

    def numbers(page):
        """Task by task, the numbers in each cell of the table on these four."""
        (rows,) = [t for t in tables(read(page)) if visible(t[0][1]) == "Adroit door"]
        return [[re.findall(r"\d+(?:\.\d+)?", visible(c)) for c in cells] for _, _, *cells in list(zip(*rows))[1:]]

    def cell(page, start):
        (row,) = [row for rows in tables(read(page)) for row in rows if len(row) == 4 and visible(row[0]).startswith(start)]
        return visible(row[3]).rstrip("×† ")

    def near(printed, x):  # x comes from numbers that are rounded themselves
        return abs(float(printed) - x) <= 0.5 * 10 ** -len(printed.partition(".")[2]) + 0.001 * x

    names, slower = [("Adroit hand, a door", "Adroit door"), ("Two Pandas", "Robomimic's Transport"), ("Stick insect", "Stick insect")], []
    names.append(("Racing drone", "Racing quadrotor"))
    for (front, docs), page, record in zip(names, numbers("docs/speed.md"), numbers("benchmarks/ndm_speed/results.md"), strict=True):
        _, (simulator,), step, (times,), (beside,), moved, (with_the_pose,), _ = page
        here, recorded = (sum(float(run[k]) for run in record[:2]) / 2 for k in (0, 1))
        for shown, three in (step, record[4]), (moved, record[5]):
            low, middle, high = sorted(three, key=float)
            assert shown == [middle, low, high], docs
        assert near(simulator, recorded) and near(times, float(simulator) / float(step[0])) and near(beside, here / float(step[0])), docs
        assert near(with_the_pose, float(simulator) / float(moved[0])), docs
        assert cell("docs/speed.md", docs) == times and cell("README.md", front) == f"{float(times):.{int(float(times) < 100)}f}", docs
        slower.append(float(with_the_pose))
    note = " ".join(read("README.md").split())
    assert f"a step is {slower[2]:.1f} times faster than the simulator's" in note and f"longer than the simulator's ({slower[3]:.2f}×)" in note


def test_pages_include_the_readme():
    title = "🤝 Contributors"
    assert hooks.README.findall(read("docs/index.md")) == [title]
    people = hooks.readme_section(title, REPO, DOCS, URL)
    assert not re.search(r'(src|href)="(?!https?://|#)', people)
    for path, _ in hooks.RELATIVE.findall(people):
        assert os.path.exists(os.path.join(DOCS, path)), path
    assert "avatars.githubusercontent.com" in people and '<details markdown="1">' in people and "<details>" not in people
    assert not re.search(r"<a name=[^>]*></a>\s*$", people)  # the next section's address is not taken along


def table_of(headings, *rows):
    """A table as Markdown renders it."""
    head = "".join(f"<th>{h}</th>\n" for h in headings)
    body = "".join("<tr>\n" + "".join(f"<td>{c}</td>\n" for c in r) + "</tr>\n" for r in rows)
    return f"<table>\n<thead>\n<tr>\n{head}</tr>\n</thead>\n<tbody>\n{body}</tbody>\n</table>"


def test_a_short_table_stays_a_table():
    """docs/hooks.py decides from a table's texts whether it stays a table on a narrow screen: at most four columns, text alone in its
    cells and, in a line of 45 characters of which every column takes 1.2 for its cells' sides, no part beyond the line and no cell
    over three lines. A character of bold type (a heading's, <strong>) counts 1.1, one of small type 0.92, one of a code chip 1.15.
    The numbers in the comments are worked by hand."""

    def kept(*table):
        return hooks.narrow_tables(table_of(*table)).startswith('<table data-narrow="table"')

    short = table_of(["task", "SuperTrack", "SuperMimic"], ["walk", "1.0", "2.0"])
    marked = short.replace("<table>", '<table data-narrow="table">')
    assert hooks.narrow_tables(short) == marked  # a table that is short as it stands is marked and nothing else
    assert hooks.narrow_tables(marked) == marked  # a marked table is not a Markdown table any more
    assert kept(list("abcd"), list("1234")) and not kept(list("abcde"), list("12345"))  # four columns, five

    # four columns leave 45 - 4 * 1.2 = 40.2 characters: four words of 10 letters fit, words of 10, 10, 10 and 11 do not (an entity is
    # one character). In the headings' bold type three words of 10 and one of 6 are 36 * 1.1 = 39.6 and fit, with one of 7 (40.7) not
    assert kept(list("abcd"), ["a" * 10, "b" * 10, "c" * 10, "&lt;" + "d" * 9])
    assert not kept(list("abcd"), ["a" * 10, "b" * 10, "c" * 10, "d" * 11])
    assert kept(["a" * 10, "b" * 10, "c" * 10, "d" * 6], list("1234"))
    assert not kept(["a" * 10, "b" * 10, "c" * 10, "d" * 7], list("1234"))
    # small type in a heading is bold too: beside words of 10, 10 and 9 letters (31.9) one of 8 small letters is 8 * 0.92 * 1.1 = 8.1
    # and fits, one of 9 (9.1) does not; in small type alone it would be 8.28 and fit
    assert kept(["a" * 10, "b" * 10, "c" * 9, "<sub>" + "d" * 8 + "</sub>"], list("1234"))
    assert not kept(["a" * 10, "b" * 10, "c" * 9, "<sub>" + "d" * 9 + "</sub>"], list("1234"))
    # two columns leave 42.6, and beside a first column of 1.1 (its heading, one bold letter) the second is 41.5 wide. It holds four
    # words of nine letters (39) in a line: twelve such words fill three lines, a thirteenth a fourth
    nine = "abcdefghi"
    assert kept(["a", "b"], ["x", " ".join([nine] * 12)])
    assert not kept(["a", "b"], ["x", " ".join([nine] * 13)])
    assert kept(["a", "b"], ["x", "1<br>2<br/>3"]) and not kept(["a", "b"], ["x", "1<br>2<br>3<br>4"])  # <br> ends a line
    # in bold type the four words are 4 * 9.9 + 3 = 42.6 wide and take two lines, also where the bold type begins lines before
    nines = " ".join([nine] * 4)
    assert kept(["a", "b"], ["x", f"<strong>1</strong><br>2<br>{nines}"])
    for bold in (f"1<br>2<br><strong>{nines}</strong>", f"1<br>2<br><b>{nines}</b>", f"<strong>1<br>2<br>{nines}</strong>"):
        assert not kept(["a", "b"], ["x", bold])
    # small type counts 0.92 a character: words of 10, 10, 10 and 11 letters are 41 * 0.92 + 3 = 40.7 wide in it and stay in one line
    # (a space at a line's ends does not count: with one more they would not), while in the table's type they are 44 wide and take
    # two; five words of nine letters are 5 * 8.28 + 4 = 45.4 wide in small type: two lines
    four, five = " ".join(["abcdefghij"] * 3 + ["abcdefghijk"]), " ".join([nine] * 5)
    assert kept(["a", "b"], ["x", f"1<br>2<br> <sub>{four}</sub> "])
    assert not kept(["a", "b"], ["x", f"1<br>2<br>{four}"])
    assert not kept(["a", "b"], ["x", f"1<br>2<br><sub>{five}</sub>"])
    # a code chip is one piece, each of its characters 1.15 and its two sides one character more: one of 35 characters takes
    # 35 * 1.15 + 1 = 41.25 of the second column's 41.5, one of 36 (42.4) does not fit; outside a chip the same words are free
    chip = " ".join(["abcd"] * 7) + "e"
    assert kept(["a", "b"], ["x", f"<code>{chip}</code>"]) and not kept(["a", "b"], ["x", f"<code>{chip}f</code>"])
    assert kept(["a", "b"], ["x", f"{chip}f"])
    # a heading's name of two words may break inside where the table needs it: beside two words of 10, SuperTrack and SuperMimic need
    # 11 each whole (42 of the 40.2) and 5.5 each broken (31); in small letters they need 11 each
    names = hooks.narrow_tables(table_of(["a", "SuperTrack", "SuperMimic", "b"], ["a" * 10, "1", "2", "b" * 10]))
    assert names.startswith('<table data-narrow="table">') and "<th>Super<wbr>Track</th>\n<th>Super<wbr>Mimic</th>" in names
    assert not kept(["a", "supertrack", "supermimic", "b"], ["a" * 10, "1", "2", "b" * 10])
    assert not kept(["a", "x", "y", "b"], ["a" * 10, "SuperTrack", "SuperMimic", "b" * 11])  # in a heading only: in a cell they need 10 each
    # what does not break: a name of short parts, a code chip, an entity's name. Three columns leave 45 - 3 * 1.2 = 41.4: beside a first
    # word of 25, 20 and 28 letters, SuperTrack (11) and the part (6.6; a chip's 10 * 1.15 + 1 = 12.5; 3.3) make 42.6, 43.5 and 42.3,
    # with SuperTrack broken (5.5) 37.1, 38 and 36.8
    for first, whole in ((25, "MuJoCo"), (20, "<code>SuperTrack</code>"), (28, "a&ThinSpace;b")):
        names = hooks.narrow_tables(table_of(["a", "SuperTrack", whole], ["a" * first, "1", "2"]))
        assert "<th>Super<wbr>Track</th>" in names and f"<th>{whole}</th>" in names
    # a word breaks after a hyphen or a dash that a letter follows, and where its author put <wbr>: beside three words of 10 a word
    # of 13 or 14 fits so, by its longer part of 8. It does not break after a slash or an underscore, before a digit or in a chip
    for word in ("root-relative", "abcde–fghijklm", "abcde<wbr>fghijklm"):
        assert kept(list("abcd"), ["a" * 10, "b" * 10, "c" * 10, word])
    for word in ("root_relative", "abcde/fghijklm", "root-1234567x", "<code>root-relative</code>"):
        assert not kept(list("abcd"), ["a" * 10, "b" * 10, "c" * 10, word])
    assert not kept(["a", "b"], ["x", '<img src="a.webp" alt="a"/>'])  # a picture needs a wide column
    assert kept(["a", '<a href="x.md">b</a>'], ["1", "2"])  # a link in a heading stays as it is
    sheet = read("docs/stylesheets/tables.css")
    assert 'table[data-narrow="table"] th wbr' in sheet and 'table[data-narrow="table"]:not([class]) td' in sheet


def test_a_value_stays_with_its_spread():
    """In a table that stays a table on a narrow screen, docs/hooks.py marks every value with its spread to stay on one line. Where
    the table is short enough only with the values apart from their spreads, it marks each spread with its sign, which then stands
    under its value. The numbers in the comments are worked by hand."""

    def narrow(*table):
        return hooks.narrow_tables(table_of(*table))

    def mark(text):
        return f'<span data-narrow="whole">{text}</span>'

    # what is marked: a value with its spread, also in bold and inside a sentence, and a spread that stands alone
    cells = ["0.83 ± 0.01", "<strong>1,234 ± 56</strong>", "4.13<br><sub>± 0.18</sub>", "about 2.5 ± 0.5 mm"]
    marked = [mark("0.83 ± 0.01"), f"<strong>{mark('1,234 ± 56')}</strong>", f"4.13<br><sub>{mark('± 0.18')}</sub>", f"about {mark('2.5 ± 0.5')} mm"]
    html = narrow(["a", "b"], *[["x", c] for c in cells])
    assert html.startswith('<table data-narrow="table">') and all(f"<td>{c}</td>" in html for c in marked)
    # not marked: a chip's text, a sign without a number, a sign without a space, a sign written as an entity
    for alone in ("<code>0.83 ± 0.01</code>", "mean ± SD", "±0.025", "0.83 &plusmn; 0.01"):
        assert f"<td>{alone}</td>" in narrow(["a", "b"], ["x", alone])
    assert f"<th>{mark('± 1')} SD</th>" in narrow(["a", "± 1 SD"], ["1", "2"])  # in a heading too
    value, right = "0.832 ± 0.009", ' style="text-align: right;"'
    styled = hooks.narrow_tables(table_of(["a", "b"], ["x", value]).replace("<th>b", f"<th{right}>b").replace(f"<td>{value}", f"<td{right}>{value}"))
    assert f"<th{right}>b</th>" in styled and f"<td{right}>{mark(value)}</td>" in styled  # the cells keep what they have

    # four columns leave 45 - 4 * 1.2 = 40.2 characters. Beside a first column of 1.1 (its heading, one bold letter), three values of
    # 11 characters need 34.1: they stay whole
    assert narrow(list("abcd"), ["x"] + ["0.83 ± 0.01"] * 3).count(f"<td>{mark('0.83 ± 0.01')}</td>") == 3
    # beside a first word of twelve letters three values of 13 characters need 51, too many. Apart, each needs the 7 of its spread,
    # 33 in all; the columns then get 7 + 6 * (40.2 - 33) / (51 - 33) = 9.4 characters and a value takes two lines: the table stays,
    # the spreads are marked (a sign without a space is not one; a spread's comma belongs to it)
    apart = narrow(list("abcd"), ["x" * 12] + [value] * 3, ["y", "±0.025", "9 ± 1,234", "2"])
    assert apart.startswith('<table data-narrow="table">') and apart.count(f"<td>0.832 {mark('± 0.009')}</td>") == 3
    assert "<td>±0.025</td>" in apart and f"<td>9 {mark('± 1,234')}</td>" in apart
    # beside a first word of 19 letters the three spreads still fit (19 + 21 = 40); beside one of 20 they do not: blocks, nothing marked
    assert narrow(list("abcd"), ["a" * 19] + [value] * 3).count(f"<td>0.832 {mark('± 0.009')}</td>") == 3
    blocks = narrow(list("abcd"), ["a" * 20] + [value] * 3)
    assert blocks.startswith('<table data-narrow="blocks">') and "whole" not in blocks
    assert f'<td data-label="b" data-narrow="beside"><div>{value}</div></td>' in blocks
    # two values in one cell, each on two lines there, are four lines: blocks
    assert narrow(list("abcd"), ["a" * 19, f"{value}<br>{value}", value, value]).startswith('<table data-narrow="blocks">')
    assert 'table[data-narrow="table"]:not([class]) span[data-narrow="whole"]' in read("docs/stylesheets/tables.css")


def test_a_table_that_stays_changes_no_more_than_it_needs():
    """A table that stays a table on a narrow screen keeps its headings' names and its values whole if it is short enough so. If
    not, docs/hooks.py first lets the names break, then puts the spreads under their values, then both. The numbers in the comments
    are worked by hand: four columns leave 45 - 4 * 1.2 = 40.2 characters; SuperTrack in a heading's bold type needs 11 whole and 5.5
    broken, the value 13 whole and 7 for its spread apart, the last column 1.1."""
    value, right = "0.832 ± 0.009", ' style="text-align: right;"'
    whole = f'<td><span data-narrow="whole">{value}</span></td>'
    spread = '<td><span data-narrow="value">0.832 <span data-narrow="whole">± 0.009</span></span></td>'

    def narrow(first):
        return hooks.narrow_tables(table_of(["a", "SuperTrack", "c", "d"], ["a" * first, "1", value, "2"]).replace("<th>Super", f"<th{right}>Super"))

    for first, name, cell in (
        (15, "SuperTrack", whole),  # 15 + 11 + 13 + 1.1 = 40.1: as it stands
        (18, "Super<wbr>Track", whole),  # as it stands 43.1; with the name broken 18 + 5.5 + 13 + 1.1 = 37.6
        (21, "SuperTrack", spread),  # with the name broken 40.6; with the spread apart 21 + 11 + 7 + 1.1 = 40.1
        (24, "Super<wbr>Track", spread),  # with the spread apart 43.1; with both 24 + 5.5 + 7 + 1.1 = 37.6
    ):
        html = narrow(first)
        assert html.startswith('<table data-narrow="table"') and f"<th{right}>{name}</th>" in html and cell in html, first
    assert narrow(27).startswith('<table data-narrow="blocks">')  # with both 27 + 5.5 + 7 + 1.1 = 40.6
    # where the spread is apart, the value is whole again on a wider phone, with the names as the narrowest phone needs them:
    # whole beside SuperTrack it needs 21 + 11 + 13 + 1.1 = 46.1, more than the 44.4 at 360 px and less than the 48.9 at 390 px;
    # beside the broken name 24 + 5.5 + 13 + 1.1 = 43.6, less than the 44.4
    assert narrow(21).startswith('<table data-narrow="table" data-whole-from="390">\n')
    assert narrow(24).startswith('<table data-narrow="table" data-whole-from="360">\n')
    assert narrow(15).startswith('<table data-narrow="table">\n') and narrow(18).startswith('<table data-narrow="table">\n')


def test_a_value_is_whole_again_on_a_wider_phone():
    """The rule is tried for the narrowest phone, 320 px wide. Where it puts the values apart from their spreads, docs/hooks.py
    names the first of the wider phones (360 and 390 px) on which the table is short enough with whole values, and the style sheet
    keeps a value on one line with its spread from that width on. The numbers in the comments are worked by hand: of a line of 51
    characters at 360 px and of 55.5 at 390 px, four columns take 4 * 1.65 for their cells' sides and leave 44.4 and 48.9; three
    values of 13 characters need 39 whole and 21 apart."""
    value, inner = "0.832 ± 0.009", '0.832 <span data-narrow="whole">± 0.009</span>'

    def narrow(first, *rows):
        return hooks.narrow_tables(table_of(list("abcd"), [first] + [value] * 3, *rows))

    whole = narrow("x")  # 1.1 (the heading, one bold letter) + 39 = 40.1 of the 40.2 at 320 px: whole on every phone
    assert whole.startswith('<table data-narrow="table">\n') and whole.count(f'<td><span data-narrow="whole">{value}</span></td>') == 3
    for first, since in (
        ("xx", 360),  # 2 + 39 = 41: apart at 320 px, whole from 360 px on
        ("<strong>xxx</strong>xx", 360),  # 3 * 1.1 + 2 + 39 = 44.3
        ("<strong>xxxxx</strong>", 390),  # 5 * 1.1 + 39 = 44.5: not at 360 px
        ("<strong>xxxxxxxx</strong>x", 390),  # 8 * 1.1 + 1 + 39 = 48.8
        ("x" * 10, None),  # 49: not at 390 px either, apart on every phone
        ("x" * 19, None),  # 19 + 21 = 40 at 320 px: the longest that stays a table
    ):
        html = narrow(first)
        if since:
            assert html.startswith(f'<table data-narrow="table" data-whole-from="{since}">\n'), first
            assert html.count(f'<td><span data-narrow="value">{inner}</span></td>') == 3, first
        else:
            assert html.startswith('<table data-narrow="table">\n') and 'data-narrow="value"' not in html, first
            assert html.count(f"<td>{inner}</td>") == 3, first
    # what has no value to stay with keeps its own mark and gets no more: a spread that stands alone, one whose value is in another tag
    alone = narrow("xx", ["y", "4.13<br><sub>± 0.18</sub>", "<strong>1.5</strong> ± 0.2", "2"])
    assert alone.startswith('<table data-narrow="table" data-whole-from="360">\n') and alone.count('data-narrow="value"') == 3
    assert '<td>4.13<br><sub><span data-narrow="whole">± 0.18</span></sub></td>' in alone
    assert '<td><strong>1.5</strong> <span data-narrow="whole">± 0.2</span></td>' in alone
    sheet = read("docs/stylesheets/tables.css")
    assert [px for px, _ in hooks.WIDER] == [360, 390]
    for px, em in ((360, "22.5em"), (390, "24.375em")):  # 16 px an em in a media query
        media = f"@media screen and (min-width: {em}) and (max-width: 37.484375em) {{\n"
        rule = f'  .md-typeset table[data-whole-from="{px}"]:not([class]) span[data-narrow="value"] {{\n    white-space: nowrap;'
        assert media + rule in sheet


def test_the_speed_table_stays_a_table():
    """The speed page's first table and the leaderboard's tables, three columns each, stay tables on a narrow screen."""
    markdown = pytest.importorskip("markdown")

    def marks(page):
        html = hooks.narrow_tables(markdown.markdown(read(page), extensions=["tables", "md_in_html"]))
        return [(kind, len(re.findall("<th[ >]", head))) for kind, head in re.findall(r'<table data-narrow="(\w+)"[^>]*>(.*?)</thead>', html, re.S)]

    assert marks("docs/speed.md")[0] == ("table", 4)
    assert marks("docs/leaderboard.md") == [("table", 3)] * 9


def test_a_tables_rows_as_blocks():
    """docs/hooks.py on a rendered table that does not stay a table on a narrow screen: it is marked and its cells carry their
    headings, also in a row with a class (mkdocstrings' tables); a table of one column and a table written in HTML stay as they are.
    The style sheet reads the same names. (Which values stand beside their heading, and what a column of numbers carries: the next
    two tests. The third column here is one of numbers. Its heading, 14.44 em of its type, is 12.635 em of the blocks'; with the gap,
    0.8, and the value's wider line, 2.77 em of small type or 2.42375, the column needs 15.85875 em on one line: 15.86 rounded up.)"""
    text = (
        "<p>Before.</p>\n<table>\n<thead>\n<tr>\n<th>Method</th>\n<th>Link</th>\n"
        '<th style="text-align: right;"><sub>Racing quad<wbr>rotor,<br>&quot;fast&quot; &amp; "slow"</sub></th>\n<th></th>\n'
        "<th>more</th>\n</tr>\n</thead>\n"
        '<tbody>\n<tr>\n<td>RWM</td>\n<td><a href="x.md">its code</a>, <code>--algo rwm</code></td>\n'
        '<td style="text-align: right;">1.30<br><sub>± 0.02</sub></td>\n<td>note</td>\n<td>x</td>\n</tr>\n'
        '<tr>\n<td><strong>group</strong></td>\n<td></td>\n<td style="text-align: right;"></td>\n<td></td>\n<td></td>\n</tr>\n'
        "</tbody>\n</table>\n<p>After.</p>"
    )
    blocks = (
        '<p>Before.</p>\n<table data-narrow="blocks">\n<thead>\n<tr>\n<th>Method</th>\n<th>Link</th>\n'
        '<th style="text-align: right;"><sub>Racing quad<wbr>rotor,<br>&quot;fast&quot; &amp; "slow"</sub></th>\n<th></th>\n'
        "<th>more</th>\n</tr>\n</thead>\n"
        '<tbody>\n<tr>\n<td>RWM</td>\n<td data-label="Link"><div><a href="x.md">its code</a>, <code>--algo rwm</code></div></td>\n'
        '<td style="text-align: right;" data-label="Racing quadrotor, &quot;fast&quot; &amp; &quot;slow&quot;" data-narrow="line">'
        '<div style="--narrow-line: 15.86em">1.30<br><sub>± 0.02</sub></div></td>\n<td>note</td>\n'
        '<td data-label="more" data-narrow="beside"><div>x</div></td>\n</tr>\n'
        '<tr>\n<td><strong>group</strong></td>\n<td></td>\n<td style="text-align: right;"></td>\n<td></td>\n<td></td>\n</tr>\n'
        "</tbody>\n</table>\n<p>After.</p>"
    )
    assert hooks.narrow_tables(text) == blocks
    assert hooks.narrow_tables(blocks) == blocks  # a marked table is not a Markdown table any more

    one, five = table_of(["a"], ["1"]), table_of(list("abcde"), list("12345"))
    assert hooks.narrow_tables(one) == one
    written = '<table align="center">\n<tr>\n<td>a</td>\n<td>b</td>\n</tr>\n</table>'
    assert hooks.narrow_tables(written) == written
    assert hooks.narrow_tables(five + written + five).count('<td data-label="b" data-narrow="beside"><div>2</div></td>') == 2  # each table by itself
    api = five.replace("<tbody>\n<tr>", '<tbody>\n<tr class="doc-section-item">').replace("<td>2</td>", "<td>\n  <code>int</code>\n</td>")
    chip = '<td data-label="b" data-narrow="beside"><div>\n  <code>int</code>\n</div></td>'
    assert f'<tr class="doc-section-item">\n<td>1</td>\n{chip}\n<td data-label="c" data-narrow="beside">' in hooks.narrow_tables(api)
    with pytest.raises(ValueError, match="1 cells under 2 headings"):
        hooks.narrow_tables(table_of(["a", "b"], ["1"]))

    # a code chip of a table shown as blocks: up to 30 characters it is left alone (an entity is one character, a tag none); a longer
    # one may break after its spaces, and one with a word of more than 30 characters is marked instead
    short, long = "<code>" + "a" * 30 + "</code>", "<code>" + "b" * 31 + "</code>"
    entity, tagged = "<code>&lt;" + "c" * 29 + "</code>", '<code><span class="n">python</span> -m ndm_gym.train</code>'
    command = '<code><span class="n">python</span> -m ndm_gym.train --algo supertrack</code>'
    chips = hooks.narrow_tables(five.replace("<td>1</td>", f"<td>{short} {long} {tagged}</td>").replace("<td>2</td>", f"<td>{entity} {command}</td>"))
    assert f'<td>{short} <code data-narrow="lines">{"b" * 31}</code> {tagged}</td>' in chips
    broken = '<code><span class="n">python</span> <wbr>-m <wbr>ndm_gym.train <wbr>--algo <wbr>supertrack</code>'
    assert f'<td data-label="b"><div>{entity} {broken}</div></td>' in chips
    alone = one.replace("<td>1</td>", f"<td>{long} {command}</td>")
    assert hooks.narrow_tables(alone) == alone  # only in a marked table
    assert f"<td>{long}</td>" in hooks.narrow_tables(table_of(["a", "b"], ["1", long]))  # and not in one that stays a table
    block = '<div class="highlight"><pre><span></span><code>python -m ndm_gym.train --algo supertrack\n</code></pre></div>'
    assert f'<td data-label="b"><div>{block}</div></td>' in hooks.narrow_tables(five.replace("<td>2</td>", f"<td>{block}</td>"))  # a code block
    assert '<th><a href="x.md">a</a></th>' in hooks.narrow_tables(five.replace("<th>a</th>", '<th><a href="x.md">a</a></th>'))  # shown as it is
    for held in ('<a href="x.md">b</a>', '<img src="b.webp" alt="b"/>'):
        with pytest.raises(ValueError, match="a link or a picture"):
            hooks.narrow_tables(five.replace("<th>b</th>", f"<th>{held}</th>"))
    sheet = read("docs/stylesheets/tables.css")
    assert 'table[data-narrow="blocks"]' in sheet and "content: attr(data-label)" in sheet and ":not(pre) > code:not([data-narrow])" in sheet


def test_a_column_looks_the_same_in_every_block():
    """In a table shown as blocks a column looks the same in every block: docs/hooks.py marks a column's cells to stand beside their
    heading where the heading fits the heading column (at most two lines of 17 characters, broken at its spaces) and every value of the
    column has at most two lines of its own (<br>), each of at most 19 characters; in any other column every value stands under its
    heading. The style sheet gives the headings beside a value one width, so these values start at one place. The numbers are worked
    by hand. On a phone a rem is 20 px: the heading column, 6.2rem, is 124 px, which holds 17 characters of the headings' type
    (14 px) at up to 7.3 px each. Beside it and a gap of 12.8 px, a phone 320 px wide leaves 288 - 124 - 12.8 = 151.2 px: 19
    characters of the blocks' type (16 px) at 7.9 px each. A folded section's box takes 26 px of that: 3.5 characters less. A
    character of bold type counts 1.1, one of small type 0.92, one of a code chip 1.15 and the chip's sides one more."""

    def beside(heading, *values):
        """Whether the second column's values stand beside their heading; they must be marked alike in every block."""
        html = hooks.narrow_tables(table_of(["a", heading, "c", "d", "e"], *[["x", v, "1", "2", "3"] for v in values]))
        marks = re.findall(r'<td data-label="[^"]*"( data-narrow="beside")?><div>', html)[0::4]  # a row's four labelled cells: every fourth
        assert html.startswith('<table data-narrow="blocks">') and len(marks) == len(values) and len(set(marks)) == 1, (heading, values)
        return bool(marks[0])

    assert beside("b", "2")
    # the heading: lines of 17 characters, at most two, broken at its spaces alone. A word of 17 fits a line, one of 18 does not
    assert beside("x" * 17, "2") and not beside("x" * 18, "2")
    # two words of 8 and their space are 17, one line; words of 9 and 8 are 18 and take two lines, as do two words of 17
    assert beside("x" * 8 + " " + "x" * 8, "2") and beside("x" * 9 + " " + "x" * 8, "2") and beside("x" * 17 + " " + "x" * 17, "2")
    # three lines are too many: two words of 17 and one letter more; three words of 9, of which no two share a line (19)
    assert not beside("x" * 17 + " " + "x" * 17 + " x", "2") and not beside(" ".join(["x" * 9] * 3), "2")
    # words of 8 stand two to a line (17): three and four of them take two lines, five take three
    assert beside(" ".join(["x" * 8] * 3), "2") and beside(" ".join(["x" * 8] * 4), "2") and not beside(" ".join(["x" * 8] * 5), "2")
    # a word of 8 and one of 9 do not share a line (18 with their space): 8, 9, 8, 9 take four lines
    assert not beside(" ".join(["x" * 8, "x" * 9] * 2), "2")
    # an entity and a quote count one, a tag none, a <br> one space
    assert beside("<sub>" + "x" * 16 + "&amp;</sub>", "2") and not beside("x" * 17 + "&amp;", "2")
    assert beside("x" * 16 + '"', "2") and beside("x" * 17 + "<br>" + "x" * 17, "2") and not beside("x" * 18 + "<br>x", "2")
    # a heading beside its values breaks at its spaces alone: where a browser would break a word (after a hyphen or a dash
    # that a letter follows) its label holds a word joiner; a heading over its values (a word of 18) is carried as it is
    names = hooks.narrow_tables(table_of(["a", "tau-b by x–y 1-2", "tau-b " + "x" * 18, "d", "e"], ["x", "1", "2", "3", "4"]))
    assert '<td data-label="tau-&#8288;b by x–&#8288;y 1-2" data-narrow="beside"><div>1</div></td>' in names
    assert f'<td data-label="tau-b {"x" * 18}"><div>2</div></td>' in names and names.count("&#8288;") == 2
    # a value: a line of at most 19 characters. Two words of nine letters and their space are 19, with one letter more 20:
    # the screen would have to break that value, so it stands under its heading
    assert beside("b", "abcdefghi abcdefghi") and not beside("b", "abcdefghi abcdefghij")
    assert beside("b", "0.832 ± 0.009", "&lt;" + "y" * 18) and not beside("b", "&lt;" + "y" * 19)
    # in bold type 17 letters are 18.7 and 18 are 19.8; in small type 20 are 18.4 and 21 are 19.32; a chip of 15 is
    # 15 * 1.15 + 1 = 18.25 and one of 16 is 19.4
    assert beside("b", "<strong>" + "y" * 17 + "</strong>") and not beside("b", "<strong>" + "y" * 18 + "</strong>")
    assert beside("b", "<sub>" + "y" * 20 + "</sub>") and not beside("b", "<sub>" + "y" * 21 + "</sub>")
    assert beside("b", "<code>" + "y" * 15 + "</code>") and not beside("b", "<code>" + "y" * 16 + "</code>")
    # a value keeps the lines of its own (<br>), at most two, each of at most 19 characters
    assert beside("b", "1<br>2") and beside("b", "0.8925<br>± 0.0011") and beside("b", "y" * 19 + "<br>" + "y" * 19)
    assert not beside("b", "1<br>2<br>3") and not beside("b", "y" * 19 + "<br>" + "y" * 20) and not beside("b", "y" * 20 + "<br>y")
    assert not beside("b", '<img src="a.webp" alt="a"/>')  # a picture
    # by the column, not by the row: one long value puts every value of its column under the heading, the short ones too
    assert not beside("b", "2", "y" * 20, "3") and not beside("b", "1<br>2", "1<br>2<br>3")

    # the cells as they are marked: the column of short values in both rows, the column with one long value in neither; an empty
    # cell is not shown and does not count; a column set to the right keeps its style
    two = table_of(list("abcde"), ["x", "1", "y" * 20, "", "4"], ["x", "1", "2", "3", "4"])
    html = hooks.narrow_tables(two.replace("<td>4</td>", '<td style="text-align: right;">4</td>'))
    assert html.count('<td data-label="b" data-narrow="beside"><div>1</div></td>') == 2
    assert f'<td data-label="c"><div>{"y" * 20}</div></td>' in html and '<td data-label="c"><div>2</div></td>' in html
    assert "<td></td>" in html and '<td data-label="d" data-narrow="beside"><div>3</div></td>' in html
    assert html.count('<td style="text-align: right;" data-label="e" data-narrow="beside"><div>4</div></td>') == 2

    # inside a folded section a value has 19 - 3.5 = 15.5 characters: one of 15 stands beside its heading there, also 14 bold
    # letters (15.4); one of 16 only in a table before or after the section
    fold = "<details>\n<summary>more</summary>\n{}\n</details>\n"
    for value, inside in (("y" * 15, True), ("<strong>" + "y" * 14 + "</strong>", True), ("y" * 16, False)):
        folded = hooks.narrow_tables(fold.format(table_of(list("abcde"), ["x", value, "1", "2", "3"])))
        assert (f'<td data-label="b" data-narrow="beside"><div>{value}</div></td>' in folded) == inside
        assert (f'<td data-label="b"><div>{value}</div></td>' in folded) != inside
    wide = table_of(["a", "x" * 9 + " " + "x" * 8, "c", "d", "e"], ["x", "y" * 15, "1", "2", "3"])  # the heading column is as wide there
    assert f'<td data-label="{"x" * 9} {"x" * 8}" data-narrow="beside"><div>{"y" * 15}</div></td>' in hooks.narrow_tables(fold.format(wide))
    sixteen = table_of(list("abcde"), ["x", "y" * 16, "1", "2", "3"])
    around = hooks.narrow_tables(sixteen + fold.format(sixteen) + sixteen)  # before the section, inside it, after it
    assert around.count(f'<td data-label="b" data-narrow="beside"><div>{"y" * 16}</div></td>') == 2
    assert around.count(f'<td data-label="b"><div>{"y" * 16}</div></td>') == 1
    nested = table_of(list("abcde"), ["x", "y" * 16, "<details>\n<summary>more</summary>\ntext\n</details>", "2", "3"])
    assert f'<td data-label="b"><div>{"y" * 16}</div></td>' in hooks.narrow_tables(fold.format(nested))  # a section in a cell ends there

    assert (hooks.BLOCK_LABEL, hooks.BLOCK_VALUE, hooks.BLOCK_BOX, hooks.BLOCK_LINES) == (17, 19, 3.5, 2)
    sheet, cell = read("docs/stylesheets/tables.css"), '  .md-typeset table[data-narrow="blocks"]:not([class]) td[data-label]'
    assert cell + "::before {\n    display: block;" in sheet  # a value under its heading
    assert (
        cell + '[data-narrow="beside"],\n' + cell + '[data-narrow="line"] {\n    display: flex;\n    align-items: baseline;' in sheet
    )  # beside it, on its first line,
    held = "::before {\n    flex: 0 0 6.2rem;\n    min-width: 0;\n    overflow-wrap: anywhere;\n  }"
    assert cell + '[data-narrow="beside"]' + held in sheet  # behind a heading column of one width, whatever the heading
    assert cell + '[style*="right"] > div {\n    text-align: right;' in sheet  # numbers at the right edge, beside their heading or under it


# the advance of a character in hundredths of the type's size, rounded up: Roboto, the pages' type, as a browser measures it. First the
# characters from the space to the tilde in their order, then the others that the tables' numbers use
ROBOTO = """25 26 32 62 57 74 63 18 35 35 44 57 20 28 27 42 57 57 57 57 57 57 57 57 57 57 25 22 51 55 53 48
90 66 63 66 66 57 56 69 72 28 56 63 54 88 72 69 64 69 62 60 60 65 64 89 63 61 60 27 42 27 42 46
31 55 57 53 57 53 35 57 56 25 24 51 25 88 56 57 57 57 34 52 33 56 49 76 50 48 50 34 25 34 68"""
# fmt: off
ROBOTO_MORE = {
    "\u00a0": 25, "±": 54, "¹": 37, "²": 37, "³": 37, "×": 54, "–": 66, "—": 79, "−": 58,
    "°": 38, "µ": 57, "μ": 57, "≈": 57, "≤": 51, "≥": 53, "·": 27, "…": 67, "†": 56,
}
# fmt: on


def test_a_number_stands_on_its_headings_line_where_the_screen_is_wide_enough():
    """In a table shown as blocks a column of numbers (set to the right) carries the width that it needs to have each number on its
    heading's line, the heading at the left and the number at the right edge: docs/hooks.py writes it on every cell of the column,
    and the style sheet puts the number under its heading where a block's line is shorter. So a column changes in all its blocks at
    one width of the screen. Columns of one family (their headings differ in a run of digits, in a method's name or in a network's)
    share one width and change together, and so do a table's two columns of numbers where it has no third: both carry the larger
    of their two widths. Any other column follows the rule of the test before. The numbers are worked by hand. A
    width is the sum of its characters' advances in the pages' type (ROBOTO above; a character not listed there counts a whole em).
    On a phone the blocks' type is 0.8 rem and the headings' 0.7 rem, 0.875 of it, as is a value's small type (<sub>); the gap
    between a heading and its number is 0.8 em of the blocks' type; bold type counts 1.05 times as wide. A column needs its
    heading, the gap and its widest value, in em of the blocks' type and rounded up to a hundredth. In em: a letter x 0.50, an m
    0.88, a digit 0.57, a period 0.27, a space 0.25, an ampersand 0.63, a plus-minus sign 0.54."""
    style = ' style="text-align: right;"'

    def cells(headings, *rows, right=(1,), around="{}"):
        """Per labelled cell of a table of five columns, row by row: its heading, its mark and the width it carries."""
        set_to = [style if k in right else "" for k in range(5)]
        head = "".join(f"<th{set_to[k]}>{h}</th>\n" for k, h in enumerate(headings))
        body = "".join("<tr>\n" + "".join(f"<td{set_to[k]}>{v}</td>\n" for k, v in enumerate(r)) + "</tr>\n" for r in rows)
        html = hooks.narrow_tables(around.format(f"<table>\n<thead>\n<tr>\n{head}</tr>\n</thead>\n<tbody>\n{body}</tbody>\n</table>"))
        assert 'data-narrow="blocks"' in html
        return re.findall(r'<td(?: style="[^"]*")? data-label="([^"]*)"(?: data-narrow="(\w+)")?><div(?: style="--narrow-line: ([\d.]+)em")?>', html)

    def need(heading, *values, right=True, around="{}"):
        """What the second column's cells carry: the width, or, where they are not marked for their heading's line, the mark
        ("beside", or "" for under the heading); alike in every block."""
        found = cells(["a", heading, "c", "d", "e"], *[["x", v, "1", "2", "3"] for v in values], right=(1,) if right else (), around=around)[0::4]
        assert len(found) == len(values) and len(set(found)) == 1 and (found[0][1] == "line") == bool(found[0][2]), (heading, values)
        return found[0][2] or found[0][1]

    # a heading of one letter b, 0.57 em of its type and 0.49875 of the blocks', the gap and one digit: 0.49875 + 0.8 + 0.57 = 1.86875
    assert need("b", "2") == "1.87"
    twenty = "x" * 20  # a heading of 10 em of its type: 8.75 em of the blocks'
    # 8.75 + 0.8 + 11 digits (6.27) = 15.82, a whole hundredth, which stays; with 12 digits (6.84) 16.39. Every column of numbers is
    # marked, whatever it needs: 40 digits (22.8) make 32.35, more than any phone's line
    assert need(twenty, "0" * 11) == "15.82" and need(twenty, "0" * 12) == "16.39" and need(twenty, "0" * 40) == "32.35"
    # only a column of numbers: the same texts set to the left follow the other rule
    assert need(twenty, "0" * 11, right=False) == "" and need("b", "2", right=False) == "beside"
    # the headings' type is the smaller one: 16 letters m are 14.08 em, 12.32 of the blocks', and make 15.97 with 5 digits (2.85)
    assert need("m" * 16, "0" * 5) == "15.97"
    # by the column: its widest value counts, in every block
    assert need(twenty, "0", "0" * 11, "0") == "15.82" and need(twenty, "0" * 12, "0") == "16.39"
    # of a value's own lines (<br>) the widest counts, and there are at most two: a value of three is no number
    assert need(twenty, "0" * 11 + "<br>" + "0" * 5) == "15.82" and need(twenty, "0" * 5 + "<br>" + "0" * 12) == "16.39"
    assert need("b", "1<br>2") == "1.87" and need("b", "1<br>2<br>3") == "" and need("b", "1", "1<br>2<br>3") == ""
    # bold type, where it stands: 11 bold digits are 6.27 * 1.05 = 6.5835 and make 16.1335; 5 plain and 6 bold are 2.85 + 3.591 and
    # make 15.991; the bold type ends with its tag (11 digits, then a plain period, 0.27: 8.75 + 0.8 + 6.5835 + 0.27 = 16.4035)
    assert need(twenty, "<strong>" + "0" * 11 + "</strong>") == "16.14" and need(twenty, "0" * 5 + "<b>" + "0" * 6 + "</b>") == "16.00"
    assert need(twenty, "<strong>" + "0" * 11 + "</strong>.") == "16.41"
    # small type: 11 small digits are 6.27 * 0.875 = 5.48625 and make 15.03625. A value over its spread: 1.30 is 1.98, the spread
    # (0.54 + 0.25 + 0.57 + 0.27 + 0.57 + 0.57 = 2.77) in small type 2.42375, the wider line: 0.49875 + 0.8 + 2.42375 = 3.7225.
    # Small and bold: one digit is 0.57 * 1.05 * 0.875 = 0.5236875, which makes 1.8224375
    assert need(twenty, "<sub>" + "0" * 11 + "</sub>") == "15.04" and need("b", "1.30<br><sub>± 0.02</sub>") == "3.73"
    assert need("b", "<sub><strong>0</strong></sub>") == "1.83" and need("b", "<strong>1<br>0</strong>") == "1.90"  # bold over the break: 0.5985
    # the small type ends with its tag: one small digit, 0.49875, and three plain ones, 1.71, make 0.49875 + 0.8 + 2.20875 = 3.5075
    assert need("b", "<sub>1</sub>000") == "3.51"
    # an entity is its character (10 digits and an ampersand are 6.33 and make 15.88; the entity's five letters would be 2.85)
    assert need(twenty, "0" * 10 + "&amp;") == "15.88"
    # white space as a browser sets it: none at a line's ends, a run inside as one space (two times 5 digits and a space are 5.95,
    # which makes 15.50); a space that must stay (&nbsp;) counts each time (two digits and two of them are 1.64, which makes 2.93875)
    assert need(twenty, "\n  " + "0" * 11 + "\n") == "15.82" and need(twenty, "0" * 5 + "\n  " + "0" * 5) == "15.50"
    assert need(twenty, "0" * 11 + " <br> 0") == "15.82" and need("b", "0&nbsp;&nbsp;0") == "2.94"
    # in a heading too: 19 letters and an ampersand are 10.13 em, 8.86375 of the blocks', and make 15.93375 with 11 digits; a tag in
    # a heading is nothing and a <br> one space (two letters and a space are 1.25 em, 1.09375 of the blocks', and make 2.46375)
    assert need("x" * 19 + "&amp;", "0" * 11) == "15.94" and need("<sub>x<br>x</sub>", "2") == "2.47"
    # a character that the table does not hold counts a whole em: six arrows make 15.55
    assert need(twenty, "\u2192" * 6) == "15.55"
    # a code chip, a picture, a link or any other tag is no number: such a column follows the other rule
    assert need("b", "<code>1</code>") == "beside" and need("b", '<img src="a.webp" alt="a"/>') == ""
    assert need("b", '<a href="x.md">1</a>') == "beside" and need("b", "<em>1</em>") == "beside" and need("b", "1", "<em>1</em>") == "beside"
    # a folded section changes nothing: the screen decides there too
    assert need(twenty, "0" * 11, around="<details>\n<summary>more</summary>\n{}\n</details>\n") == "15.82"

    # a family: columns of numbers whose headings are equal once every run of digits is one mark share the family's widest heading
    # and widest value. "frames" is 3.17 em: "8 frames" is 3.99 and "16 frames", like "32 frames", 4.56, which is 3.99 of the
    # blocks'; the widest value, three digits, is 1.71: 3.99 + 0.8 + 1.71 = 6.50 for all three. A column outside the family keeps
    # its own width ("time", 0.33 + 0.25 + 0.88 + 0.53 = 1.99 em, and two digits: 1.74125 + 0.8 + 1.14 = 3.68125)
    frames = cells(["a", "time", "8 frames", "16 frames", "32 frames"], ["x", "22", "1", "22", "1"], ["y", "1", "22", "1", "333"], right=(1, 2, 3, 4))
    assert frames == [(h, "line", w) for _ in "xy" for h, w in (("time", "3.69"), ("8 frames", "6.50"), ("16 frames", "6.50"), ("32 frames", "6.50"))]
    # alone, "8 frames" would need 3.49125 + 0.8 + two digits (1.14) = 5.43125; "time" beside it is then the table's only other
    # column of numbers and carries the same width (see below)
    alone = cells(["a", "time", "8 frames", "d", "e"], ["x", "22", "1", "2", "3"], ["y", "1", "22", "1", "333"], right=(1, 2))
    assert alone[:2] == [("time", "line", "5.44"), ("8 frames", "line", "5.44")] and len(alone) == 8
    # a method's name: "SuperTrack" is 5.13 em and "SuperMimic" 5.39, which is 4.71625 of the blocks'; with the wider value, 0.25
    # (1.98), both need 4.71625 + 0.8 + 1.98 = 7.49625. A third method beside the two ("RWM", 2.39 em) joins them; a column that
    # names no method ("b") does not
    pair = cells(["a", "SuperTrack", "SuperMimic", "RWM", "b"], ["x", "0.25", "0.5", "1", "1"], right=(1, 2, 3, 4))
    assert pair == [("SuperTrack", "line", "7.50"), ("SuperMimic", "line", "7.50"), ("RWM", "line", "7.50"), ("b", "line", "1.87")]
    # a network's name: " (s)" is 0.25 + 0.35 + 0.52 + 0.35 = 1.47 em, "MLP (s)" 0.88 + 0.54 + 0.64 + 1.47 = 3.53 and
    # "Transformer (s)" (0.60 + 0.34 + 0.55 + 0.56 + 0.52 + 0.35 + 0.57 + 0.34 + 0.88 + 0.53 + 0.34 = 5.58) 7.05, the widest of
    # the three, 6.16875 of the blocks': with one digit 6.16875 + 0.8 + 0.57 = 7.53875
    nets = cells(["a", "MLP (s)", "RigidFormer (s)", "Transformer (s)", "e"], ["x", "1", "2", "3", "4"], right=(1, 2, 3))
    assert [(mark, w) for _, mark, w in nets] == [("line", "7.54")] * 3 + [("beside", "")]
    # the marks together ("8 frames, MLP" and "16 frames, RigidFormer" are of one family), and nothing else may differ: not a
    # letter ("8 frames" and "8 frame"), not a word more
    assert hooks.family("8 frames, MLP") == hooks.family("16 frames, RigidFormer") == "\x00 frames, \x02"
    assert hooks.family("SuperTrack's model") == hooks.family("SuperMimic's model") == "\x01's model" and hooks.family("b") == "b"
    assert hooks.family("8 frames") != hooks.family("8 frame") and hooks.family("8 frames") != hooks.family("8 frames, equal steps")
    assert hooks.family("12 s") == hooks.family("3 s") and hooks.family("seed 10") == hooks.family("seed 15")
    assert hooks.family("MLP") != hooks.family("1") and hooks.family("MLP") != hooks.family("SuperTrack")  # each kind has its own mark
    # a heading's text counts, not its source: a long dash and a short one, written as entities, differ ("x" and a space, 0.75 em,
    # with the long dash, 0.79, are 1.54 em and need 1.3475 + 0.8 + 0.57 = 2.7175; with the short one, 0.66, and two digits
    # 1.23375 + 0.8 + 1.14 = 3.17375)
    dashes = cells(["a", "x &#8212;", "x &#8211;", "b", "e"], ["x", "1", "22", "2", "4"], right=(1, 2, 3))
    assert dashes[:3] == [("x &#8212;", "line", "2.72"), ("x &#8211;", "line", "3.18"), ("b", "line", "1.87")]
    # only columns of numbers are of a family: a sibling set to the left or holding a chip follows the other rule, and the others
    # share without it (the heading "16 frames", 3.99, and one digit: 5.36)
    mixed = cells(["a", "8 frames", "16 frames", "32 frames", "e"], ["x", "1", "2", "<code>333</code>", "4"], right=(1, 2, 3))
    assert mixed == [("8 frames", "line", "5.36"), ("16 frames", "line", "5.36"), ("32 frames", "beside", ""), ("e", "beside", "")]
    left = cells(["a", "8 frames", "16 frames", "32 frames", "e"], ["x", "1", "2", "333", "4"], right=(1, 3))
    assert left == [("8 frames", "line", "6.50"), ("16 frames", "beside", ""), ("32 frames", "line", "6.50"), ("e", "beside", "")]
    # the first column is the block's title and of no family; each table has its own families
    assert cells(["16 frames", "8 frames", "c", "d", "e"], ["1", "2", "3", "4", "5"], right=(0, 1))[0] == ("8 frames", "line", "4.87")
    one = "<table>\n<thead>\n<tr>\n<th>a</th>\n<th{0}>{1}</th>\n<th>c</th>\n<th>d</th>\n<th>e</th>\n</tr>\n</thead>\n<tbody>\n<tr>\n<td>x</td>\n<td{0}>{2}</td>\n"
    one += "<td>1</td>\n<td>2</td>\n<td>3</td>\n</tr>\n</tbody>\n</table>"
    both = hooks.narrow_tables(one.format(style, "8 frames", "1") + one.format(style, "16 frames", "333"))
    assert re.findall(r"--narrow-line: ([\d.]+)em", both) == ["4.87", "6.50"]  # 3.49125 + 0.8 + 0.57; 3.99 + 0.8 + 1.71

    # a table's two columns of numbers, where it has no third, carry the larger of their two widths, family or not. A long heading
    # over a short value (8.75 + 0.8 + one digit, 0.57 = 10.12) beside a short heading over a long value (0.49875 + 0.8 + 11 digits,
    # 6.27 = 7.56875): 10.12 for both, whichever stands first. It is the larger of the two and not, as in a family, the widest
    # heading with the widest value (8.75 + 0.8 + 6.27 = 15.82)
    two = cells(["a", twenty, "b", "d", "e"], ["x", "2", "0" * 11, "3", "4"], right=(1, 2))
    assert two == [(twenty, "line", "10.12"), ("b", "line", "10.12"), ("d", "beside", ""), ("e", "beside", "")]
    turned = cells(["a", "b", twenty, "d", "e"], ["x", "0" * 11, "2", "3", "4"], right=(1, 2))
    assert turned[:2] == [("b", "line", "10.12"), (twenty, "line", "10.12")]
    # with a third column of numbers each keeps its own (16 letters m over 5 digits: 15.97, as above)
    three = cells(["a", twenty, "b", "m" * 16, "e"], ["x", "2", "0" * 11, "0" * 5, "4"], right=(1, 2, 3))
    assert three[:3] == [(twenty, "line", "10.12"), ("b", "line", "7.57"), ("m" * 16, "line", "15.97")]
    # columns of numbers are counted, not columns set to the right: a third one that holds a chip is none, and the two share
    chip = cells(["a", twenty, "b", "d", "e"], ["x", "2", "0" * 11, "<code>3</code>", "4"], right=(1, 2, 3))
    assert chip == [(twenty, "line", "10.12"), ("b", "line", "10.12"), ("d", "beside", ""), ("e", "beside", "")]

    # the cells as they are marked: a number keeps its style and its heading's text (it needs no word joiner), and its content
    # stands in the <div> that carries the width; an empty cell stays as it is and counts nothing
    table = table_of(["a", "tau-b", "tau-c", "d", "e"], ["x", "1", "2", "3", "4"], ["y", "", "2", "3", "4"])
    html = hooks.narrow_tables(table.replace("<th>tau-b</th>", f"<th{style}>tau-b</th>").replace("<td>1</td>", f"<td{style}>1</td>"))
    # "tau-b" is 0.33 + 0.55 + 0.56 + 0.28 + 0.57 = 2.29 em, 2.00375 of the blocks': 2.00375 + 0.8 + 0.57 = 3.37375
    assert f'<td{style} data-label="tau-b" data-narrow="line"><div style="--narrow-line: 3.38em">1</div></td>' in html
    assert html.count("--narrow-line") == 1 and "<tr>\n<td>y</td>\n<td></td>\n" in html
    assert html.count('<td data-label="tau-&#8288;c" data-narrow="beside"><div>2</div></td>') == 2 and html.count("&#8288;") == 2

    assert (hooks.BLOCK_SMALL, hooks.BLOCK_GAP, hooks.BLOCK_BOLD, hooks.BLOCK_LINES, hooks.WIDEST) == (0.875, 0.8, 1.05, 2, 1.0)
    assert [pattern.pattern for pattern in hooks.ALIKE] == [r"\d+", "SuperTrack|SuperMimic|RWM", "MLP|RigidFormer|Transformer"]
    assert hooks.number_lines("1.30<br><sub>± 0.02</sub>") == pytest.approx([1.98, 2.42375]) and hooks.number_lines("") == [0]
    assert hooks.number_lines("1<br>2<br>3") == [] and hooks.number_lines("<code>1</code>") == [] and hooks.number_lines("<!-- 1 -->") == []
    widths = {**dict(zip(map(chr, range(32, 127)), map(int, ROBOTO.split()))), **ROBOTO_MORE}
    assert len(widths) == 113 and {ch: n for n, chars in hooks.ADVANCE.items() for ch in chars} == widths
    assert sum(map(len, hooks.ADVANCE.values())) == 113  # no character twice
    assert hooks.advance("12.5 mm") == pytest.approx(3 * 0.57 + 0.27 + 0.25 + 2 * 0.88) and hooks.advance("\u2192") == 1.0
    sheet, cell = read("docs/stylesheets/tables.css"), '  .md-typeset table[data-narrow="blocks"]:not([class]) td[data-label]'
    blocks = (
        '  .md-typeset table[data-narrow="blocks"]:not([class]) {\n    display: block !important;\n    overflow: visible;\n    font-size: 0.8rem;'
    )
    assert blocks in sheet  # the blocks' type
    assert (
        cell + "::before {\n    display: block;\n    color: var(--md-default-fg-color--light);\n    font-size: 0.7rem;" in sheet
    )  # the headings' type
    assert '  .md-typeset table[data-narrow="blocks"]:not([class]) sub {\n    font-size: 0.7rem;\n  }' in sheet  # a value's small type
    assert (
        cell + '[data-narrow="line"] {\n    display: flex;\n    align-items: baseline;\n    column-gap: 0.8em;\n  }' in sheet
    )  # one line, one baseline, the gap
    assert (
        cell + '[data-narrow="line"]::before {\n    flex: 0 1 auto;\n    min-width: 0;\n    overflow-wrap: anywhere;\n  }' in sheet
    )  # the heading as wide as its text
    number = "    flex: 1 0 clamp(0px, (var(--narrow-line, 0px) - 100%) * 9999, 100%);\n    min-width: fit-content;\n    max-width: 100%;\n"
    assert (
        cell + '[data-narrow="line"] > div {\n' + number + "    text-align: right;\n  }" in sheet
    )  # the number at the right edge: beside its heading on a line of the width it carries, a line of its own on a shorter one
    assert cell + '[data-narrow="line"] {\n    flex-wrap: wrap;\n  }' in sheet  # which then stands under the heading


def test_a_sections_media_and_jumps():
    """docs/hooks.py on a section with a picture, a jump of its own, one to another section and a link to a file."""
    speed = hooks.readme_section("⚡ Speed", REPO, DOCS, URL)
    assert f'src="{RAW}docs/media/speedups.webp"' in speed
    assert "](../benchmarks/steel/results.md)" in speed  # on_page_markdown then sends it to GitHub


@pytest.mark.parametrize(
    "html, error",
    [
        ('<img src="docs/media/missing.webp">', FileNotFoundError),
        ('<img src="docs/media/../hooks.webp">', ValueError),
        ('<img src="docs/media/plot.png">', ValueError),
        ('<a href="LICENSE">license</a>', ValueError),
    ],
)
def test_other_relative_html_is_refused(tmp_path, html, error):
    (tmp_path / "README.md").write_text(f"# R\n\n## S\n\n{html}\n")
    with pytest.raises(error):
        hooks.readme_section("S", str(tmp_path), str(tmp_path / "docs"), URL)


def test_a_section_keeps_its_own_jumps(tmp_path):
    (tmp_path / "README.md").write_text('# R\n\n## S\n\n<a name="own"></a>[a](#own) [b](#t) [c](x.md)\n\n<a name="old-t"></a>\n\n## T\n\nt\n')
    (tmp_path / "docs").mkdir()
    body = hooks.readme_section("S", str(tmp_path), str(tmp_path / "docs"), URL)
    assert body.strip() == f'<a name="own"></a>[a](#own) [b]({URL}#t) [c](../x.md)'


def test_generated_tables_have_one_place():
    """tools/ablations.py and tools/compare_videos.py write between these markers: each pair stands in one page, once."""
    for name, page in (("ablations", "docs/ablations.md"), ("results", "docs/tasks/lafan1.md"), ("videos", "docs/tasks/lafan1.md")):
        holds = [p for p in PAGES if f"<!-- {name}:begin -->" in read(p)]
        assert holds == [page] and read(page).count(f"<!-- {name}:end -->") == 1


def test_the_ablation_tool_writes_each_table_where_it_stands(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("ablations", os.path.join(REPO, "tools", "ablations.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("top\n<!-- x:begin -->\nold\n<!-- x:end -->\nend\n")
    b.write_text("nothing here\n")
    tool.write_marked([str(a), str(b)], "<!-- x:begin -->", "<!-- x:end -->", lambda page: f"new in {os.path.basename(page)}")
    assert a.read_text() == "top\n<!-- x:begin -->\nnew in a.md\n<!-- x:end -->\nend\n" and b.read_text() == "nothing here\n"
    for pages in ([str(b)], [str(a), str(a)]):  # in no page, in two
        with pytest.raises(ValueError):
            tool.write_marked(pages, "<!-- x:begin -->", "<!-- x:end -->", lambda page: "")
    # what it writes into the two tables is what stands there: the better result in bold, and which change is significant in words
    text = read("docs/tasks/lafan1.md")
    rows = tables(text[text.index("<!-- results:begin -->") : text.index("<!-- results:end -->")])[0][2:]
    assert len(rows) == 9
    for name, *cells in rows[:-1]:
        assert tool.bold_better([visible(c) for c in cells], higher=name == "normalized return") == cells
    monkeypatch.setattr(tool, "README_ROWS", [("World model, offline", "a change", "fits", ("x",))])
    for counted, words in (
        ((True, True), " (both significant)"),
        ((False, True), " (the latter significant)"),
        ((True, False), " (the former significant)"),
        ((False, False), ""),
    ):
        fit = {"fit": "x", "n_fit": 3, "n_base": 3, "d_in": -4.2, "d_ood": -11.4, "sig_in": counted[0], "sig_ood": counted[1]}
        assert tool.readme_rows([], [], [fit])[0]["effect"] == f"open-loop error -4% in distribution, -11% out of it{words}"


def test_rwms_speed_on_two_g1s_hdmis_scenes_and_the_transfer_cube():
    """RWM's cells in the two speed tables follow from the times in docs/speed.md, and these from every process's time in the record. Where a time of that
    run is more than 10 % off the recorded one, all three cells of the row are the run's own."""
    part = "RWM on two G1s, HDMI's scenes and the Transfer Cube"

    def floats(text):
        return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]

    def near(printed, x):  # x comes from numbers that are rounded themselves
        return abs(float(printed) - x) <= 0.5 * 10 ** -len(printed.partition(".")[2]) + 0.001 * x

    def row(page, start):
        (cells,) = [r for rows in tables(read(page)) for r in rows if len(r) == 4 and visible(r[0]).startswith(start)]
        return [visible(c).rstrip("×† ") for c in cells[1:]]

    scenes, cube = tables(read("benchmarks/ndm_speed/results.md").partition(f"\n## RWM's world model{part[3:]}\n")[2].partition("\n## ")[0])
    times = {visible(name): {visible(r[0]): r[k] for r in scenes[2:]} for k, name in enumerate(scenes[0]) if k}
    times["Transfer Cube"] = {visible(r[0]): r[1] for r in cube[2:]}
    (page,) = tables(read("docs/speed.md").partition(f"\n### {part}\n")[2].partition("\n## ")[0])
    shown, own = {}, {}
    for (name, ran), (task, simulator, step, faster, moved) in zip(times.items(), page[2:], strict=True):
        assert name.strip("`").lower() in visible(task).lower()
        anchors = {k: (floats(v.partition("(")[0]), floats(v.partition("(")[2])[0]) for k, v in ran.items() if not k.startswith("RWM")}
        off = max(abs(t / recorded - 1) for ts, recorded in anchors.values() for t in ts)
        sims = [v for k, v in anchors.items() if k.startswith("simulator")]
        here, recorded = (sum(sum(x) / len(x) for x in kind) / len(kind) for kind in zip(*[(ts, [r]) for ts, r in sims]))
        first, both = (sorted(floats(v)) for k, v in ran.items() if k.startswith("RWM"))
        assert len(first) == len(both) == 3 and floats(visible(step)) == [first[1], first[0], first[2]], name
        assert near(visible(simulator), here if off > 0.1 else recorded), name
        assert near(visible(faster), float(visible(simulator)) / first[1]) and near(visible(moved), float(visible(simulator)) / both[1]), name
        shown[name], own[name] = visible(faster), off > 0.1
    groups = [("G1 boxing", "G1 boxing", ["two G1s"]), ("G1 with an object, HDMI's scenes", "HDMI's scenes", list(times)[1:4])]
    for front, docs, names in [*groups, ("Two ALOHA arms, Transfer Cube", "ALOHA's Transfer Cube", ["Transfer Cube"])]:
        want = sorted((shown[n] for n in names), key=float)[len(names) // 2]
        assert row("README.md", front)[2] == want == row("docs/speed.md", docs)[2], front
        assert row("README.md", front) == row("docs/speed.md", docs), front


def test_what_the_doors_transports_and_the_transfer_cubes_cells_are_over():
    """In these three rows each of the first two cells is over the simulator's time from states of its own policy and RWM's over the mean of the two, as the README's
    note and docs/speed.md say. The times are the recorded ones, in parentheses in the results."""
    front, docs = (" ".join(read(p).split()) for p in ("README.md", "docs/speed.md"))
    page = read("benchmarks/ndm_speed/results.md")
    found = {}
    for heading, names in (("four more tasks", {1: "Adroit hand, a door", 2: "Two Pandas, Transport"}),
                           ("two G1s, HDMI's scenes and the Transfer Cube", {1: "Two ALOHA arms, Transfer Cube"})):  # fmt: skip
        part = page.partition(f"\n## RWM's world model on {heading}\n")[2].partition("\n## ")[0]
        (table,) = [t for t in tables(part) if any("beside SuperTrack's model" in r[0] for r in t)]
        for k, name in names.items():
            rows = {visible(r[0]): r[k] for r in table}
            sims, models = ([float(re.search(r"\(([\d.]+)\)", rows[start.format(m)])[1]) for m in ("SuperTrack", "SuperMimic")]
                            for start in ("simulator, timed beside {}'s model", "{}'s model"))  # fmt: skip
            rwm = sorted(float(x) for x in rows["RWM, the authors' step"].split("/"))[1]
            found[name] = sims, models
            (cells,) = [
                [visible(c).rstrip("×† ") for c in r[1:]]
                for t in tables(read("README.md"))
                for r in t
                if visible(r[0]).startswith(name) and len(r) == 4
            ]
            for cell, x in zip(cells, [sims[0] / models[0], sims[1] / models[1], sum(sims) / 2 / rwm], strict=True):
                assert abs(float(cell) - x) <= 0.5 * 10 ** -len(cell.partition(".")[2]) + 0.0005 * x, (name, cell, x)
            assert f"{sims[0]:.4g} and {sims[1]:.4g} ms" in docs, name
    apart = sorted(100 * (max(s) / min(s) - 1) for s, _ in found.values())
    steps = sorted(100 * (max(m) / min(m) - 1) for _, m in found.values())
    models = f"{steps[0]:.1f} %"  # the Transfer Cube's
    assert f"the two times are {apart[0]:.1f} to {apart[-1]:.1f} % apart" in front and models == "0.4 %"
    assert f"Its two times are {apart[0]:.1f} to {apart[-1]:.1f} % apart, the two models' steps {steps[0]:.1f} to {steps[-1]:.0f} %." in docs
    for text, cells in ((front, "126× and 135×"), (docs, "126 and 135")):
        assert re.search(rf"take the same time within {models}[;:] {cells} differ by the simulator's times\.", text)


def test_every_bar_of_the_speed_chart_has_its_row():
    """The chart prints the README's numbers: both models of a row of the speed table, a planner's tasks inside its cells and one by one in docs/speed.md, the
    Transformer's two numbers of the notes under the table. The piano, a row of no table, has the number of docs/speed.md."""
    module = ast.parse(read("tools/make_speedup_chart.py"))
    (rows,) = [ast.literal_eval(n.value) for n in module.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "ROWS"]
    space = {}
    exec(compile(ast.Module([n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "fmt"], []), "fmt", "exec"), space)
    bars = {}
    for first, second, x, base in rows:
        *scene, model = second.split("\n")
        bars.setdefault((first, " ".join(scene).partition(";")[0]), []).append((model, space["fmt"](x).rstrip("×"), base))

    def row(page, start):
        (cells,) = [
            r for t in tables(read(page)) for r in t if visible(r[0]).startswith(start) and visible(t[0][-1]).startswith(("RWM", "SuperMimic"))
        ]
        return [visible(c).rstrip("×† ") for c in cells[1:3]]

    ours = {
        ("NDM simulation", "G1, LAFAN1 windows"): "G1 on LAFAN1 motions Steel",
        ("G1 forward step", ""): "G1, another scene NablaEngine",
        ("G1 rollout gradient", "32 steps"): "gradient of a 32-step rollout, NablaEngine",
        ("NDM simulation", "G1 boxing"): "G1 boxing † MuJoCo Warp in Isaac Lab",
        ("NDM simulation", "HDMI's scenes"): "G1 with an object, HDMI's scenes † MuJoCo Warp in Isaac Lab",
        ("NDM simulation", "Adroit door"): "Adroit hand, a door MuJoCo Warp",
        ("NDM simulation", "robomimic's Transport"): "Two Pandas, Transport † MuJoCo Warp",
        ("NDM simulation", "ALOHA's Transfer Cube"): "Two ALOHA arms, Transfer Cube † MuJoCo Warp",
        ("NDM simulation", "MIMIC-MJX's stick insect"): "Stick insect † MuJoCo Warp",
        ("NDM simulation", "racing quadrotor"): "Racing drone † MuJoCo Warp",
    }
    baselines = {"Steel": "vs Steel, fastest passing setting", "NablaEngine": "vs NablaEngine", "Isaac Lab": "vs Isaac Lab + MuJoCo-Warp"}
    for name, start in ours.items():
        models, numbers, bases = zip(*bars.pop(name))
        assert models[0] == "acceleration model" and models[1:] in (("increment model",), ("semi-implicit model",)), name
        assert list(numbers) == row("README.md", start), name
        assert set(bases) == {next((b for end, b in baselines.items() if start.endswith(end)), "vs MuJoCo Warp")}, name
    planners = {("RoboKit planning", "G1 carrying"): "RoboKit: G1 box carrying", ("RoboKit planning", "G1 climbing"): "RoboKit: G1 climbing",
                ("RoboKit planning", "Go2 jumping"): "RoboKit: Go2 jumping", ("mbrl-lib planning", "pusher"): "mbrl-lib: pusher",
                ("mbrl-lib planning", "cart-pole"): "mbrl-lib: cart-pole"}  # fmt: skip
    found = {}
    for name, start in planners.items():
        models, numbers, bases = zip(*bars.pop(name))
        assert models == ("acceleration model", "increment model") and set(bases) == {"vs MuJoCo Warp"}, name
        assert list(numbers) == row("docs/speed.md", start), name
        found.setdefault(name[0], []).append(list(map(float, numbers)))
    robokit, mbrl = (list(zip(*found[f"{name} planning"])) for name in ("RoboKit", "mbrl-lib"))
    assert row("README.md", "RoboKit, planning") == [f"{min(v)} to {max(v)}" for v in robokit]
    assert row("README.md", "mbrl-lib, planning") == [f"{min(v)} and {max(v)}" for v in mbrl]
    front, speed = (" ".join(read(p).split()) for p in ("README.md", "docs/speed.md"))
    (pair, scenes) = re.search(
        r"a step is ([\d.]+) times faster than the simulator's for two G1s and ([\d.]+) times for HDMI's scenes", front
    ).groups()
    for scene, x in (("HDMI's scenes", scenes), ("G1 boxing", pair)):
        assert bars.pop(("Transformer NDM", scene)) == [(f"{m} model", x, "vs Isaac Lab + MuJoCo-Warp") for m in ("acceleration", "increment")], scene
    ((model, piano, base),) = bars.pop(("NDM simulation", "Wuji piano"))
    assert (model, base) == ("SuperTrack's model", "vs MuJoCo Warp") and f"-{piano}× MuJoCo Warp across four seed-0 models" in speed
    assert not bars


def test_the_networks_sizes_are_the_same_everywhere():
    """A page says which sizes it means, the default ones or those of the results, and every page has the numbers of docs/world_models.md's table."""
    (table,) = [t for t in tables(read("docs/world_models.md")) if "Trans" in t[0][-1] and "MLP" in t[0][1]]
    size = {visible(r[0]): [visible(c).rstrip("¹") for c in r[1:]] for r in table[1:]}
    default, one, two, muscles = (size[name] for name in ("the G1 at the default size", "LAFAN1", "two G1s", "the muscle character"))
    page = {
        name: " ".join(read(f"docs/{name}.md").split())
        for name in ("world_models", "algorithms", "findings", "rigidformer_and_mlp", "rigidformer_backbone")
    }
    st, sm, rf, _ = default
    for name, words in (
        ("world_models", f"at this default size {st} M parameters in SuperTrack's model, {sm} M in SuperMimic's."),
        ("world_models", f"{rf} M parameters at the default size"),
        ("algorithms", f"| parameters at the default size | {st} M (SuperTrack), {sm} M (SuperMimic) | {rf} M |"),
        ("rigidformer_backbone", f"| RF-S (default) | 128 / 3 / 4 | {rf} M |"),
        ("rigidformer_backbone", f"| {st} M (SuperTrack), {sm} M (SuperMimic) |"),
        ("algorithms", "| parameters in the LAFAN1 results | {} M (SuperTrack), {} M (SuperMimic) | {} M (SuperTrack), {} M (SuperMimic) |".format(*one)),
        ("findings", f"at the default sizes a tenth of the MLP's parameters, in the 3 h configurations {one[2]} of {one[0]} M and {one[3]} of {one[1]} M)"),
        *(("rigidformer_and_mlp", f"| {scene}, {method} | {x[k + 2]} / {x[k]} M |")
          for scene, x in (("One G1", one), ("Two G1s", two)) for k, method in enumerate(("SuperTrack", "SuperMimic"))),
        ("rigidformer_backbone", "use two blocks (128 / 2 / 4): {} to {} M, beside MLPs of {} to {} M".format(
            *(f(x[k] for x in (one, two, muscles) for k in ks) for ks in ((2, 3), (0, 1)) for f in (min, max)))),
    ):  # fmt: skip
        assert page[name].count(words) == 1, (name, words)
