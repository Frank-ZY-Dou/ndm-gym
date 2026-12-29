"""The README and the documentation's pages, without MkDocs: the front page stays short and its tables narrow, a value is bold only
where the runs separate, every link leads to a file and a heading that exist, the addresses of the README's former sections still
work, the commands name options, modules and files the repository has, and the front page's numbers stand on the pages it links.
Also docs/hooks.py's ``{{ readme "Title" }}``, with which a page carries a section of the README."""

import functools
import glob
import importlib.util
import os
import re
import subprocess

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
    """A cell's words as the page shows them."""
    cell = re.sub(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", cell)))
    return re.sub(r"\*\*|(?<!\w)\*|\*(?!\w)|`", "", cell).replace("&nbsp;", " ").strip()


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
    """The px a cell needs: its longest word. A line may break at a space, after a hyphen, at <br> and <wbr>; <sub> is 12 px, the rest 16."""
    cell, least = re.sub(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)", r"\1", cell), 0
    for k, part in enumerate(re.split(r"<sub>(.*?)</sub>", cell)):
        width = dict(zip(LETTERS + "\u00a0", map(int, (BOLD if bold or "**" in part else REGULAR).split() + ["26"])))
        part = re.sub(r"\*\*|<[^>]+>", "", re.sub(r"<w?br\s*/?>", " ", part)).replace("&nbsp;", "\u00a0")
        for word in re.split(r"[ \n]+|(?<=-)", part):
            least = max(least, sum(width.get(c, 60) for c in word) * (12 if k % 2 else 16) / 100)
    return least


def test_the_front_page_fits_a_phone():
    """GitHub leaves a table 294 px on a screen of 360 px, and lets a wider one scroll sideways. A cell's padding is 26 px, a line 1 px."""
    assert round(least_width("**[pose error](a.md)**, mm&nbsp;↓<br><sub>± 0.003</sub>")) == 45
    for rows in tables(read("README.md")):
        columns = [max(least_width(row[k], bold=row is rows[0]) for row in rows[:1] + rows[2:]) for k in range(len(rows[0]))]
        assert sum(columns) + 27 * len(columns) + 1 < 295, (rows[0], columns)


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
