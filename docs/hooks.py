"""MkDocs hooks (mkdocs.yml ``hooks``), applied to every page's Markdown before it is rendered; the files are unchanged.

- A relative link from a page to a repository file outside docs/ (``../README.md``, ``../ndm_gym/worldmodels/accel.py``)
  points at that file on GitHub, so the pages keep the links that work in the repository.
- ``[a] [b]`` outside code is two bracketed texts in these pages, not a reference link (which mkdocstrings' cross-reference
  lookup would try to resolve): the second bracket is escaped.
- A line ``{{ readme "Title" }}`` is replaced by the README's section ``## Title`` (``readme_section``), so that a page
  carries what the README carries (the contributors) without a second copy to keep up to date.

``on_nav`` makes the sections' overview pages their sections' own pages (navigation.indexes) without renaming them to index.md.

``on_page_content`` prepares the rendered tables for narrow screens (``narrow_tables``). A table of short texts stays a
table there and is marked so, with what keeps its numbers whole. Any other table is marked too, each of its cells carries
its column's heading and its long code chips get their places to break, so that the style sheet (stylesheets/tables.css)
can show its rows as blocks; a column of short values under a short heading is marked to keep each value beside its
heading, and a column of numbers carries the width it needs to keep each number on its heading's line.
"""

import math
import os
import re
from html import unescape

OVERVIEWS = {
    "tasks.md",
    "tasks/lafan1.md",
    "tasks/hoi.md",
    "tasks/muscles.md",
    "libuipc.md",
    "world_models.md",
    "algorithms.md",
}
LINK = re.compile(r"\]\((\.\./[^)\s#]+)(#[^)\s]*)?\)")
FENCE = re.compile(r"^\s*(```|~~~)")
README = re.compile(r'^\{\{ readme "([^"\n]+)" \}\}$', re.M)
RELATIVE = re.compile(r"\]\((?!https?://|mailto:|#)([^)\s#]+)(#[^)\s]*)?\)")  # a link to a file of the repository
ANCHOR = re.compile(r"\]\((#[^)\s]*)\)")  # a link to another section of the README
MEDIA = re.compile(r'src="(docs/media/[\w/-]+\.webp)"')  # the one relative HTML path a section may hold (no ``..``)
OWN = re.compile(r'<\w+\s(?:[^>]*\s)?(?:name|id)="([^"]+)"')  # an anchor a section defines
TABLE = re.compile(r"<table>(\s*<thead>\s*<tr>)(.*?)(</tr>\s*</thead>\s*<tbody>)(.*?)(</tbody>\s*</table>)", re.S)  # Markdown's, mkdocstrings'
HEADING = re.compile(r"<th([^>]*)>(.*?)</th>", re.S)
ROW = re.compile(r"<tr[^>]*>.*?</tr>", re.S)
CELL = re.compile(r"<td([^>]*)>(.*?)</td>", re.S)
CHIP = re.compile(r"<pre\b.*?</pre>|<code>(.*?)</code>", re.S)  # a code chip; a code block is matched whole and passed over
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r" (?![^<>]*>)")  # a space of the text, not one inside a tag
LONG_CHIP = 30  # a code chip of up to this many characters fits one line of a phone 320 px wide
BREAK = re.compile(r"<br\s*/?>")
MARKUP = re.compile(r"(<[^>]+>|&[#\w]+;)")  # a tag or an entity, between the pieces of a text
BLOCK = re.compile(r"<(?:pre|img|video|ul|ol|p|div|details|blockquote)\b")  # what a narrow column cannot hold
NAME = re.compile(r"(?<=[a-z]{3})(?=[A-Z][a-z]{3})")  # the place inside a name of two words: SuperTrack, SuperMimic
AFTER = re.compile(r"(?<=[-–])(?=[A-Za-z])")  # where a browser may break a word: after a hyphen or a dash, before a letter; not after a slash
VALUE = re.compile(r"(?:\d[\d.,]* )?± \d[\d.,]*")  # a value with its spread, 0.83 ± 0.01, or a spread that stands alone
SPREAD = re.compile(r"± \d[\d.,]*")  # a spread with its sign: ± 0.01
WHOLE = r'<span data-narrow="whole">\g<0></span>'  # what keeps a match on one line of a narrow screen
NARROW_COLUMNS = 4  # more columns do not stand side by side on a phone
NARROW_LINE = 45  # characters of a table's type in one line of a phone 320 px wide: 286 px for the cells, 6.4 px a character
NARROW_SIDES = 1.2  # a cell's two sides there, in characters
NARROW_LINES = 3  # the most lines a cell may take there
WIDER = ((360, 51.0), (390, 55.5))  # wider phones: the width in px and the characters in one line of a table there (326 and 356 px)
WIDER_SIDES = 1.65  # a cell's two sides from 340 px on, in characters
SMALL = 0.92  # a character of small type (<sub>, 12 px) beside one of the table's type (13 px)
BOLD = 1.1  # a character of bold type (a heading's, <strong>) beside one of the table's type
CODE = 1.15  # a character of a code chip beside one of the table's type
BLOCK_LABEL = 17  # characters of a line in the heading column of a table shown as blocks: 124 px of the headings' type, 14 px
BLOCK_VALUE = 19  # characters of a line beside that column on a phone 320 px wide: 151 px of the blocks' type, 16 px
BLOCK_BOX = 3.5  # characters less in a folded section (<details>), whose box takes 26 px of the line
BLOCK_LINES = 2  # lines that a heading may take in its column; lines of its own (<br>) that a value beside it may have
JOINER = "&#8288;"  # a word joiner: no line is broken where it stands
BLOCK_SMALL = 0.875  # the small type (a heading's, a <sub>'s) beside the blocks' type: 14 px beside 16 px
BLOCK_GAP = 0.8  # em of the blocks' type between a heading and the number on its line
BLOCK_BOLD = 1.05  # the width of a number in bold type beside its width in plain type: digits are 2 % wider, a minus sign or a comma more
ALIKE = (  # what the headings of a family of columns differ in: such columns of numbers change their form together (``narrow_tables``)
    re.compile(r"\d+"),  # a run of digits: "8 frames", "16 frames", "32 frames"
    re.compile(r"SuperTrack|SuperMimic|RWM"),  # a method's name: the two algorithms' columns, and a further method's beside them
    re.compile(r"MLP|RigidFormer|Transformer"),  # a network's name
)
# fmt: off
ADVANCE = {  # the advance widths of the pages' type (Roboto) in hundredths of an em, rounded up, each with its characters
    18: "'", 20: ",", 22: ";", 24: "j", 25: " :il|\u00a0", 26: "!", 27: ".[]·", 28: "-I", 31: "`", 32: '"', 33: "t", 34: "r{}", 35: "()f",
    37: "¹²³", 38: "°", 42: "/\\^", 44: "*", 46: "_", 48: "?y", 49: "v", 50: "xz", 51: "<k≤", 52: "s", 53: ">ce≥", 54: "L±×", 55: "=a",
    56: "FJhnu†", 57: "$+0123456789Ebdgopqµμ≈", 58: "−", 60: "STZ", 61: "Y", 62: "#R", 63: "&BKX", 64: "PV", 65: "U", 66: "ACD–", 67: "…", 68: "~",
    69: "GOQ", 72: "HN", 74: "%", 76: "w", 79: "—", 88: "Mm", 89: "W", 90: "@",
}
# fmt: on
WIDTH = {ch: n / 100 for n, chars in ADVANCE.items() for ch in chars}
WIDEST = 1.0  # em that a character counts which the table does not hold
DETAILS = re.compile(r"<details\b")


def on_nav(nav, config, files):
    from mkdocs.structure.pages import Page  # here, so that tests/test_docs.py reads the sections without MkDocs

    class _OverviewPage(Page):
        is_index = True  # what the theme's navigation.indexes reads

    def walk(items):
        for item in items:
            if item.is_section:
                if item.children[0].is_page and item.children[0].file.src_uri in OVERVIEWS:
                    item.children[0].__class__ = _OverviewPage
                walk(item.children)

    walk(nav.items)
    return nav


def readme_section(title: str, root: str, page_dir: str, repo_url: str) -> str:
    """The README's section ``## title`` without its heading, for a page in ``page_dir``: a link to a file of the repository
    is made relative to the page (a page of the site stays one; any other file then goes to GitHub, as the pages' own
    ``../`` links do), and a link to another section of the README points at the README on GitHub, while a link to an
    anchor the section itself defines (``name`` or ``id``) stays in the page. An HTML image of docs/media (WebP, which
    the site does not copy) is loaded from the repository's main branch, as the pages' own images are. Markdown inside
    ``<details>`` is rendered (md_in_html). A missing section, a missing image and HTML with any other relative path
    (which would not be rewritten) are errors."""
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        parts = re.split(r"^## (.+)\n", f.read(), flags=re.M)
    sections = dict(zip(parts[1::2], parts[2::2]))
    if title not in sections:
        raise KeyError(f"the README has no section '## {title}' (its sections: {sorted(sections)})")

    def media(m):
        if not os.path.isfile(os.path.join(root, m.group(1))):
            raise FileNotFoundError(f"the README's section '## {title}' shows {m.group(1)}, which is not in the repository")
        return f'src="{repo_url.replace("//github.com/", "//raw.githubusercontent.com/")}/main/{m.group(1)}"'

    # the old anchors of the next section stand in the lines above its heading
    body = re.sub(r'(\s*<a name="[^"]*"></a>)+\s*$', "", sections[title])
    body = MEDIA.sub(media, body.strip("\n"))
    if re.search(r'(src|href)="(?!https?://|#)', body):
        raise ValueError(f"the README's section '## {title}' holds HTML with a relative path, which a page of the site cannot include")
    own = set(OWN.findall(body))
    body = body.replace("<details>", '<details markdown="1">')
    body = RELATIVE.sub(lambda m: f"]({os.path.relpath(os.path.join(root, m.group(1)), page_dir)}{m.group(2) or ''})", body)
    return ANCHOR.sub(lambda m: m.group(0) if m.group(1)[1:] in own else f"]({repo_url}{m.group(1)})", body)


def cell_lines(html: str, heading: bool = False, names: bool = False, whole: re.Pattern = VALUE) -> list:
    """A cell's text as a browser breaks it: its lines (``<br>`` ends one), each a list of the pieces that stay whole as
    ``(length, gap)``, ``gap`` 1 after a space and 0 at a break place inside a word: after a hyphen or a dash that a
    letter follows (``AFTER``), at a ``<wbr>``, and with ``names`` inside a name of two words (``NAME``). A code chip is
    one piece with what touches it, its spaces included, and so is what ``whole`` matches in the text. Lengths are in
    characters of the table's type: an entity is one, a tag none; a character of small type (``<sub>``) counts
    ``SMALL``, one of bold type (a ``heading``'s, ``<strong>``) ``BOLD`` times as much, one of a chip ``CODE``, and a
    chip's two sides are one character more."""
    lines, code, small, bold = [], 0, 0, int(heading)
    for line in BREAK.split(html):
        pieces, length, spaced = [], 0.0, False
        for i, part in enumerate(MARKUP.split(line)):
            if i % 2 and part.startswith("<"):
                code += part.startswith("<code") - part.startswith("</code")
                small += part.startswith("<sub") - part.startswith("</sub")
                bold += part.startswith(("<strong", "<b>", "<b ")) - part.startswith(("</strong", "</b>"))
                length += part.startswith("<code")
                text = "\u200b" if part.startswith("<wbr") and not code else ""
            elif code:
                text = unescape(part)
            else:
                text = whole.sub(lambda m: m.group(0).replace(" ", "\u00a0"), unescape(part))
                text = AFTER.sub("\u200b", text)
                text = NAME.sub("\u200b", text) if names else text
            for ch in text:
                if ch == "\u200b" or (ch in " \t\r\n" and not code):
                    if length:
                        pieces.append((length, int(spaced and bool(pieces))))
                        length, spaced = 0.0, False
                    spaced = spaced or ch != "\u200b"
                else:
                    length += CODE if code else (SMALL if small else 1.0) * (BOLD if bold else 1.0)
        if length:
            pieces.append((length, int(spaced and bool(pieces))))
        lines.append(pieces)
    return lines


def lines_taken(pieces: list, width: float) -> int:
    """The lines that a line's pieces fill in a column ``width`` characters wide, set one after the other."""
    n, used = 1, 0.0
    for length, gap in pieces:
        if used and used + gap + length > width + 1e-9:
            n, used = n + 1, length
        else:
            used += gap + length
    return n


def stays_a_table(
    headings: list, rows: list, whole: re.Pattern = VALUE, names: bool = False, line: float = NARROW_LINE, sides: float = NARROW_SIDES
) -> bool:
    """Whether a table (the HTML of its headings and of its rows' cells) is short enough to stay a table on a narrow
    screen: at most ``NARROW_COLUMNS`` columns, text alone in its cells (``BLOCK``), and, set in a line of ``line``
    characters (the narrowest phone's, if none is given) with what ``whole`` matches unbroken and, with ``names``, its
    headings' names free to break inside, no part beyond the line and no cell over ``NARROW_LINES`` lines. The columns
    are set as a browser sets them: each takes ``sides`` characters for its cells' sides and at least its longest piece;
    what is left is shared in proportion to what each column lacks to hold its longest line unbroken."""
    cells = headings + [c for r in rows for c in r]
    if len(headings) > NARROW_COLUMNS or any(BLOCK.search(c) for c in cells):
        return False
    columns = [[cell_lines(headings[k], True, names, whole)] + [cell_lines(r[k], False, False, whole) for r in rows] for k in range(len(headings))]
    narrowest = [max((length for cell in col for line in cell for length, _ in line), default=0.0) for col in columns]
    widest = [max(sum(length + gap for length, gap in line) for cell in col for line in cell) for col in columns]
    room = line - sides * len(columns)
    if sum(narrowest) > room:
        return False
    share = 1.0 if sum(widest) <= room else (room - sum(narrowest)) / (sum(widest) - sum(narrowest))
    widths = [low + (high - low) * share for low, high in zip(narrowest, widest)]
    return all(sum(lines_taken(line, width) for line in cell) <= NARROW_LINES for col, width in zip(columns, widths) for cell in col)


def heading_fits(text: str) -> bool:
    """Whether a heading's text fits the heading column of a table shown as blocks: at most ``BLOCK_LINES`` lines of
    ``BLOCK_LABEL`` characters, broken at its spaces alone."""
    words = [(len(word), int(k > 0)) for k, word in enumerate(text.split(" "))]
    return all(length <= BLOCK_LABEL for length, _ in words) and lines_taken(words, BLOCK_LABEL) <= BLOCK_LINES


def stands_beside(html: str, room: float) -> bool:
    """Whether a value (a cell's HTML) is short enough to stand beside its heading in a table shown as blocks: text alone
    (``BLOCK``) in at most ``BLOCK_LINES`` lines of its own (``<br>``), each of at most ``room`` characters, counted as
    ``cell_lines`` counts them. So the screen breaks no such value."""
    lines = cell_lines(html)
    return not BLOCK.search(html) and len(lines) <= BLOCK_LINES and all(sum(length + gap for length, gap in line) <= room for line in lines)


def advance(text: str) -> float:
    """The width of a text set on one line in the pages' type, in em: its characters' advance widths (``ADVANCE``) added
    up; a character that the table does not hold counts ``WIDEST``."""
    return sum(WIDTH.get(ch, WIDEST) for ch in text)


def number_lines(html: str) -> list:
    """The widths of a number's own lines (a cell's HTML, broken at ``<br>``) in a table shown as blocks, in em of the
    blocks' type: its characters' advance widths in the pages' type (``advance``), bold type (``<strong>``, ``<b>``)
    ``BLOCK_BOLD`` times and small type (``<sub>``) ``BLOCK_SMALL`` times as wide. White space counts as a browser sets
    it: a run as one space, none at a line's ends. An empty list when the value is no number in this sense: it has more
    than ``BLOCK_LINES`` lines or holds any other tag (a code chip, a picture, a link)."""
    lines, bold, small = [[]], 0, 0
    for i, part in enumerate(re.split(r"(<[^>]+>)", html)):
        if i % 2:
            tag = re.match(r"<(/?)(\w+)", part)
            name, step = (tag.group(2), -1 if tag.group(1) else 1) if tag else ("", 0)
            if name == "br":
                lines.append([])
            elif name in ("strong", "b"):
                bold += step
            elif name == "sub":
                small += step
            else:
                return []
            continue
        scale = (BLOCK_BOLD if bold else 1.0) * (BLOCK_SMALL if small else 1.0)
        for ch in unescape(part):
            if ch not in " \t\n\r\f":
                lines[-1].append((ch, scale))
            elif lines[-1] and lines[-1][-1][0] != " ":
                lines[-1].append((" ", scale))
    if len(lines) > BLOCK_LINES:
        return []
    return [sum(WIDTH.get(ch, WIDEST) * scale for ch, scale in (line[:-1] if line and line[-1][0] == " " else line)) for line in lines]


def family(label: str) -> str:
    """What a heading (its text) has in common with the headings of its family: the text with each match of a pattern of
    ``ALIKE`` replaced by that pattern's mark. Two columns whose headings give the same are of one family."""
    for mark, pattern in enumerate(ALIKE):
        label = pattern.sub(chr(mark), label)
    return label


def in_text(html: str, pattern: re.Pattern, replacement) -> str:
    """A cell's HTML with ``pattern`` replaced in its text (by a string or a function, as ``re.sub`` takes them):
    outside tags, entities and code chips."""
    out, code = [], 0
    for i, part in enumerate(MARKUP.split(html)):
        if i % 2:
            code += part.startswith("<code") - part.startswith("</code")
        elif not code:
            part = pattern.sub(replacement, part)
        out.append(part)
    return "".join(out)


def value_marks(m: re.Match) -> str:
    """A value (``VALUE``) in a ``<span data-narrow="value">`` around its marked spread; a spread that stands alone gets
    its own mark and no more."""
    spread = SPREAD.sub(WHOLE, m.group(0))
    return spread if m.group(0).startswith("±") else f'<span data-narrow="value">{spread}</span>'


def narrow_tables(html: str) -> str:
    """The page's HTML with its tables prepared for narrow screens: the tables that Markdown renders, and those of
    mkdocstrings, which have the same form. A table with a head of two or more columns is marked.

    A table of short texts (``stays_a_table``) gets ``data-narrow="table"`` and stays a table there, changed no more
    than it needs: the rule is tried on the table as it stands, then with its headings' names free to break, then with
    its values apart from their spreads, then with both. In all its cells a value with its spread (``VALUE``) is put in
    a ``<span data-narrow="whole">``, which keeps the two on one line there; with the values apart, the span holds the
    spread with its sign (``SPREAD``), which then stands under its value where a column is narrow. With the names free,
    the headings get a ``<wbr>`` inside each name of two words (``NAME``), so that on a narrow screen a column of
    numbers need not be as wide as the name above it. The cells' text is not touched.

    The rule is tried for the narrowest phone. Where it puts the values apart, the table also gets ``data-whole-from``:
    the first of the wider phones (``WIDER``, its width in px) on which the table is short enough with whole values, if
    there is one. Each value is then in a ``<span data-narrow="value">`` around its marked spread (``value_marks``),
    and from that width on the two stay on one line again.

    Any other table gets ``data-narrow="blocks"``, and each of its cells after the row's first gets its column's heading
    as ``data-label`` (the heading's text, tags removed) around a ``<div>`` that holds the cell's content; an empty cell
    and a cell under an empty heading stay as they are. A column looks the same in all blocks of its table. A column of
    numbers (its heading is set to the right, and every value is a number as ``number_lines`` takes it) gets
    ``data-narrow="line"`` on its cells, and each cell's ``<div>`` gets, as ``--narrow-line`` in its style, the width
    that the column needs on one line, in em of the blocks' type and rounded up: the heading (its text's ``advance`` in
    its type, ``BLOCK_SMALL`` of the blocks'), the gap (``BLOCK_GAP``) and the column's widest value. Where a block's
    line is at least that wide, the style sheet sets the heading at the left of the line and the number at its right
    edge; where the line is shorter, the number stands under its heading, at the same edge. So the reader's screen
    decides, and for all blocks of a column alike. Columns of numbers of one table whose headings are equal once each
    match of a pattern of ``ALIKE`` is replaced by that pattern's mark (``family``) are a family: columns that differ
    in a run of digits ("8 frames", "16 frames"), in a method's name (the two algorithms' columns) or in a network's
    name. A family shares one width, that of its widest heading and its widest value, so its numbers stand on their
    headings' lines together or under them together. A table's two columns of numbers, where it has no third, share
    the larger of their two widths in the same way, family or not: a reader sets them against each other in every
    block. Of the other columns, one whose heading
    fits the heading column (``heading_fits``: at most ``BLOCK_LINES`` lines of ``BLOCK_LABEL`` characters) and whose
    every value is short (``stands_beside``: its own lines, at most ``BLOCK_LINES``, of at most ``BLOCK_VALUE``
    characters, ``BLOCK_BOX`` less inside a folded section) gets ``data-narrow="beside"`` on its cells, and each value
    stands beside its heading, behind a heading column of one width; in any other column each value stands under its
    heading. The label of a heading beside its values holds a word joiner (``JOINER``) where a browser would break a
    word (``AFTER``), so that the heading breaks at its spaces alone, as ``heading_fits`` counts it.
    On a narrow screen a code chip stays in one piece. So a chip of more than ``LONG_CHIP``
    characters in such a table gets a ``<wbr>`` after each of its spaces, the places where it may break (a command
    breaks between its words, not after the ``--`` of an option); if one of its words is itself that long, it gets
    ``data-narrow="lines"`` instead and breaks as on a wide screen. A code block in a cell is not a chip.

    On a wide screen none of this shows. A table written in HTML (with attributes, or without a head) is not touched.
    Errors: a row with another number of cells than the head; in a table shown as blocks, a heading after the first
    that holds a link or a picture, which its text before the cells could not carry."""

    def table(m):
        headings = HEADING.findall(m.group(2))
        if len(headings) < 2:
            return m.group(0)
        if "<table" in m.group(4):
            raise ValueError("a table inside a table's cell cannot be shown on a narrow screen")
        rows = ROW.findall(m.group(4))
        for r in rows:
            if len(CELL.findall(r)) != len(headings):
                raise ValueError(f"a table row has {len(CELL.findall(r))} cells under {len(headings)} headings: {r[:200]}")
        heads, cells = [text for _, text in headings], [[text for _, text in CELL.findall(r)] for r in rows]
        for whole, names in ((VALUE, False), (VALUE, True), (SPREAD, False), (SPREAD, True)):
            if stays_a_table(heads, cells, whole, names):
                wider = next((px for px, line in WIDER if whole is SPREAD and stays_a_table(heads, cells, VALUE, names, line, WIDER_SIDES)), None)
                pattern, mark = (VALUE, value_marks) if wider else (whole, WHOLE)
                head = HEADING.sub(lambda h: f"<th{h.group(1)}>{in_text(h.group(2), NAME, '<wbr>')}</th>", m.group(2)) if names else m.group(2)
                head = HEADING.sub(lambda h: f"<th{h.group(1)}>{in_text(h.group(2), pattern, mark)}</th>", head)
                body = CELL.sub(lambda c: f"<td{c.group(1)}>{in_text(c.group(2), pattern, mark)}</td>", m.group(4))
                since = f' data-whole-from="{wider}"' if wider else ""
                return f'<table data-narrow="table"{since}>{m.group(1)}{head}{m.group(3)}{body}{m.group(5)}'
        for _, text in headings[1:]:
            if re.search(r"<(?:a|img)\b", text):
                raise ValueError(f"a table heading after the first holds a link or a picture, which a narrow screen cannot show: {text[:200]}")
        labels = [" ".join(TAG.sub("", re.sub(r"<br\s*/?>", " ", text)).split()).replace('"', "&quot;") for _, text in headings]
        folded = len(DETAILS.findall(m.string, 0, m.start())) > m.string.count("</details>", 0, m.start())
        room = BLOCK_VALUE - BLOCK_BOX * folded
        short = [all(stands_beside(r[k], room) for r in cells) for k in range(len(labels))]  # an empty cell is short
        widths = [[number_lines(r[k]) for r in cells] for k in range(len(labels))]
        line = [k > 0 and "text-align: right" in attrs and all(widths[k]) for k, (attrs, _) in enumerate(headings)]
        kin = [family(unescape(label)) for label in labels]
        widest = {}  # a family's widest heading and widest value, in em of the blocks' type
        for k, label in enumerate(labels):
            if line[k]:
                head, value = widest.get(kin[k], (0.0, 0.0))
                widest[kin[k]] = max(head, BLOCK_SMALL * advance(unescape(label))), max([value, *sum(widths[k], [])])
        need = [math.ceil((sum(widest[kin[k]]) + BLOCK_GAP) * 100 - 1e-7) / 100 if line[k] else 0.0 for k in range(len(labels))]  # rounded up
        pair = [k for k in range(len(labels)) if line[k]]
        if len(pair) == 2:  # the table's only two columns of numbers: the larger of their two widths for both
            need[pair[0]] = need[pair[1]] = max(need[pair[0]], need[pair[1]])
        beside = [not line[k] and heading_fits(unescape(label)) and short[k] for k, label in enumerate(labels)]
        labels = [AFTER.sub(JOINER, label) if beside[k] else label for k, label in enumerate(labels)]

        def row(r):
            column = iter(range(len(labels)))

            def cell(c):
                k = next(column)
                if k == 0 or not labels[k] or not c.group(2).strip():
                    return c.group(0)
                mark = ' data-narrow="line"' if line[k] else ' data-narrow="beside"' if beside[k] else ""
                width = f' style="--narrow-line: {need[k]:.2f}em"' if line[k] else ""
                return f'<td{c.group(1)} data-label="{labels[k]}"{mark}><div{width}>{c.group(2)}</div></td>'

            return CELL.sub(cell, r.group(0))

        def chip(c):
            if c.group(1) is None:  # a code block
                return c.group(0)
            text = unescape(TAG.sub("", c.group(1)))
            if len(text) <= LONG_CHIP:
                return c.group(0)
            if max(map(len, text.split(" "))) > LONG_CHIP:
                return f'<code data-narrow="lines">{c.group(1)}</code>'
            return f"<code>{SPACE.sub(' <wbr>', c.group(1))}</code>"

        return CHIP.sub(chip, f'<table data-narrow="blocks">{m.group(1)}{m.group(2)}{m.group(3)}{ROW.sub(row, m.group(4))}{m.group(5)}')

    return TABLE.sub(table, html)


def on_page_content(html, page, config, files):
    return narrow_tables(html)


def on_page_markdown(markdown, page, config, files):
    root = os.path.dirname(config["config_file_path"])
    docs = os.path.relpath(config["docs_dir"], root)
    page_dir = os.path.join(root, docs, os.path.dirname(page.file.src_uri))
    markdown = README.sub(lambda m: readme_section(m.group(1), root, page_dir, config["repo_url"].rstrip("/")), markdown)

    def github(m):
        target = os.path.normpath(os.path.join(docs, os.path.dirname(page.file.src_uri), m.group(1)))
        if target == docs or target.startswith(docs + os.sep):
            return m.group(0)  # a page or file of the site: MkDocs resolves and checks it
        if not os.path.exists(os.path.join(root, target)):
            raise FileNotFoundError(f"{page.file.src_uri} links to {m.group(1)}, which is not in the repository")
        kind = "tree" if os.path.isdir(os.path.join(root, target)) else "blob"
        return f"]({config['repo_url'].rstrip('/')}/{kind}/main/{target}{m.group(2) or ''})"

    out, fenced = [], False
    for line in LINK.sub(github, markdown).split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced and "] [" in line:  # outside inline code: the even parts between backticks
            line = "`".join(p.replace("] [", "] \\[") if i % 2 == 0 else p for i, p in enumerate(line.split("`")))
        out.append(line)
    return "\n".join(out)
