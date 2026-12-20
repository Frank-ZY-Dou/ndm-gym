"""The pages of the documentation site that include sections of the README (docs/hooks.py's ``{{ readme "Title" }}``)
against the README as it is, without MkDocs: every included section exists, its links lead to files of the repository,
and its HTML holds no path the site could not load."""

import importlib.util
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
URL = "https://github.com/Frank-ZY-Dou/ndm-gym"

spec = importlib.util.spec_from_file_location("docs_hooks", os.path.join(DOCS, "hooks.py"))
hooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hooks)


def test_pages_include_the_readme():
    included = {}
    for page in ("speed.md", "leaderboard.md", "index.md"):
        with open(os.path.join(DOCS, page), encoding="utf-8") as f:
            titles = hooks.README.findall(f.read())
        assert titles, page
        for title in titles:
            body = included[title] = hooks.readme_section(title, REPO, DOCS, URL)
            assert not re.search(r'(src|href)="(?!https?://|#)', body)
            for path, _ in hooks.RELATIVE.findall(body):
                assert os.path.exists(os.path.join(DOCS, path)), (title, path)

    speed = included["⚡ Speed"]
    assert f'src="{URL.replace("github.com", "raw.githubusercontent.com")}/main/docs/media/speedups.webp"' in speed
    assert "](#speedup-tables)" in speed and 'name="speedup-tables"' in speed  # the jump stays in the page
    assert "](../benchmarks/steel/results.md)" in speed  # on_page_markdown then sends it to GitHub
    people = included["🤝 Contributors"]
    assert "avatars.githubusercontent.com" in people and '<details markdown="1">' in people and "<details>" not in people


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
