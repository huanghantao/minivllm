"""Regression cases for TeX surviving the tutorial's Markdown build."""

import html

from scripts.mdbook_math import process_book, process_sections, protect_math


def test_attention_subscripts_survive_markdown_preprocessing():
    tex = r"\mathrm{out}_1 = a_{1,0}V_{\text{我}} + a_{1,1}V_{\text{爱}}"
    rendered = protect_math(f"Before\n\n$$\n{tex}\n$$\n\nAfter\n")
    assert f"\\[\n{tex}\n\\]" in html.unescape(rendered)
    assert rendered.startswith('Before\n\n<div class="math-display">')
    assert rendered.endswith("</div>\n\nAfter\n")


def test_inline_tex_preserves_subscripts_and_backslashes():
    rendered = protect_math(r"Compare $a_i + b_j$ with $\frac{1}{\sqrt{d}}$.")
    assert "\\(a_i + b_j\\)" in html.unescape(rendered)
    assert r"\(\frac{1}{\sqrt{d}}\)" in html.unescape(rendered)
    assert "_" not in rendered
    assert "\\" not in rendered


def test_code_dollars_and_escaped_dollars_stay_literal():
    sources = [
        "```bash\necho $HOME $PATH\n$$\n```\n",
        "~~~~python\ntext = '$a_i$'\n~~~~~\n",
        "    echo $HOME $PATH\n",
        "Use `$a_i$`, ``$x$ and `backticks` ``, and \\$5.\n",
    ]
    for source in sources:
        assert protect_math(source) == source


def test_alignment_line_breaks_and_html_characters_are_preserved():
    tex = "\\begin{aligned}\na_i &= b_j \\\\\nx &< y\n\\end{aligned}"
    rendered = protect_math(f"$$\n{tex}\n$$\n")
    assert "&amp;" in rendered
    assert "&lt;" in rendered
    assert tex in html.unescape(rendered)


def test_subchapters_are_processed_without_changing_other_content():
    child = {"name": "Child", "content": "$a_i$", "sub_items": []}
    parent = {"name": "Parent", "content": "Plain text", "sub_items": [{"Chapter": child}]}
    sections = ["Separator", {"PartTitle": "Week 2"}, {"Chapter": parent}]
    process_sections(sections)
    assert parent["content"] == "Plain text"
    assert "\\(a_i\\)" in html.unescape(child["content"])


def test_current_and_legacy_mdbook_protocols():
    for key in ("items", "sections"):
        chapter = {"name": "Math", "content": "$a_i$", "sub_items": []}
        book = {key: [{"Chapter": chapter}]}
        assert process_book(book) is book
        assert "\\(a_i\\)" in html.unescape(chapter["content"])
