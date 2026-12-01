"""Preserve dollar-delimited TeX before mdBook parses Markdown.

Block math becomes raw HTML; inline math uses HTML entities so Markdown cannot
interpret TeX underscores, backslashes, or punctuation. Code stays untouched.
Only the Python standard library is needed, including in the Pages build.
"""

import html
import json
import re
import sys


FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
DISPLAY = re.compile(r" {0,3}\$\$[ \t]*(?:\n|$)")
INLINE = re.compile(
    r"(?P<code>(?P<ticks>`+)(?!`)[\s\S]*?(?<!`)(?P=ticks)(?!`))"
    r"|(?P<math>(?<![\\$])\$(?!\$)(?P<tex>(?:\\.|[^\\$\n])+?)\$(?!\$))"
)


def protect_inline(text):
    def replace(match):
        if match.group("code") is not None:
            return match.group(0)
        # Entities are decoded as text, after Markdown's emphasis/escape parsing.
        tex = "\\(" + match.group("tex") + "\\)"
        encoded = "".join(f"&#{ord(char)};" for char in tex)
        return f'<span class="math-inline">{encoded}</span>'

    return INLINE.sub(replace, text)


def protect_math(content):
    lines = content.splitlines(keepends=True)
    output = []
    prose = []
    index = 0

    def flush_prose():
        output.append(protect_inline("".join(prose)))
        prose.clear()

    while index < len(lines):
        line = lines[index]
        fence = FENCE.match(line)
        if fence:
            flush_prose()
            marker = fence.group(1)
            closing = re.compile(
                r" {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*$"
            )
            output.append(line)
            index += 1
            while index < len(lines):
                line = lines[index]
                output.append(line)
                index += 1
                if closing.fullmatch(line.rstrip("\n")):
                    break
            continue

        if DISPLAY.fullmatch(line):
            end = index + 1
            while end < len(lines) and not DISPLAY.fullmatch(lines[end]):
                end += 1
            if end == len(lines):
                raise ValueError("Unclosed $$ math block")
            flush_prose()
            tex = html.escape("".join(lines[index + 1:end]).rstrip("\n"))
            output.append(f'<div class="math-display">\n\\[\n{tex}\n\\]\n</div>\n')
            index = end + 1
            continue

        if line.startswith(("    ", "\t")):
            flush_prose()
            output.append(line)
        else:
            prose.append(line)
        index += 1

    flush_prose()
    return "".join(output)


def process_sections(sections):
    for section in sections:
        chapter = section.get("Chapter") if isinstance(section, dict) else None
        if chapter is None:
            continue
        try:
            chapter["content"] = protect_math(chapter["content"])
        except ValueError as error:
            raise ValueError(f'{chapter["name"]}: {error}') from error
        process_sections(chapter.get("sub_items", []))


def process_book(book):
    # mdBook 0.5 calls the top-level list "items"; 0.4 used "sections".
    sections = book["items"] if "items" in book else book["sections"]
    process_sections(sections)
    return book


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "supports":
        sys.exit(0 if sys.argv[2:] == ["html"] else 1)
    _, book = json.load(sys.stdin)
    json.dump(process_book(book), sys.stdout, ensure_ascii=False)
