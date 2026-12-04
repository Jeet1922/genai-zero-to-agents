"""Reference solutions for 06.03."""

import re
from collections import Counter
from collections.abc import Sequence

HEADING = re.compile(r"^(#{1,6}) (.*)$")
LINE_END_HYPHEN = re.compile(r"([a-z])-[ \t]*\n[ \t]*([a-z])")


def _key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def strip_repeated_lines(pages: Sequence[str], min_fraction: float = 0.5) -> list[str]:
    if len(pages) < 2:
        return list(pages)
    on_pages = Counter(
        key for page in pages for key in {_key(line) for line in page.splitlines() if line.strip()}
    )
    repeated = {key for key, count in on_pages.items() if count / len(pages) > min_fraction}
    return [
        "\n".join(
            line.strip()
            for line in page.splitlines()
            if line.strip() and _key(line) not in repeated
        )
        for page in pages
    ]


def dehyphenate(text: str) -> str:
    return LINE_END_HYPHEN.sub(r"\1\2", text)


def markdown_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    sections: list[tuple[tuple[str, ...], list[str]]] = [((), [])]
    stack: list[tuple[int, str]] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            sections[-1][1].append(line)
            continue
        match = None if in_fence else HEADING.match(line)
        if match is None:
            sections[-1][1].append(line)
            continue
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).rstrip("# ").strip()))
        sections.append((tuple(heading for _, heading in stack), []))
    return [(path, "\n".join(lines).strip()) for path, lines in sections if "".join(lines).strip()]
