"""Fail if any course file names a programming language other than Python.

Run it with:
    uv run python scripts/check_language_mentions.py

Course rule: explanations compare new ideas to software engineering *concepts*, never to other
languages. The deny-list below is base64-encoded so that this script does not itself break
the rule it enforces. Decode it with `python -c "import base64; print(base64.b64decode(...))"`.
Link targets (URLs) are ignored; only readable text is checked.
"""

import base64
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".py", ".toml", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".json", ".env"}
TEXT_NAMES = {"Makefile", "Dockerfile", ".env.example", ".gitignore"}
SKIP_FILES = {"uv.lock"}

_CASE_SENSITIVE = (
    "XGJKYXZhXGIKXGJSdXN0XGIKXGJSdWJ5XGIKXGJTd2lmdFxiClxiR28gKD86bGFuZ3VhZ2V8Y29kZXxwcm9ncmFt"
    "fGRldmVsb3BlcnM/KVxiClxiRGFydFxiClxiSnVsaWFcYgpcYlNjYWxhXGIKXGJQZXJsXGIKXGJMdWFcYgpcYkVs"
    "aXhpclxiClxiRXJsYW5nXGIKXGJQSFBcYgpcYkdyb292eVxiClxiSlZNXGIKXGJNQVRMQUJcYgpcYlIgKD86bGFu"
    "Z3VhZ2V8cHJvZ3JhbW1pbmcpXGIKXGJPYmplY3RpdmUtQ1xiClxiVmlzdWFsIEJhc2ljXGIKXGJDXCtcKwpcYkMj"
    "ClxiRiMKXGJOb2RlXC4/anNcYg=="
)
_CASE_INSENSITIVE = (
    "XGJqYXZhc2NyaXB0XGIKXGJ0eXBlc2NyaXB0XGIKXGJnb2xhbmdcYgpcYmtvdGxpblxiClxiaGFza2VsbFxiClxi"
    "Y2xvanVyZVxiClxiZm9ydHJhblxiClxiY29ib2xcYgpcYmNzaGFycFxi"
)


def _decode(blob: str, flags: int) -> list[re.Pattern[str]]:
    return [re.compile(p, flags) for p in base64.b64decode(blob).decode().splitlines()]


PATTERNS = _decode(_CASE_SENSITIVE, 0) + _decode(_CASE_INSENSITIVE, re.IGNORECASE)
URL = re.compile(r"https?://\S+|\]\([^)]*\)")


def candidate_files(root: Path = REPO_ROOT) -> list[Path]:
    """Tracked and untracked-but-not-ignored files, or a directory walk outside git."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        paths = [root / p for p in listed]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = [p for p in root.rglob("*") if ".venv" not in p.parts and ".git" not in p.parts]
    return sorted(
        p
        for p in paths
        if p.is_file()
        and p.name not in SKIP_FILES
        and (p.suffix in TEXT_SUFFIXES or p.name in TEXT_NAMES)
    )


def find_mentions(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        readable = URL.sub(" ", line)
        for pattern in PATTERNS:
            if match := pattern.search(readable):
                hits.append((number, match.group(0)))
    return hits


def main(argv: list[str] | None = None) -> int:
    targets = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    files = [f for t in targets for f in (candidate_files(t) if t.is_dir() else [t])] or (
        candidate_files()
    )
    problems = 0
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        for line, word in find_mentions(text):
            problems += 1
            print(f"{shown}:{line}  '{word}'")
    print(f"\nScanned {len(files)} files: {problems} mention(s) of other programming languages.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
