from pathlib import Path

import pytest

from scripts import check_language_mentions, check_links, check_structure, doctor

# --- doctor ---------------------------------------------------------------------------


def test_python_version_check() -> None:
    assert doctor.check_python((3, 12, 7)).status == "PASS"
    result = doctor.check_python((3, 11, 9))
    assert result.status == "FAIL"
    assert "uv python install 3.12" in result.fix


def test_core_packages_check() -> None:
    assert doctor.check_core_packages(lambda name: True).status == "PASS"
    result = doctor.check_core_packages(lambda name: name != "httpx2")
    assert result.status == "FAIL" and "httpx2" in result.detail


def test_missing_groups_are_warnings_not_failures() -> None:
    results = doctor.check_groups(lambda name: False)
    assert results and all(r.status == "WARN" for r in results)
    assert any("uv sync --group mcp" in r.fix for r in results)


def test_ollama_checks() -> None:
    env = {"GENAI_OLLAMA_MODEL": "qwen2.5:3b"}
    assert doctor.check_ollama(env, None)[0].status == "WARN"
    server, model = doctor.check_ollama(env, ["qwen2.5:3b", "nomic-embed-text:latest"])
    assert (server.status, model.status) == ("PASS", "PASS")
    _, model = doctor.check_ollama(
        {"GENAI_OLLAMA_MODEL": "nomic-embed-text"}, ["nomic-embed-text:latest"]
    )
    assert model.status == "PASS"
    _, model = doctor.check_ollama(env, ["llama3.2:1b"])
    assert model.status == "WARN" and model.fix == "ollama pull qwen2.5:3b"


def test_api_keys_are_never_printed() -> None:
    secret = "sk-test-very-secret-value"
    results = doctor.check_api_keys({"OPENAI_API_KEY": secret})
    report = doctor.render(results)
    assert secret not in report
    assert "set (value hidden)" in report


def test_missing_key_fails_only_for_selected_provider() -> None:
    by_name = {r.name: r for r in doctor.check_api_keys({"GENAI_PROVIDER": "anthropic"})}
    assert by_name["ANTHROPIC_API_KEY"].status == "FAIL"
    assert by_name["OPENAI_API_KEY"].status == "WARN"


def test_exit_code_and_summary() -> None:
    ok = doctor.CheckResult("a", "PASS", "")
    warn = doctor.CheckResult("b", "WARN", "", "do x")
    fail = doctor.CheckResult("c", "FAIL", "", "do y")
    assert doctor.exit_code([ok, warn]) == 0
    assert doctor.exit_code([ok, fail]) == 1
    report = doctor.render([ok, warn, fail])
    assert "Summary: 1 pass, 1 warn, 1 fail" in report
    assert "fix: do y" in report


# --- link checker -----------------------------------------------------------------------


def test_extract_links_skips_code(tmp_path: Path) -> None:
    md = tmp_path / "lesson.md"
    md.write_text(
        "See [docs](https://docs.python.org/3/) and <https://peps.python.org/pep-0008/>.\n"
        "Inline `[not](https://ignored.example)` code.\n"
        "```\n[also ignored](https://ignored.example)\n```\n"
        "Local [file](other.md) and [anchor](#top).\n",
        encoding="utf-8",
    )
    urls = [link.url for link in check_links.extract_links(md)]
    assert urls == [
        "https://docs.python.org/3/",
        "https://peps.python.org/pep-0008/",
        "other.md",
        "#top",
    ]


def test_internal_links(tmp_path: Path) -> None:
    (tmp_path / "exists.md").write_text("x", encoding="utf-8")
    md = tmp_path / "a.md"
    md.write_text("[ok](exists.md#part) [bad](missing.md)\n", encoding="utf-8")
    assert check_links.main(["--offline", str(md)]) == 1
    md.write_text("[ok](exists.md#part)\n", encoding="utf-8")
    assert check_links.main(["--offline", str(md)]) == 0


# --- structure checker ------------------------------------------------------------------

GOOD_README = """# 01.02 — Data Structures
> Prerequisites: [01.01](../01-first/README.md) | Time: 45 min | Requires: local
> Library versions: Python 3.12

""" + "\n".join(f"## {h}\ntext\n" for h in check_structure.REQUIRED_HEADINGS)


def make_lesson(root: Path, module: str, lesson: str, readme: str) -> Path:
    folder = root / module / lesson
    (folder / "solutions").mkdir(parents=True)
    for name in ("main.py", "exercises.py", "solutions/exercises.py", "test_lesson.py"):
        (folder / name).write_text("", encoding="utf-8")
    (folder / "README.md").write_text(readme, encoding="utf-8")
    (root / module / "README.md").write_text("# Module", encoding="utf-8")
    return folder


def test_structure_accepts_good_lesson(tmp_path: Path) -> None:
    make_lesson(
        tmp_path,
        "01-python",
        "01-first",
        GOOD_README.replace("01.02", "01.01").replace("[01.01](../01-first/README.md)", "none"),
    )
    make_lesson(tmp_path, "01-python", "02-second", GOOD_README)
    assert check_structure.check_all(tmp_path) == []


def test_structure_flags_missing_heading_order_and_forward_prereq(tmp_path: Path) -> None:
    headings = list(check_structure.REQUIRED_HEADINGS)
    headings[0], headings[1] = headings[1], headings[0]
    headings.remove("Go Deeper")
    readme = GOOD_README.split("\n\n")[0] + "\n\n" + "\n".join(f"## {h}\n" for h in headings)
    readme = readme.replace("../01-first/README.md", "../03-later/README.md")
    make_lesson(tmp_path, "01-python", "02-second", readme)
    make_lesson(tmp_path, "01-python", "03-later", GOOD_README.replace("01.02", "01.03"))
    problems = "\n".join(check_structure.check_all(tmp_path))
    assert "missing heading '## Go Deeper'" in problems
    assert "out of order" in problems
    assert "is not an earlier lesson" in problems


def test_structure_flags_missing_files(tmp_path: Path) -> None:
    folder = make_lesson(tmp_path, "02-ai", "01-intro", GOOD_README.replace("01.02", "02.01"))
    (folder / "exercises.py").unlink()
    assert any("missing exercises.py" in p for p in check_structure.check_all(tmp_path))


# --- language checker -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("A Protocol is a structural interface.", False),
        ("Trust the validator, not the model.", False),
        ("Read the docs at https://example.org/java/guide", False),
        ("".join(["Ja", "va"]) + " has interfaces too.", True),
        ("Unlike " + "Type" + "Script, Python is dynamic.", True),
    ],
)
def test_language_mentions(line: str, flagged: bool) -> None:
    assert bool(check_language_mentions.find_mentions(line)) is flagged
