from types import ModuleType

from scripts.doctor import CheckResult

GB = 1024**3


def results(*pairs: tuple[str, str]) -> list[CheckResult]:
    return [CheckResult(name, status, "detail", "fix it") for name, status in pairs]


def test_ready_modules(lesson):
    main = lesson("main.py")
    base = [("Core packages", "PASS"), ("Group 'python'", "PASS"), ("Group 'ml'", "WARN")]
    assert main.ready_modules(results(*base)) == ["00", "01"]
    with_ollama = [
        *base,
        ("Group 'llm'", "PASS"),
        ("Ollama server", "PASS"),
        ("Ollama model", "PASS"),
    ]
    assert main.ready_modules(results(*with_ollama)) == ["00", "01", "04"]
    assert main.ready_modules(results(("Core packages", "FAIL"))) == []


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 4] Exit code" in out
    assert "Summary:" in out


def test_count_by_status(exercises: ModuleType):
    assert exercises.count_by_status([]) == {"PASS": 0, "WARN": 0, "FAIL": 0}
    rs = results(("a", "PASS"), ("b", "PASS"), ("c", "FAIL"))
    assert exercises.count_by_status(rs) == {"PASS": 2, "WARN": 0, "FAIL": 1}


def test_check_free_disk(exercises: ModuleType):
    def fake(gb_free: float):
        return lambda path: exercises.DiskUsage(500 * GB, 0, int(gb_free * GB))

    ok = exercises.check_free_disk(min_gb=10, usage=fake(52.34))
    assert (ok.name, ok.status) == ("Free disk", "PASS")
    assert "52.3 GB free" in ok.detail
    low = exercises.check_free_disk(min_gb=10, usage=fake(3))
    assert low.status == "WARN"
    assert "3.0 GB free" in low.detail
    assert "ollama rm" in low.fix


def test_to_markdown(exercises: ModuleType):
    rs = [
        CheckResult("Python version", "PASS", "3.12.7", "ignored"),
        CheckResult("Docker", "WARN", "not running", "Start Docker."),
        CheckResult("Core packages", "FAIL", "missing: httpx2 | pydantic", "Run 'make setup'."),
    ]
    md = exercises.to_markdown(rs)
    lines = md.splitlines()
    assert lines[0] == "| Status | Check | Detail | Fix |"
    assert lines[2] == "| FAIL | Core packages | missing: httpx2 \\| pydantic | Run 'make setup'. |"
    assert lines[3].startswith("| WARN | Docker")
    assert lines[4] == "| PASS | Python version | 3.12.7 |  |"
    assert md.endswith("\n")
