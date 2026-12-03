from types import ModuleType

import pytest


def test_parse_env_and_secret_hiding(lesson):
    main = lesson("main.py")
    parsed = main.parse_env("# comment\nGENAI_PROVIDER=openai\nOPENAI_API_KEY='sk-live-123'\n")
    assert parsed == {"GENAI_PROVIDER": "openai", "OPENAI_API_KEY": "sk-live-123"}
    assert main.describe_value("OPENAI_API_KEY", "sk-live-123") == "set (hidden)"
    assert main.describe_value("GENAI_PROVIDER", "openai") == "openai"


def test_every_tool_has_install_commands_for_each_os(lesson):
    main = lesson("main.py")
    for tool in main.REQUIRED:
        assert set(main.INSTALL[tool]) == {"Darwin", "Linux", "Windows"}


def test_main_runs_and_never_prints_secrets(lesson, capsys, monkeypatch, tmp_path):
    main = lesson("main.py")
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-supersecret\n", encoding="utf-8")
    monkeypatch.setattr(main, "REPO_ROOT", tmp_path)
    main.main()
    out = capsys.readouterr().out
    assert "[Step 5] Next commands" in out
    assert "sk-ant-supersecret" not in out
    assert "set (hidden)" in out


@pytest.mark.parametrize(
    ("secret", "masked"),
    [
        ("sk-abc123456789", "***********6789"),
        ("short", "*****"),
        ("", ""),
        ("12345678", "********"),
    ],
)
def test_mask_secret(exercises: ModuleType, secret: str, masked: str):
    assert exercises.mask_secret(secret) == masked


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('export GENAI_PROVIDER="openai"', ("GENAI_PROVIDER", "openai")),
        ("GENAI_REQUEST_TIMEOUT_S=60  # seconds", ("GENAI_REQUEST_TIMEOUT_S", "60")),
        ("  OPENAI_API_KEY = 'sk-x'  ", ("OPENAI_API_KEY", "sk-x")),
        ('GREETING="hello # not a comment"', ("GREETING", "hello # not a comment")),
        ("EMPTY=", ("EMPTY", "")),
        ("# just a comment", None),
        ("", None),
        ("NO_EQUALS_SIGN", None),
    ],
)
def test_parse_env_line(exercises: ModuleType, line: str, expected):
    assert exercises.parse_env_line(line) == expected


def test_load_env_text(exercises: ModuleType):
    text = "HOST=localhost\nURL=http://${HOST}:11434\nHOST=ollama.internal\nHOME_DIR=${HOME}/x\n"
    assert exercises.load_env_text(text, {"HOME": "/home/ada"}) == {
        "HOST": "ollama.internal",
        "URL": "http://localhost:11434",
        "HOME_DIR": "/home/ada/x",
    }
    assert exercises.load_env_text("A=${MISSING}") == {"A": ""}
