"""00.02: Environment setup.

Detects your operating system and which course tools are already installed (uv, Ollama,
Docker, Git), reads your optional .env file without ever printing secret values, and prints
the exact install commands for anything that is missing.

Run it with:
    uv run python modules/00-orientation/02-environment-setup/main.py
    # or
    make run-lesson LESSON=00-orientation/02-environment-setup
"""

import platform
import shutil
import sys
from pathlib import Path

from common import run_main
from common.utils import banner, show, step, table

REPO_ROOT = Path(__file__).resolve().parents[3]

# Install commands per tool and operating system (platform.system() values).
# Official sources: docs.astral.sh/uv, ollama.com/download, docs.docker.com/get-docker
INSTALL: dict[str, dict[str, str]] = {
    "uv": {
        "Darwin": "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "Linux": "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "Windows": (
            'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
        ),
    },
    "ollama": {
        "Darwin": "Download the app from https://ollama.com/download",
        "Linux": "curl -fsSL https://ollama.com/install.sh | sh",
        "Windows": "Download the installer from https://ollama.com/download",
    },
    "docker": {
        "Darwin": "Install Docker Desktop: https://docs.docker.com/get-docker/",
        "Linux": "Install Docker Engine: https://docs.docker.com/engine/install/",
        "Windows": "Install Docker Desktop: https://docs.docker.com/get-docker/",
    },
    "git": {
        "Darwin": "xcode-select --install",
        "Linux": "sudo apt install git   (or your distribution's package manager)",
        "Windows": "winget install --id Git.Git -e",
    },
}
REQUIRED = {"uv": "required", "git": "required", "ollama": "from Module 04", "docker": "optional"}
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def parse_env(text: str) -> dict[str, str]:
    """Minimal .env parser: KEY=value lines, '#' comments, optional quotes."""
    values = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def describe_value(key: str, value: str) -> str:
    """Show non-secret values; for secrets show only whether they are set."""
    if any(word in key.upper() for word in SECRET_WORDS):
        return "set (hidden)" if value else "empty"
    return value or "empty"


def main() -> None:
    banner("00.02 Environment setup")
    os_name = platform.system()

    step(1, "Detect the operating system and Python")
    show("operating system", f"{os_name} ({platform.machine()})")
    show("python running this file", sys.version.split()[0])
    show("python executable", sys.executable)
    show("inside project .venv?", Path(sys.prefix).name == ".venv")

    step(2, "Look for course tools on PATH")
    rows, missing = [], []
    for tool, need in REQUIRED.items():
        path = shutil.which(tool)
        rows.append([tool, need, "found" if path else "MISSING"])
        if not path:
            missing.append(tool)
    table(["tool", "needed", "status"], rows)

    step(3, "Install commands for missing tools")
    if not missing:
        print("  Nothing to install.")
    for tool in missing:
        command = INSTALL[tool].get(os_name, INSTALL[tool]["Linux"])
        show(tool, command)

    step(4, "Read your optional .env (secret values are never printed)")
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        print("  No .env file: the course uses the free local defaults.")
        print("  To customise: cp .env.example .env")
    else:
        for key, value in parse_env(env_file.read_text(encoding="utf-8")).items():
            show(key, describe_value(key, value))

    step(5, "Next commands")
    print("  uv sync                     # create .venv with Python 3.12 and core packages")
    print("  ollama pull qwen2.5:3b      # about 2 GB; needed from Module 04")
    print("  make doctor                 # full environment check (lesson 00.03)")


if __name__ == "__main__":
    run_main(main)
