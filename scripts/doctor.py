"""Environment doctor: checks everything the course needs and prints a PASS/WARN/FAIL report.

Run it with:
    make doctor
    # or
    uv run python scripts/doctor.py

FAIL means something every lesson needs is broken. WARN means an optional piece is missing;
each WARN says which modules need it. API key values are never printed.
The script uses only the standard library, so it works even before dependencies are installed.
"""

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
Status = Literal["PASS", "WARN", "FAIL"]

CORE_PACKAGES = ["pydantic", "pydantic_settings", "httpx", "dotenv"]

# Dependency group -> (modules that need it, import names that prove it is installed).
GROUPS: dict[str, tuple[str, list[str]]] = {
    "python": ("01", ["fastapi", "numpy", "pandas"]),
    "ml": ("02", ["sklearn", "torch"]),
    "nlp": ("03, 05", ["tiktoken", "transformers", "sentence_transformers"]),
    "llm": ("04+", ["ollama", "openai", "anthropic"]),
    "vector": ("05, 06", ["faiss", "chromadb", "rank_bm25"]),
    "rag": ("06", ["pypdf", "bs4"]),
    "agents": ("07-09", ["langgraph"]),
    "mcp": ("10", ["mcp"]),
    "a2a": ("11", ["a2a"]),
    "ops": ("12, 14", ["opentelemetry"]),
    "finetune": ("13", ["peft", "datasets"]),
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    fix: str = ""


def load_env() -> dict[str, str]:
    """Environment variables, with values from .env filling any gaps (real env wins)."""
    values: dict[str, str] = {}
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    return values


def is_installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


# --- individual checks ------------------------------------------------------------------
def check_python(version: tuple[int, int, int] | None = None) -> CheckResult:
    major, minor, micro = version or sys.version_info[:3]
    text = f"{major}.{minor}.{micro}"
    if (major, minor) == (3, 12):
        return CheckResult("Python version", "PASS", text)
    return CheckResult(
        "Python version",
        "FAIL",
        f"{text} (the course targets 3.12)",
        "Run 'uv python install 3.12' then 'make setup'; uv picks 3.12 from .python-version.",
    )


def check_virtualenv(prefix: str | None = None) -> CheckResult:
    prefix = prefix or sys.prefix
    if Path(prefix).resolve() == (REPO_ROOT / ".venv").resolve():
        return CheckResult("Project environment", "PASS", ".venv is active")
    return CheckResult(
        "Project environment",
        "WARN",
        f"running from {prefix}, not the project's .venv",
        "Run commands through uv: 'uv run python ...' or 'make doctor'.",
    )


def check_uv() -> CheckResult:
    if path := shutil.which("uv"):
        return CheckResult("uv", "PASS", path)
    return CheckResult(
        "uv",
        "FAIL",
        "not found on PATH",
        "Install uv: https://docs.astral.sh/uv/getting-started/installation/",
    )


def check_core_packages(installed: Callable[[str], bool] = is_installed) -> CheckResult:
    missing = [p for p in CORE_PACKAGES if not installed(p)]
    if not missing:
        return CheckResult("Core packages", "PASS", ", ".join(CORE_PACKAGES))
    return CheckResult(
        "Core packages", "FAIL", f"missing: {', '.join(missing)}", "Run 'make setup'."
    )


def check_groups(installed: Callable[[str], bool] = is_installed) -> list[CheckResult]:
    results = []
    for group, (modules, imports) in GROUPS.items():
        missing = [m for m in imports if not installed(m)]
        name = f"Group '{group}'"
        if not missing:
            results.append(CheckResult(name, "PASS", f"installed (Module {modules})"))
        else:
            results.append(
                CheckResult(
                    name,
                    "WARN",
                    f"not installed (needed for Module {modules})",
                    f"When you reach Module {modules.split(',')[0].rstrip('+')}: "
                    f"uv sync --group {group}",
                )
            )
    return results


def fetch_ollama_models(host: str, timeout: float = 3.0) -> list[str] | None:
    """Model names served by Ollama, or None if the server is unreachable."""
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=timeout) as resp:
            payload = json.load(resp)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return [m.get("name", "") for m in payload.get("models", [])]


def check_ollama(env: dict[str, str], models: list[str] | None) -> list[CheckResult]:
    host = env.get("GENAI_OLLAMA_HOST", "http://localhost:11434")
    model = env.get("GENAI_OLLAMA_MODEL", "qwen2.5:3b")
    if models is None:
        return [
            CheckResult(
                "Ollama server",
                "WARN",
                f"not reachable at {host} (needed from Module 04 unless you use a cloud provider)",
                "Install from https://ollama.com/download, then start it with 'ollama serve'.",
            )
        ]
    results = [CheckResult("Ollama server", "PASS", f"reachable at {host}")]
    names = set(models) | {m.removesuffix(":latest") for m in models}
    if model in names:
        results.append(CheckResult("Ollama model", "PASS", model))
    else:
        results.append(
            CheckResult("Ollama model", "WARN", f"'{model}' is not pulled", f"ollama pull {model}")
        )
    return results


def check_api_keys(env: dict[str, str]) -> list[CheckResult]:
    provider = env.get("GENAI_PROVIDER", "ollama")
    results = []
    for name, key in (("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")):
        label = f"{key}"
        if env.get(key):
            # Never print any part of the key.
            results.append(CheckResult(label, "PASS", "set (value hidden)"))
        elif provider == name:
            results.append(
                CheckResult(
                    label,
                    "FAIL",
                    f"GENAI_PROVIDER={name} but the key is missing",
                    f"Add {key} to .env, or set GENAI_PROVIDER=ollama.",
                )
            )
        else:
            results.append(
                CheckResult(
                    label, "WARN", "not set (optional, paid)", "Only needed to try cloud models."
                )
            )
    return results


def check_docker() -> CheckResult:
    if not shutil.which("docker"):
        return CheckResult(
            "Docker",
            "WARN",
            "not installed (needed for 05.04, 10.06, 12.02, 14.04, capstone)",
            "Install Docker Desktop or Docker Engine: https://docs.docker.com/get-docker/",
        )
    try:
        running = (
            subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
        )
    except (subprocess.TimeoutExpired, OSError):
        running = False
    if running:
        return CheckResult("Docker", "PASS", "daemon is running")
    return CheckResult("Docker", "WARN", "installed but the daemon is not running", "Start Docker.")


def check_gpu(installed: Callable[[str], bool] = is_installed) -> CheckResult:
    if installed("torch"):
        import torch

        if torch.cuda.is_available():
            return CheckResult("GPU", "PASS", f"CUDA: {torch.cuda.get_device_name(0)}")
        if torch.backends.mps.is_available():
            return CheckResult("GPU", "PASS", "Apple MPS")
    elif shutil.which("nvidia-smi"):
        return CheckResult("GPU", "PASS", "NVIDIA driver found (install the 'ml' group to use it)")
    return CheckResult(
        "GPU",
        "WARN",
        "none detected (only 13.02 full-scale fine-tuning needs one)",
        "Use the free Colab path in lesson 13.02.",
    )


# --- report -----------------------------------------------------------------------------
def run_checks() -> list[CheckResult]:
    env = load_env()
    results = [check_python(), check_uv(), check_virtualenv(), check_core_packages()]
    results += check_groups()
    host = env.get("GENAI_OLLAMA_HOST", "http://localhost:11434")
    results += check_ollama(env, fetch_ollama_models(host))
    results += check_api_keys(env)
    results += [check_docker(), check_gpu()]
    return results


def render(results: list[CheckResult]) -> str:
    lines = ["GenAI: Zero to Agents: environment check", f"Platform: {platform.platform()}", ""]
    for r in results:
        lines.append(f"  {r.status:<4}  {r.name:<22} {r.detail}")
        if r.fix and r.status != "PASS":
            lines.append(f"  {'':<4}  {'':<22} fix: {r.fix}")
    counts = {s: sum(r.status == s for r in results) for s in ("PASS", "WARN", "FAIL")}
    lines.append("")
    lines.append(f"Summary: {counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail")
    lines.append(
        "Ready to start the course." if counts["FAIL"] == 0 else "Fix the FAIL lines above first."
    )
    return "\n".join(lines)


def exit_code(results: list[CheckResult]) -> int:
    return 1 if any(r.status == "FAIL" for r in results) else 0


def main() -> int:
    results = run_checks()
    print(render(results))
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
