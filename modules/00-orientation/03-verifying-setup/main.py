"""00.03: Verifying your setup.

Runs the same checks as `make doctor`, then explains what the results mean for the course:
which modules you can start now and which fixes unlock the rest.

Run it with:
    uv run python modules/00-orientation/03-verifying-setup/main.py
    # or
    make run-lesson LESSON=00-orientation/03-verifying-setup
"""

from common import run_main
from common.utils import banner, show, step, table
from scripts import doctor

# What each module needs beyond the core packages: dependency groups plus local services.
MODULE_NEEDS: dict[str, list[str]] = {
    "00": [],
    "01": ["group:python"],
    "02": ["group:ml"],
    "03": ["group:nlp"],
    "04": ["group:llm", "ollama"],
}


def ready_modules(results: list[doctor.CheckResult]) -> list[str]:
    """Modules (from MODULE_NEEDS) whose requirements all PASS."""
    passing = {r.name for r in results if r.status == "PASS"}
    # Group checks are named like "Group 'python'"; pull out the group name.
    have = {"group:" + name.split("'")[1] for name in passing if name.startswith("Group '")}
    if "Ollama server" in passing and "Ollama model" in passing:
        have.add("ollama")
    if "Core packages" not in passing:
        return []
    return [m for m, needs in MODULE_NEEDS.items() if all(n in have for n in needs)]


def main() -> None:
    banner("00.03 Verifying your setup")

    step(1, "Run every doctor check")
    results = doctor.run_checks()
    print(doctor.render(results))

    step(2, "Group the results")
    for status in ("FAIL", "WARN", "PASS"):
        names = [r.name for r in results if r.status == status]
        show(f"{status} ({len(names)})", ", ".join(names) or "none")

    step(3, "What you can start right now")
    ready = ready_modules(results)
    show("ready modules", ", ".join(ready) if ready else "none: fix the FAIL lines first")
    blockers = [[r.name, r.fix] for r in results if r.status == "FAIL"]
    if blockers:
        table(["blocking check", "fix"], blockers)

    step(4, "Exit code")
    code = doctor.exit_code(results)
    show("make doctor would exit with", f"{code} ({'ok' if code == 0 else 'something failed'})")
    print("  CI systems and scripts read this exit code; 0 means success.")


if __name__ == "__main__":
    run_main(main)
