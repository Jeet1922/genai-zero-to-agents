"""Run lesson main.py files and save their output, to verify that lessons really run.

Run it with:
    uv run python scripts/run_lessons.py --module 01
    uv run python scripts/run_lessons.py --lesson 01-python-for-developers/01-pythons-mental-model

Each run's combined stdout/stderr is written to outputs/<module>/<lesson>.txt and echoed.
Exits 1 if any lesson exits non-zero (or times out).
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULES_DIR = REPO_ROOT / "modules"
OUTPUTS_DIR = REPO_ROOT / "outputs"


def find_lessons(module: str | None, lesson: str | None) -> list[Path]:
    if lesson:
        return [MODULES_DIR / lesson]
    pattern = f"{module}-*/[0-9][0-9]-*/main.py" if module else "[0-9][0-9]-*/[0-9][0-9]-*/main.py"
    return sorted(p.parent for p in MODULES_DIR.glob(pattern))


def run(lesson_dir: Path, timeout: int) -> tuple[int, str, float]:
    start = time.perf_counter()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [sys.executable, str(lesson_dir / "main.py")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        output, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        output, code = partial + f"\n[timed out after {timeout}s]", 124
    return code, output, time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", help="two-digit module number, e.g. 01")
    parser.add_argument("--lesson", help="path under modules/, e.g. 06-rag/01-rag-from-scratch")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)

    lessons = find_lessons(args.module, args.lesson)
    failures = 0
    for lesson_dir in lessons:
        name = lesson_dir.relative_to(MODULES_DIR).as_posix()
        code, output, seconds = run(lesson_dir, args.timeout)
        target = OUTPUTS_DIR / f"{name}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output, encoding="utf-8")
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"::group::{name}  {status}  {seconds:.1f}s")
        print(output)
        print("::endgroup::")
        failures += code != 0
    print(f"\nRan {len(lessons)} lesson(s): {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
