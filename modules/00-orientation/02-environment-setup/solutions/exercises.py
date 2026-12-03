"""Reference solutions for 00.02."""

import re

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def mask_secret(value: str, visible: int = 4) -> str:
    if len(value) <= visible * 2:
        return "*" * len(value)
    return "*" * (len(value) - visible) + value[-visible:]


def parse_env_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    line = line.removeprefix("export ").lstrip()
    key, _, value = line.partition("=")
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    elif " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return key.strip(), value


def load_env_text(text: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    environ = environ or {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        parsed = parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed

        def lookup(match: re.Match[str]) -> str:
            name = match.group(1)
            return values.get(name, environ.get(name, ""))

        values[key] = _VARIABLE.sub(lookup, value)
    return values
