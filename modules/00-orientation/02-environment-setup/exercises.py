"""00.02 exercises: handling configuration safely. Run the checks with:

uv run pytest modules/00-orientation/02-environment-setup --target=exercises
"""


# Exercise 1 (easy)
def mask_secret(value: str, visible: int = 4) -> str:
    """Hide all but the last `visible` characters of a secret, e.g. for logs.

    mask_secret("sk-abc123456789") == "***********6789"   (same length as the input)
    Values of length <= visible * 2 are fully masked, so short secrets do not leak.
    mask_secret("") == ""
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def parse_env_line(line: str) -> tuple[str, str] | None:
    """Parse one .env line into (key, value), or None for blanks and comments.

    Handle: surrounding whitespace, an optional leading "export ", matching single or double
    quotes around the value, and trailing " # comment" on unquoted values.
        parse_env_line('export GENAI_PROVIDER="openai"') == ("GENAI_PROVIDER", "openai")
        parse_env_line("GENAI_REQUEST_TIMEOUT_S=60  # seconds") == ("GENAI_REQUEST_TIMEOUT_S", "60")
        parse_env_line("# just a comment") is None
    Lines without "=" are also None.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def load_env_text(text: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Parse a whole .env file with parse_env_line, then apply two rules:

    1. Later lines win over earlier lines with the same key.
    2. `${NAME}` inside a value is replaced by NAME's value: first from keys defined
       earlier in this file, else from `environ`, else by an empty string.

        load_env_text("HOST=localhost\\nURL=http://${HOST}:11434") ==
            {"HOST": "localhost", "URL": "http://localhost:11434"}
    Hint: re.sub with a function as the replacement.
    """
    raise NotImplementedError("TODO: exercise 3")
