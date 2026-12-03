"""Check every link in every Markdown file and report the broken ones.

Run it with:
    make links                                   # internal + external links
    uv run python scripts/check_links.py --offline   # only relative links (no network)

Prints `file:line  status  url` for each broken link and exits 1 if any are broken.
Links inside fenced code blocks are ignored. A 429 (rate limited) is reported as a warning,
because it says nothing about whether the page exists.
"""

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", ".git", ".cache", "node_modules", ".pytest_cache", ".ruff_cache", ".kiro"}

INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
SKIP_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "example.com", "your-")
USER_AGENT = "Mozilla/5.0 (compatible; genai-zero-to-agents-link-check/1.0)"


@dataclass(frozen=True)
class Link:
    file: Path
    line: int
    url: str


def markdown_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.md") if not any(part in SKIP_DIRS for part in p.parts))


def extract_links(path: Path) -> list[Link]:
    links: list[Link] = []
    in_fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        line = re.sub(r"`[^`]*`", "", line)  # ignore inline code spans
        for match in [*INLINE_LINK.finditer(line), *AUTOLINK.finditer(line)]:
            links.append(Link(path, number, match.group(1)))
    return links


def is_external(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def check_internal(link: Link) -> str | None:
    """Return an error string if a relative link points to a missing file."""
    target, _ = urldefrag(link.url)
    if not target or target.startswith(("mailto:", "#")):
        return None
    resolved = (link.file.parent / target).resolve()
    return None if resolved.exists() else "missing file"


async def check_external(urls: list[str], concurrency: int = 8) -> dict[str, str]:
    """Return {url: status} where status is 'ok', 'rate-limited', or an error description."""
    import httpx2

    semaphore = asyncio.Semaphore(concurrency)
    results: dict[str, str] = {}

    async with httpx2.AsyncClient(
        follow_redirects=True, timeout=20, headers={"User-Agent": USER_AGENT}
    ) as client:

        async def probe(url: str) -> None:
            async with semaphore:
                status = "error"
                for attempt in range(3):
                    try:
                        response = await client.head(url)
                        if (
                            response.status_code in (403, 404, 405, 501)
                            or response.status_code >= 500
                        ):
                            # Many servers reject HEAD; confirm with GET before calling it broken.
                            response = await client.get(url)
                        code = response.status_code
                        if code < 400:
                            status = "ok"
                        elif code == 429:
                            status = "rate-limited"
                        else:
                            status = f"HTTP {code}"
                        break
                    except httpx2.HTTPError as exc:
                        status = type(exc).__name__
                        await asyncio.sleep(1 + attempt)
                results[url] = status

        await asyncio.gather(*(probe(u) for u in urls))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--offline", action="store_true", help="only check relative links")
    parser.add_argument("paths", nargs="*", type=Path, help="files or folders (default: repo)")
    args = parser.parse_args(argv)

    files: list[Path] = []
    for p in args.paths or [REPO_ROOT]:
        files += markdown_files(p) if p.is_dir() else [p]
    links = [link for f in files for link in extract_links(f)]

    broken: list[tuple[Link, str]] = []
    warnings: list[tuple[Link, str]] = []
    external: list[Link] = []
    for link in links:
        if is_external(link.url):
            if not any(h in link.url for h in SKIP_HOSTS):
                external.append(link)
        elif (error := check_internal(link)) is not None:
            broken.append((link, error))

    if external and not args.offline:
        statuses = asyncio.run(check_external(sorted({link.url for link in external})))
        for link in external:
            status = statuses[link.url]
            if status == "rate-limited":
                warnings.append((link, status))
            elif status != "ok":
                broken.append((link, status))

    for link, status in [*broken, *warnings]:
        try:
            shown = link.file.resolve().relative_to(REPO_ROOT)
        except ValueError:
            shown = link.file
        print(f"{shown}:{link.line}  {status}  {link.url}")
    checked = len(links) if not args.offline else len(links) - len(external)
    print(
        f"\nChecked {checked} links in {len(files)} files: "
        f"{len(broken)} broken, {len(warnings)} warnings."
    )
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
