"""Reference solutions for 04.05."""

import re
from string import Formatter


def render(template: str, **values: str) -> str:
    fields = {name for _, name, _, _ in Formatter().parse(template) if name}
    if missing := fields - values.keys():
        raise KeyError(f"missing values for: {sorted(missing)}")
    if unused := values.keys() - fields:
        raise ValueError(f"no placeholder for: {sorted(unused)}")
    return template.format(**values)


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def parse_choice(reply: str, choices: list[str]) -> str | None:
    text = _norm(reply)
    by_norm = {_norm(c): c for c in choices}
    if match := re.search(r"(?:answer|category)\s*:\s*([a-z ]+)", text):
        picked = match.group(1).strip()
        if picked in by_norm:
            return by_norm[picked]
    hits = []
    for norm, original in by_norm.items():
        if m := re.search(rf"\b{re.escape(norm)}\b", text):
            hits.append((m.start(), original))
    return min(hits)[1] if hits else None


def pick_few_shot(pool: list[tuple[str, str]], per_label: int, query: str) -> list[tuple[str, str]]:
    query_words = set(re.findall(r"[a-z]+", query.lower()))
    chosen: list[tuple[str, str]] = []
    for label in sorted({lbl for _, lbl in pool}):
        candidates = [(i, ex) for i, ex in enumerate(pool) if ex[1] == label]
        candidates.sort(
            key=lambda item: (
                -len(query_words & set(re.findall(r"[a-z]+", item[1][0].lower()))),
                item[0],
            )
        )
        chosen += [ex for _, ex in candidates[:per_label]]
    return chosen
