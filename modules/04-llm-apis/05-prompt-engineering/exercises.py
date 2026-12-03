"""04.05 exercises: prompt templates and output parsing. Run the checks with:

uv run pytest modules/04-llm-apis/05-prompt-engineering --target=exercises
"""


# Exercise 1 (easy)
def render(template: str, **values: str) -> str:
    """Fill {name} placeholders in template. Raise KeyError naming any placeholder without a
    value, and ValueError naming any value that has no placeholder (catches typos in both).
    Use str.format semantics: "{{" and "}}" are literal braces.
    Hint: string.Formatter().parse(template).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def parse_choice(reply: str, choices: list[str]) -> str | None:
    """Extract which choice the model picked from a free-text reply:
    1. a line like "Answer: X" or "Category: X" (case-insensitive) wins if X is a choice;
    2. otherwise the choice that appears earliest in the text, matching whole words only
       ("returns" must not match inside "nonreturnsable"), case-insensitive;
    3. otherwise None. Treat "_" and " " as equivalent ("product defect" == "product_defect").
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def pick_few_shot(pool: list[tuple[str, str]], per_label: int, query: str) -> list[tuple[str, str]]:
    """Choose few-shot examples for a query: for each label in the pool (labels sorted
    alphabetically), take the `per_label` examples sharing the most lowercase words with the
    query (ties: original pool order). Return them grouped by label, in that label order.
    Dynamic example selection like this often beats a fixed example list.
    """
    raise NotImplementedError("TODO: exercise 3")
