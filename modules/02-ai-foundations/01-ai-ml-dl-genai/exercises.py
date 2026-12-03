"""02.01 exercises: rules vs. learning. Run the checks with:

uv run pytest modules/02-ai-foundations/01-ai-ml-dl-genai --target=exercises
"""


# Exercise 1 (easy)
def which_approach(description: str) -> str:
    """Classify a system description as "rules", "ml", "deep_learning", or "generative".

    Use these keyword cues (check in this order, first match wins):
      "generates" or "writes"        -> "generative"
      "neural" or "layers"           -> "deep_learning"
      "learned" or "trained"         -> "ml"
      anything else                  -> "rules"
    Matching is case-insensitive.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def learn_keywords(examples: list[tuple[str, str]], per_label: int = 3) -> dict[str, list[str]]:
    """ "Learn" rules from data: for each label, return the `per_label` words that appear in
    the most examples of that label but in NO example of any other label.
    Words are lowercase runs of letters (re.findall(r"[a-z]+", text.lower())).
    Count each word at most once per example. Ties: alphabetical. Labels sorted alphabetically.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def evaluate(predict: object, examples: list[tuple[str, str]]) -> dict[str, float]:
    """Score a classifier function `predict(text) -> label` on (text, label) pairs.
    Return {"accuracy": ..., "<label>_recall": ...} for every label in `examples`,
    where recall = correctly predicted examples of that label / all examples of that label.
    """
    raise NotImplementedError("TODO: exercise 3")
