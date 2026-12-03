"""03.08 exercises: the losses behind each training stage. Run the checks with:

uv run pytest modules/03-language-models/08-how-llms-are-trained --target=exercises
"""


# Exercise 1 (easy)
def masked_mean_loss(token_losses: list[float], mask: list[int]) -> float:
    """SFT loss: the mean of token_losses over positions where mask == 1.
    Raise ValueError if lengths differ or no position is unmasked.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def preference_loss(r_chosen: float, r_rejected: float) -> float:
    """Bradley-Terry reward-model loss: -ln(sigmoid(r_chosen - r_rejected)).
    Compute it stably for large margins: for x = r_chosen - r_rejected, the loss is
    ln(1 + e^(-x)); use math.log1p and handle large negative x without overflow.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def dpo_loss(
    policy_chosen: float,
    policy_rejected: float,
    ref_chosen: float,
    ref_rejected: float,
    beta: float = 0.1,
) -> float:
    """Direct Preference Optimization loss for one pair, from total log-probabilities:
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    loss = -ln(sigmoid(margin)), computed stably (reuse exercise 2's idea).
    """
    raise NotImplementedError("TODO: exercise 3")
