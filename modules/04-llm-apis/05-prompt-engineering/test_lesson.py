from types import ModuleType

import pytest

from common.llm import FakeLLM


def test_parse_label(lesson):
    m = lesson("main.py")
    assert m.parse_label("Reasoning: it's about a charge.\nCategory: billing") == "billing"
    assert m.parse_label("This looks like a Product Defect issue.") == "product_defect"
    assert m.parse_label("I am not sure.") is None


def test_evaluate_with_scripted_model(lesson):
    m = lesson("main.py")
    labels = [label for _, label in m.EVAL_SET]
    perfect = FakeLLM([f"Category: {label}" for label in labels])
    assert m.evaluate(perfect, m.PROMPTS["4 + think step by step"])["accuracy"] == 1.0


def test_main_runs(lesson, capsys):
    lesson("main.py").main(provider=FakeLLM())
    assert "[Step 3]" in capsys.readouterr().out


def test_render(exercises: ModuleType):
    assert (
        exercises.render("Classify: {text} as {{json}}", text="late box")
        == "Classify: late box as {json}"
    )
    with pytest.raises(KeyError):
        exercises.render("Hi {name}")
    with pytest.raises(ValueError):
        exercises.render("Hi {name}", name="Ada", nmae="typo")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Category: Product Defect", "product_defect"),
        ("answer:returns", "returns"),
        ("It is about billing, not shipping.", "billing"),
        ("Category: weather. But really shipping.", "shipping"),
        ("nonreturnsable item", None),
        ("no idea", None),
    ],
)
def test_parse_choice(exercises: ModuleType, reply, expected):
    assert (
        exercises.parse_choice(reply, ["shipping", "returns", "billing", "product_defect"])
        == expected
    )


def test_pick_few_shot(exercises: ModuleType):
    pool = [
        ("tracking stuck", "shipping"),
        ("box never arrived at my house", "shipping"),
        ("charged twice", "billing"),
        ("extra charge on my card", "billing"),
    ]
    picked = exercises.pick_few_shot(pool, 1, "my box arrived damaged and there is an extra charge")
    assert picked == [
        ("extra charge on my card", "billing"),
        ("box never arrived at my house", "shipping"),
    ]
