from types import ModuleType

import pytest


def test_split_is_disjoint_and_complete(lesson):
    m = lesson("main.py")
    train, test = m.load_split()
    assert len(train) + len(test) == 500
    assert not {t["ticket_id"] for t in train} & {t["ticket_id"] for t in test}


def test_learned_model_beats_rules(lesson):
    m = lesson("main.py")
    train, test = m.load_split()
    model = m.WordWeightModel().fit([m.text_of(t) for t in train], [t["category"] for t in train])
    labels = [t["category"] for t in test]
    ml = m.accuracy([model.predict(m.text_of(t)) for t in test], labels)
    rules = m.accuracy([m.rule_classify(m.text_of(t)) for t in test], labels)
    assert ml > 0.85
    assert ml >= rules


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 4]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A model that writes reply drafts", "generative"),
        ("A neural network with 12 layers", "deep_learning"),
        ("Fraud scores learned from past chargebacks", "ml"),
        ("If the order total exceeds $500, flag it", "rules"),
        ("A network TRAINED on images", "ml"),
    ],
)
def test_which_approach(exercises: ModuleType, text, expected):
    assert exercises.which_approach(text) == expected


EXAMPLES = [
    ("Tracking shows delivered", "shipping"),
    ("Tracking stuck in transit", "shipping"),
    ("Charged twice on my card", "billing"),
    ("Invoice for my card payment", "billing"),
    ("My card was charged and the package is delivered", "billing"),
]


def test_learn_keywords(exercises: ModuleType):
    learned = exercises.learn_keywords(EXAMPLES, per_label=2)
    assert list(learned) == ["billing", "shipping"]
    assert learned["billing"] == ["card", "my"]
    assert learned["shipping"] == ["tracking", "in"]


def test_evaluate(exercises: ModuleType):
    def always_billing(text: str) -> str:
        return "billing"

    scores = exercises.evaluate(always_billing, EXAMPLES)
    assert scores == {"accuracy": 0.6, "billing_recall": 1.0, "shipping_recall": 0.0}
