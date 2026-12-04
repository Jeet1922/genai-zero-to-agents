from types import ModuleType

import pytest

WARRANTY = """# Warranty Policy

Harbor & Pine stands behind its gear. This policy explains coverage.

## Coverage periods by product

| Product | Coverage period |
|---|---|
| Ridgeline 2P Tent | Lifetime |

### Tents

Poles are covered for 5 years.

## How to file a claim

Gather proof of purchase.
Take clear photos of the defect.
"""


def test_lesson_chunkers(lesson):
    m = lesson("main.py")
    words = " ".join(f"w{i}" for i in range(100))
    assert [len(c.split()) for c in m.fixed_size("T", words, 40)] == [40, 40, 20]
    overlapped = m.fixed_overlap("T", words, 40)
    assert overlapped[1].split()[0] == "w32"  # 20% of 40 = 8 words shared
    assert m.split_sentences("Mileage is $0.70 per mile. Fuel is not covered.") == [
        "Mileage is $0.70 per mile.",
        "Fuel is not covered.",
    ]
    chunks = m.heading_aware("Warranty Policy", WARRANTY, 50)
    assert chunks[0].startswith("Warranty Policy: Harbor & Pine")
    assert any(
        c.startswith("Warranty Policy > Coverage periods by product > Tents: ") for c in chunks
    )
    assert m.doc_title("warranty-policy.md", WARRANTY) == "Warranty Policy"
    assert m.doc_title("notes.md", "no heading") == "notes.md"


def test_recursive_split_prefers_coarse_boundaries(lesson):
    m = lesson("main.py")
    text = "First paragraph has five words.\n\nSecond paragraph also has six words."
    assert m.recursive_split(text, 6) == [
        "First paragraph has five words.",
        "Second paragraph also has six words.",
    ]
    assert m.recursive_split(text, 20) == [text]
    long_sentence = " ".join(["word"] * 25)
    assert [len(c.split()) for c in m.recursive_split(long_sentence, 10)] == [10, 10, 5]


def test_evidence_normalization(lesson):
    m = lesson("main.py")
    assert m.normalize("| Expedited | 2-3 |\n| **$14.95** |") == "expedited 2-3 $14.95"


def test_main_runs_offline(lesson, capsys, fake_embedder):
    lesson("main.py").main(embedder=fake_embedder)  # offline: no model download, no LLM
    out = capsys.readouterr().out
    assert "evidence@5" in out and "best configuration" in out
    for name in ["fixed", "fixed+overlap", "sentences", "headings", "recursive"]:
        assert name in out


def test_split_sentences(exercises: ModuleType):
    f = exercises.split_sentences
    assert f("Returns are free. Exchanges too!\nShips in 2 days.") == [
        "Returns are free.",
        "Exchanges too!",
        "Ships in 2 days.",
    ]
    assert f("Do you price match? No. 14 days only.") == [
        "Do you price match?",
        "No.",
        "14 days only.",
    ]
    assert f("Mileage is $0.70 per mile. Fuel is extra.") == [
        "Mileage is $0.70 per mile.",
        "Fuel is extra.",
    ]
    assert f("Use a soft cloth, e.g. a towel. Then dry it.") == [
        "Use a soft cloth, e.g. a towel.",
        "Then dry it.",
    ]
    assert f('He said "Keep the tags." Then he left.') == [
        'He said "Keep the tags."',
        "Then he left.",
    ]
    assert f("  \n\n ") == []


def test_pack(exercises: ModuleType):
    f = exercises.pack
    assert f(["a b", "c d e", "f"], 4) == ["a b", "c d e f"]
    assert f(["a b", "c d"], 4) == ["a b c d"]
    assert f(["one", "two three four five six seven", "eight"], 3) == [
        "one",
        "two three four",
        "five six seven",
        "eight",
    ]
    assert f(["", "  ", "solo"], 5) == ["solo"]
    assert f([], 5) == []
    with pytest.raises(ValueError):
        f(["a"], 0)


def test_heading_aware_chunks(exercises: ModuleType):
    chunks = exercises.heading_aware_chunks(WARRANTY, "Warranty Policy", 50)
    assert chunks == [
        "Warranty Policy: Harbor & Pine stands behind its gear. This policy explains coverage.",
        "Warranty Policy > Coverage periods by product: | Product | Coverage period | |---|---|"
        " | Ridgeline 2P Tent | Lifetime |",
        "Warranty Policy > Coverage periods by product > Tents: Poles are covered for 5 years.",
        "Warranty Policy > How to file a claim: Gather proof of purchase."
        " Take clear photos of the defect.",
    ]
    small = exercises.heading_aware_chunks(WARRANTY, "Warranty Policy", 5)
    claim = [c for c in small if "How to file a claim" in c]
    assert claim == [
        "Warranty Policy > How to file a claim: Gather proof of purchase. Take",
        "Warranty Policy > How to file a claim: clear photos of the defect.",
    ]
    assert exercises.heading_aware_chunks(
        "# Gift Cards\n\n## Expiry\n\n## Fees\n\nNone.", "GC", 10
    ) == ["GC > Fees: None."]
