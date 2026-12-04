from common.docs import html_to_text, load_documents, load_golden_qa, split_passages


def test_html_to_text_strips_boilerplate() -> None:
    html = (
        "<html><head><title>x</title></head><body><nav>Menu</nav>"
        "<h1>Returns</h1><p>Within 60 days.</p><footer>(c)</footer></body></html>"
    )
    text = html_to_text(html)
    assert "Menu" not in text and "(c)" not in text
    assert "# Returns" in text and "Within 60 days." in text


def test_corpus_and_golden_set_are_consistent() -> None:
    docs = load_documents()
    assert len(docs) == 30
    passages = split_passages(docs)
    assert all(len(p.text.split()) <= 400 for p in passages)
    assert len({p.id for p in passages}) == len(passages)
    qa = load_golden_qa()
    assert len(qa) == 40
    for item in qa:
        for doc in item.source_docs:
            assert doc in docs
